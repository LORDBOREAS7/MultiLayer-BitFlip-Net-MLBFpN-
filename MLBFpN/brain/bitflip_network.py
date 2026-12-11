import random
from brain.oracle_tree import QUESTIONS
import json
import struct
from pathlib import Path

class MultiLayerBitFlipNet:
    """
    3-layer weightless, gradient-free binary question selector using packed
    integer bitmasks (fits in uint64 for num_flags <= 32, h1_size <= 64, h2_size <= 32).
    Zero NumPy overhead, zero floating-point weights, pure bitwise AND/OR/XOR + POPCNT.
    """

    def __init__(
        self,
        num_flags: int = 7,
        h1_size: int = 64,
        h2_size: int = 32,
        seed: int | None = None,
    ):
        self.num_flags = num_flags
        self.num_literals = num_flags * 2  # [flag_0..flag_n, ~flag_0..~flag_n]
        self.flag_mask = (1 << num_flags) - 1
        self.lit_mask = (1 << self.num_literals) - 1
        self.h1_size = h1_size
        self.h2_size = h2_size
        self.num_questions = len(QUESTIONS)
        self.all_q_mask = (1 << self.num_questions) - 1
        self.rng = random.Random(seed)

        # Packed 64-bit binary connection words, initialized to ALL ZEROS
        self.w1: list[int] = [0] * h1_size                  # each int = literal mask (<= 64 bits)
        self.w2_pos: list[int] = [0] * h2_size              # each int = L1 excitatory mask (<= 64 bits)
        self.w2_neg: list[int] = [0] * h2_size              # each int = L1 inhibitory mask (<= 64 bits)
        self.w3_pos: list[int] = [0] * self.num_questions   # each int = L2 positive mask (<= 32 bits)
        self.w3_neg: list[int] = [0] * self.num_questions   # each int = L2 negative mask (<= 32 bits)

        # Contiguous neuron allocation counts & bitmask flags
        self.l1_count = 0
        self.l2_count = 0
        self.l1_frozen_mask = 0
        self.step_rejected_mask = 0

        # Diagnostics
        self.total_bit_flips = 0
        self.backprop_events = 0
        self._cache = None

    @staticmethod
    def _iter_bits(mask: int):
        """Yield indices of set bits in O(popcount) time."""
        while mask:
            lsb = mask & -mask
            yield lsb.bit_length() - 1
            mask ^= lsb

    def _encode_literals(self, flags) -> int:
        """Accepts either a pre-packed int bitmask (fast path) or a tuple/sequence of 0/1 ints."""
        if isinstance(flags, int):
            pos = flags & self.flag_mask
        else:
            pos = 0
            for i, b in enumerate(flags):
                if b:
                    pos |= 1 << i
        neg = (~pos) & self.flag_mask
        return pos | (neg << self.num_flags)

    def forward(self, x_mask: int) -> tuple[int, int, list[int], int, int]:
        not_x = (~x_mask) & self.lit_mask

        # Layer 1: Single-word conjunctive match (fires iff zero required mask bits mismatch)
        h1_mask = 0
        w1 = self.w1
        for j in range(self.l1_count):
            if (w1[j] & not_x) == 0:
                h1_mask |= 1 << j

        # Layer 2: Excitatory OR with Inhibitory Veto (two bitwise AND checks per active concept)
        pos2_mask = 0
        neg2_mask = 0
        h2_mask = 0
        w2_pos = self.w2_pos
        w2_neg = self.w2_neg
        for k in range(self.l2_count):
            if w2_pos[k] & h1_mask:
                bit_k = 1 << k
                pos2_mask |= bit_k
                if w2_neg[k] & h1_mask:
                    neg2_mask |= bit_k
                else:
                    h2_mask |= bit_k

        # Layer 3: Hardware POPCNT vote counting
        w3_pos = self.w3_pos
        w3_neg = self.w3_neg
        scores = [
            (w3_pos[q] & h2_mask).bit_count() - (w3_neg[q] & h2_mask).bit_count()
            for q in range(self.num_questions)
        ]
        return h1_mask, h2_mask, scores, pos2_mask, neg2_mask

    def choose_question(self, flags) -> int:
        x_mask = self._encode_literals(flags)
        h1_mask, h2_mask, scores, pos2_mask, neg2_mask = self.forward(x_mask)
        self._cache = (x_mask, h1_mask, h2_mask, scores, pos2_mask, neg2_mask)

        rej = self.step_rejected_mask
        if rej == self.all_q_mask:
            self.step_rejected_mask = 0
            rej = 0

        best_score = -1_000_000
        winners: list[int] = []
        for q in range(self.num_questions):
            if (rej >> q) & 1:
                continue
            sc = scores[q]
            if sc > best_score:
                best_score = sc
                winners = [q]
            elif sc == best_score:
                winners.append(q)

        if best_score > 0:
            return winners[0] if len(winners) == 1 else self.rng.choice(winners)

        # No positive pathway fired: probe neutral (0-score) questions before blocked ones
        neutral = [
            q for q in range(self.num_questions)
            if not ((rej >> q) & 1) and scores[q] == 0
        ]
        if neutral:
            return neutral[0] if len(neutral) == 1 else self.rng.choice(neutral)
        return winners[0] if len(winners) == 1 else self.rng.choice(winners)

    def _alloc_l1(self, pattern_mask: int) -> int | None:
        if self.l1_count >= self.h1_size:
            return None
        j = self.l1_count
        self.l1_count += 1
        self.w1[j] = pattern_mask
        self.total_bit_flips += pattern_mask.bit_count()
        return j

    def _alloc_l2(self) -> int | None:
        if self.l2_count >= self.h2_size:
            return None
        k = self.l2_count
        self.l2_count += 1
        return k

    def update(self, flags, q_idx: int, answer: int) -> None:
        if self._cache is None:
            x_mask = self._encode_literals(flags)
            h1_mask, h2_mask, scores, pos2_mask, neg2_mask = self.forward(x_mask)
        else:
            x_mask, h1_mask, h2_mask, scores, pos2_mask, neg2_mask = self._cache

        if answer == 1:
            # --- ORACLE SAID YES (1) ---
            self.step_rejected_mask = 0
            if scores[q_idx] > 0:
                return  # Already routed correctly; zero flips needed

            l2_mask = self.w3_pos[q_idx]

            # Case 1a: Inhibitory link wrongly vetoed a firing L2 concept -> flip it off
            for k in self._iter_bits(l2_mask):
                if ((pos2_mask >> k) & 1) and ((neg2_mask >> k) & 1):
                    bad_neg = self.w2_neg[k] & h1_mask
                    if bad_neg:
                        self.w2_neg[k] &= ~bad_neg
                        self.total_bit_flips += bad_neg.bit_count()
                        return

            # Case 1b: Generalize closest unfrozen L1 neuron for q_idx via 1 -> 0 bitwise AND
            best_j = -1
            best_overlap = 0
            unfrozen = ~self.l1_frozen_mask
            for k in self._iter_bits(l2_mask):
                for j in self._iter_bits(self.w2_pos[k] & unfrozen):
                    overlap = (self.w1[j] & x_mask).bit_count()
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_j = j

            if best_j >= 0 and best_overlap >= 1:
                old_m = self.w1[best_j]
                new_m = old_m & x_mask
                self.w1[best_j] = new_m
                self.total_bit_flips += (old_m ^ new_m).bit_count()
                return

            # Case 1c: Recruit a brand-new binary pathway across Layers 1 -> 2 -> 3
            j_new = self._alloc_l1(x_mask)
            if j_new is None:
                return
            if l2_mask:
                k = (l2_mask & -l2_mask).bit_length() - 1
            else:
                k = self._alloc_l2()
                if k is None:
                    return
                self.w3_pos[q_idx] |= 1 << k
                self.total_bit_flips += 1

            self.w2_pos[k] |= 1 << j_new
            self.total_bit_flips += 1

        else:
            # --- ORACLE SAID NO (0) ---
            self.step_rejected_mask |= 1 << q_idx
            if scores[q_idx] <= 0:
                return  # Exploratory probe, not a false network activation

            # BACKWARD BIT-FLIP CREDIT ASSIGNMENT (Layer 3 -> Layer 2 -> Layer 1)
            self.backprop_events += 1
            blamed_l2_mask = h2_mask & self.w3_pos[q_idx]

            for k in self._iter_bits(blamed_l2_mask):
                blamed_l1_mask = h1_mask & self.w2_pos[k]
                self.l1_frozen_mask |= blamed_l1_mask

                # Try generalizing an existing inhibitory exception neuron on k first
                best_neg_j = -1
                best_overlap = 0
                for j_neg in self._iter_bits(self.w2_neg[k]):
                    overlap = (self.w1[j_neg] & x_mask).bit_count()
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_neg_j = j_neg

                if best_neg_j >= 0 and best_overlap >= 1:
                    old_m = self.w1[best_neg_j]
                    new_m = old_m & x_mask
                    self.w1[best_neg_j] = new_m
                    self.total_bit_flips += (old_m ^ new_m).bit_count()
                else:
                    # Recruit an inhibitory L1 exception neuron and wire into W2_neg
                    j_exc = self._alloc_l1(x_mask)
                    if j_exc is not None:
                        self.w2_neg[k] |= 1 << j_exc
                        self.total_bit_flips += 1
                    else:
                        self.w2_pos[k] &= ~blamed_l1_mask
                        self.total_bit_flips += blamed_l1_mask.bit_count()

    def record_episode_outcome(self, released_in_box: bool) -> None:
        self.step_rejected_mask = 0
        self._cache = None

    def stats(self) -> dict:
        w1_bits = sum(m.bit_count() for m in self.w1[: self.l1_count])
        w2p_bits = sum(m.bit_count() for m in self.w2_pos[: self.l2_count])
        w2n_bits = sum(m.bit_count() for m in self.w2_neg[: self.l2_count])
        w3p_bits = sum(m.bit_count() for m in self.w3_pos)
        w3n_bits = sum(m.bit_count() for m in self.w3_neg)
        return {
            "l1_neurons_used": self.l1_count,
            "l2_neurons_used": self.l2_count,
            "w2_neg_links": w2n_bits,
            "active_bits": w1_bits + w2p_bits + w2n_bits + w3p_bits + w3n_bits,
            "total_bit_flips": self.total_bit_flips,
            "backprop_events": self.backprop_events,
        }

    def explain_rules(self, flag_names: list[str]) -> str:
        """Decode the packed 64-bit connection words back into human-readable logic rules."""
        lit_names = list(flag_names) + [f"NOT {name}" for name in flag_names]
        lines = []
        for q_idx, q_name in enumerate(QUESTIONS):
            l2_mask = self.w3_pos[q_idx]
            if not l2_mask:
                continue
            clauses = []
            for k in self._iter_bits(l2_mask):
                pos_terms = []
                for j in self._iter_bits(self.w2_pos[k]):
                    bits = [lit_names[i] for i in self._iter_bits(self.w1[j])]
                    pos_terms.append("(" + " AND ".join(bits) + ")")
                neg_terms = []
                for j in self._iter_bits(self.w2_neg[k]):
                    bits = [lit_names[i] for i in self._iter_bits(self.w1[j])]
                    neg_terms.append("(" + " AND ".join(bits) + ")")
                expr = " OR ".join(pos_terms)
                if neg_terms:
                    expr += " EXCEPT " + " OR ".join(neg_terms)
                clauses.append(expr)
            lines.append(f"  {q_name:24s} <= {' | '.join(clauses)}")
        return "\n".join(lines)
    def save(
        self,
        path: str | Path,
        flag_names: list[str] | None = None,
        metadata: dict | None = None,
    ) -> int:
        """
        Save learned bitmasks as a portable model file.
        - '.bfn'  -> ultra-compact raw binary (~320 bytes)
        - '.json' -> human-auditable JSON with hex bitmasks + decoded logic rules
        Returns the saved file size in bytes.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.suffix.lower() == ".bfn":
            if self.num_literals > 64 or self.h1_size > 64 or self.h2_size > 32:
                raise ValueError(
                    "Binary .bfn requires num_flags<=32, h1_size<=64, h2_size<=32; use .json instead."
                )
            header = struct.pack(
                "<4s6HQ",
                b"BFN1",
                self.num_flags,
                self.h1_size,
                self.h2_size,
                self.num_questions,
                self.l1_count,
                self.l2_count,
                self.l1_frozen_mask,
            )
            body = b"".join(
                [
                    struct.pack(f"<{self.l1_count}Q", *self.w1[: self.l1_count]),
                    struct.pack(f"<{self.l2_count}Q", *self.w2_pos[: self.l2_count]),
                    struct.pack(f"<{self.l2_count}Q", *self.w2_neg[: self.l2_count]),
                    struct.pack(f"<{self.num_questions}I", *self.w3_pos),
                    struct.pack(f"<{self.num_questions}I", *self.w3_neg),
                ]
            )
            out_path.write_bytes(header + body)
        else:
            payload = {
                "format": "BFN1-JSON",
                "num_flags": self.num_flags,
                "h1_size": self.h1_size,
                "h2_size": self.h2_size,
                "questions": list(QUESTIONS),
                "flag_names": list(flag_names) if flag_names is not None else None,
                "metadata": metadata or {},
                "l1_count": self.l1_count,
                "l2_count": self.l2_count,
                "l1_frozen_mask": hex(self.l1_frozen_mask),
                "w1": [hex(m) for m in self.w1[: self.l1_count]],
                "w2_pos": [hex(m) for m in self.w2_pos[: self.l2_count]],
                "w2_neg": [hex(m) for m in self.w2_neg[: self.l2_count]],
                "w3_pos": [hex(m) for m in self.w3_pos],
                "w3_neg": [hex(m) for m in self.w3_neg],
                "stats": self.stats(),
                "rules": (
                    self.explain_rules(flag_names).splitlines()
                    if flag_names is not None
                    else None
                ),
            }
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        return out_path.stat().st_size

    @classmethod
    def load(cls, path: str | Path, seed: int | None = None) -> "MultiLayerBitFlipNet":
        """Load a saved .bfn or .json bit-flip model file ready for inference."""
        in_path = Path(path)

        if in_path.suffix.lower() == ".bfn":
            data = in_path.read_bytes()
            hdr_fmt = "<4s6HQ"
            magic, num_flags, h1_size, h2_size, num_q, l1_cnt, l2_cnt, frozen_mask = (
                struct.unpack_from(hdr_fmt, data, 0)
            )
            if magic != b"BFN1":
                raise ValueError(f"Invalid .bfn header magic: {magic!r}")
            if num_q != len(QUESTIONS):
                raise ValueError(
                    f"Model expects {num_q} questions, but oracle_tree.QUESTIONS has {len(QUESTIONS)}."
                )

            offset = struct.calcsize(hdr_fmt)
            w1_active = list(struct.unpack_from(f"<{l1_cnt}Q", data, offset))
            offset += 8 * l1_cnt
            w2p_active = list(struct.unpack_from(f"<{l2_cnt}Q", data, offset))
            offset += 8 * l2_cnt
            w2n_active = list(struct.unpack_from(f"<{l2_cnt}Q", data, offset))
            offset += 8 * l2_cnt
            w3p = list(struct.unpack_from(f"<{num_q}I", data, offset))
            offset += 4 * num_q
            w3n = list(struct.unpack_from(f"<{num_q}I", data, offset))

            net = cls(num_flags=num_flags, h1_size=h1_size, h2_size=h2_size, seed=seed)
            net.l1_count = l1_cnt
            net.l2_count = l2_cnt
            net.l1_frozen_mask = frozen_mask
            net.w1[:l1_cnt] = w1_active
            net.w2_pos[:l2_cnt] = w2p_active
            net.w2_neg[:l2_cnt] = w2n_active
            net.w3_pos[:] = w3p
            net.w3_neg[:] = w3n
            return net

        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if payload.get("format") != "BFN1-JSON":
            raise ValueError(f"Unsupported model format: {payload.get('format')!r}")
        if payload["questions"] != list(QUESTIONS):
            raise ValueError("Model question schema does not match brain.oracle_tree.QUESTIONS.")

        net = cls(
            num_flags=payload["num_flags"],
            h1_size=payload["h1_size"],
            h2_size=payload["h2_size"],
            seed=seed,
        )
        net.l1_count = payload["l1_count"]
        net.l2_count = payload["l2_count"]
        net.l1_frozen_mask = int(payload["l1_frozen_mask"], 16)
        net.w1[: net.l1_count] = [int(h, 16) for h in payload["w1"]]
        net.w2_pos[: net.l2_count] = [int(h, 16) for h in payload["w2_pos"]]
        net.w2_neg[: net.l2_count] = [int(h, 16) for h in payload["w2_neg"]]
        net.w3_pos[:] = [int(h, 16) for h in payload["w3_pos"]]
        net.w3_neg[:] = [int(h, 16) for h in payload["w3_neg"]]

        saved_stats = payload.get("stats") or {}
        net.total_bit_flips = int(saved_stats.get("total_bit_flips", 0))
        net.backprop_events = int(saved_stats.get("backprop_events", 0))
        return net
import numpy as np
from brain.oracle_tree import QUESTIONS


class BitFlipQuestionSelector:
    """
    Weightless binary question selector (no floats, no gradients).
    Updates on immediate 'No' replies AND episode-level Released=False outcomes.
    """

    def __init__(self, num_flags: int = 7, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.num_states = 1 << num_flags
        # 1 = candidate question still active, 0 = ruled out
        self.bits = np.ones((self.num_states, len(QUESTIONS)), dtype=np.uint8)
        self.episode_trace: list[tuple[int, int]] = []

    def _state_index(self, flags: tuple[int, ...]) -> int:
        idx = 0
        for bit in flags:
            idx = (idx << 1) | int(bit)
        return idx

    def choose_question(self, flags: tuple[int, ...]) -> int:
        idx = self._state_index(flags)
        candidates = np.flatnonzero(self.bits[idx])
        if len(candidates) == 0:
            self.bits[idx, :] = 1
            candidates = np.flatnonzero(self.bits[idx])
        if len(candidates) == 1:
            return int(candidates[0])
        return int(self.rng.choice(candidates))

    def update(self, flags: tuple[int, ...], q_idx: int, answer: int) -> None:
        idx = self._state_index(flags)
        if answer == 1:
            self.bits[idx, :] = 0
            self.bits[idx, q_idx] = 1
            self.episode_trace.append((idx, q_idx))
        else:
            # Immediate bit-flip penalty on 'No'
            self.bits[idx, q_idx] = 0

    def record_episode_outcome(self, released_in_box: bool) -> None:
        """
        If the episode ended with Released=False, reopen the last active
        state's candidate bits (excluding the failed choice) so upcoming
        episodes re-explore instead of repeating a broken move.
        """
        self.episode_trace.clear()
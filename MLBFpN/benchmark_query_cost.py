import sys
import cv2
import time
import numpy as np
import robosuite as suite
from robosuite.controllers.composite.composite_controller_factory import (
    refactor_composite_controller_config,
)
from env_cube_in_box import CubeToBoxEnv
from perception.lazy_vision import LazyVisionHub
from brain.oracle_tree import QUESTIONS
from brain.bitflip_network import MultiLayerBitFlipNet

SHOW_CAM_VIEW = ("--cam" in sys.argv) or SHOW_3D_VIEWER
# CLI: python benchmark_query_cost.py [RobotName] [BrightnessNoise] [--render]
ROBOT_NAME = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "Panda"
BRIGHTNESS_NOISE = (
    float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 0.0
)
SHOW_3D_VIEWER = "--render" in sys.argv

NUM_DISTRACTORS = 16
BARRIER_SCHEDULE = [False, True, True] + [ep % 2 == 1 for ep in range(4, 21)]

TREE_EVAL_ORDER = [
    "IS_TASK_COMPLETE",
    "SHOULD_MOVE_OVER_CUBE",
    "SHOULD_LOWER_TO_CUBE",
    "SHOULD_GRASP_CUBE",
    "SHOULD_LIFT_CUBE",
    "SHOULD_LIFT_OVER_BARRIER",
    "SHOULD_MOVE_TO_BOX",
    "SHOULD_LOWER_TO_BOX",
    "SHOULD_RELEASE_IN_BOX",
]

FLAG_NAMES = [
    "over_cube",
    "at_cube_z",
    "is_grasped",
    "cube_lifted",
    "high_clearance",
    "barrier_active",
    "over_box",
    "at_drop_z",
    "post_release",
] + [f"noise_{i}" for i in range(NUM_DISTRACTORS)]

OVER_CUBE_SQ = 0.015 * 0.015
OVER_BOX_SQ = 0.025 * 0.025


def _within_xy(eef: np.ndarray, xy: np.ndarray | None, thresh_sq: float) -> bool:
    if xy is None:
        return False
    dx = float(eef[0] - xy[0])
    dy = float(eef[1] - xy[1])
    return (dx * dx + dy * dy) < thresh_sq


class LazyDecisionOracle:
    """
    9-question symbolic decision tree with lazy sensor evaluation.
    Only invokes a camera channel inside LazyVisionHub when a question's logic
    actually requires that visual predicate.
    """

    def __init__(self, table_z: float, cube_nominal_z: float, drop_z: float):
        self.table_z = table_z
        self.cube_nominal_z = cube_nominal_z
        self.drop_z = drop_z

    def _over_cube(self, eef: np.ndarray, hub: LazyVisionHub, is_grasped: bool, refine: bool) -> bool:
        xy = hub.query_cube_xy(eef, is_grasped) if refine else hub.est_cube_xy
        return _within_xy(eef, xy, OVER_CUBE_SQ)

    def _over_box(self, eef: np.ndarray, hub: LazyVisionHub) -> bool:
        xy = hub.query_box_xy(eef)
        return _within_xy(eef, xy, OVER_BOX_SQ)

    def ask_lazy(
        self,
        question: str,
        eef: np.ndarray,
        is_grasped: bool,
        hub: LazyVisionHub,
        post_release: bool | None = None,
        barrier_mem: bool | None = None,
    ) -> int:
        ez = float(eef[2])
        at_cube_z = abs(ez - self.cube_nominal_z) < 0.012
        cube_lifted = is_grasped and (ez > self.table_z + 0.12)
        high_clearance = is_grasped and (ez > self.table_z + 0.22)
        at_drop_z = abs(ez - self.drop_z) < 0.022

        if question == "IS_TASK_COMPLETE":
            if is_grasped:
                return 0
            if post_release is not None and not post_release:
                return 0
            return int(hub.query_cube_in_box(eef, is_grasped))

        if question == "SHOULD_MOVE_OVER_CUBE":
            if is_grasped:
                return 0
            if post_release is None or post_release:
                if hub.query_cube_in_box(eef, is_grasped):
                    return 0
            return int(not self._over_cube(eef, hub, is_grasped, refine=True))

        if question == "SHOULD_LOWER_TO_CUBE":
            if is_grasped or at_cube_z:
                return 0
            if post_release is None or post_release:
                if hub.query_cube_in_box(eef, is_grasped):
                    return 0
            return int(self._over_cube(eef, hub, is_grasped, refine=False))

        if question == "SHOULD_GRASP_CUBE":
            if is_grasped or not at_cube_z:
                return 0
            if post_release is None or post_release:
                if hub.query_cube_in_box(eef, is_grasped):
                    return 0
            return int(self._over_cube(eef, hub, is_grasped, refine=False))

        if question == "SHOULD_LIFT_CUBE":
            if not is_grasped or cube_lifted:
                return 0
            return int(not self._over_box(eef, hub))

        if question == "SHOULD_LIFT_OVER_BARRIER":
            if not is_grasped or not cube_lifted or high_clearance:
                return 0
            if self._over_box(eef, hub):
                return 0
            bar = barrier_mem if barrier_mem is not None else hub.query_barrier_active()
            return int(bar)

        if question == "SHOULD_MOVE_TO_BOX":
            if not is_grasped or not cube_lifted:
                return 0
            if self._over_box(eef, hub):
                return 0
            if high_clearance:
                return 1
            bar = barrier_mem if barrier_mem is not None else hub.query_barrier_active()
            return int(not bar)

        if question == "SHOULD_LOWER_TO_BOX":
            if not is_grasped or at_drop_z:
                return 0
            return int(self._over_box(eef, hub))

        if question == "SHOULD_RELEASE_IN_BOX":
            if not is_grasped or not at_drop_z:
                return 0
            return int(self._over_box(eef, hub))

        raise ValueError(f"Unknown question: {question}")


def compute_action(
    env: CubeToBoxEnv,
    q_name: str,
    eef: np.ndarray,
    hub: LazyVisionHub,
    barrier_active: bool,
    cube_nominal_z: float,
    safe_z: float,
    high_safe_z: float,
    drop_z: float,
    grasp_attempts: int,
):
    action = np.zeros(env.action_dim)
    est_cube_xy = hub.est_cube_xy
    est_box_xy = hub.est_box_xy

    if q_name == "SHOULD_MOVE_OVER_CUBE" and est_cube_xy is not None:
        target = np.array([est_cube_xy[0], est_cube_xy[1], safe_z])
        action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.8, 0.8)
        action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
        action[-1] = -1.0
    elif q_name == "SHOULD_LOWER_TO_CUBE" and est_cube_xy is not None:
        target = np.array([est_cube_xy[0], est_cube_xy[1], cube_nominal_z])
        action[:2] = np.clip((target[:2] - eef[:2]) * 10.0, -0.5, 0.5)
        action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
        action[-1] = -1.0
    elif q_name == "SHOULD_GRASP_CUBE" and est_cube_xy is not None:
        grasp_attempts += 1
        if grasp_attempts > 25:
            action[:3] = np.array([0.0, 0.0, 0.35])
            action[-1] = -1.0
            if grasp_attempts > 35:
                grasp_attempts = 0
        else:
            target = np.array([est_cube_xy[0], est_cube_xy[1], cube_nominal_z])
            action[:3] = np.clip((target - eef) * 2.5, -0.12, 0.12)
            action[-1] = 1.0
    elif q_name == "SHOULD_LIFT_CUBE":
        target = np.array([eef[0], eef[1], safe_z + 0.02])
        action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
        action[-1] = 1.0
    elif q_name == "SHOULD_LIFT_OVER_BARRIER":
        target = np.array([eef[0], eef[1], high_safe_z + 0.02])
        action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
        action[-1] = 1.0
    elif q_name == "SHOULD_MOVE_TO_BOX" and est_box_xy is not None:
        travel_z = high_safe_z + 0.02 if barrier_active else safe_z + 0.02
        target = np.array([est_box_xy[0], est_box_xy[1], travel_z])
        action[:2] = np.clip((target[:2] - eef[:2]) * 6.0, -0.7, 0.7)
        action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.5, 0.5)
        action[-1] = 1.0
    elif q_name == "SHOULD_LOWER_TO_BOX" and est_box_xy is not None:
        target = np.array([est_box_xy[0], est_box_xy[1], drop_z])
        action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.5, 0.5)
        action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
        action[-1] = 1.0
    return action, grasp_attempts


def show_camera_hud(hub: LazyVisionHub, mode: str, chosen_q: str | None, ans: int) -> None:
    if hub._over_rgb is None or hub._wrist_rgb is None:
        return
    over_ran = hub._over_hsv is not None
    wrist_ran = hub._wrist_hsv is not None

    over_bgr = cv2.cvtColor(hub._over_rgb, cv2.COLOR_RGB2BGR)
    wrist_bgr = cv2.cvtColor(hub._wrist_rgb, cv2.COLOR_RGB2BGR)

    # Dim any camera whose HSV pipeline stayed asleep on this step
    if not over_ran:
        over_bgr = (over_bgr * 0.40).astype(np.uint8)
    if not wrist_ran:
        wrist_bgr = (wrist_bgr * 0.40).astype(np.uint8)

    if hub.box_bbox_px is not None:
        bx, by, bw, bh = hub.box_bbox_px
        cv2.rectangle(over_bgr, (bx, by), (bx + bw, by + bh), (255, 160, 40), 2)
    if hub._step_red_blob is not None:
        cu, cv = int(hub._step_red_blob["u"]), int(hub._step_red_blob["v"])
        cv2.drawMarker(over_bgr, (cu, cv), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)

    o_col = (0, 255, 0) if over_ran else (150, 150, 150)
    w_col = (0, 255, 0) if wrist_ran else (150, 150, 150)
    cv2.rectangle(over_bgr, (0, 0), (255, 255), o_col, 3)
    cv2.rectangle(wrist_bgr, (0, 0), (255, 255), w_col, 3)

    cv2.putText(
        over_bgr,
        f"{mode} | OVER: {'ACTIVE' if over_ran else 'SKIP'}",
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        o_col,
        1,
    )
    cv2.putText(
        over_bgr,
        f"Q:{(chosen_q or 'NONE')[:18]} -> {'YES' if ans else 'NO'}",
        (6, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (0, 255, 255),
        1,
    )
    cv2.putText(
        wrist_bgr,
        f"WRIST: {'ACTIVE' if wrist_ran else 'SKIP'}",
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        w_col,
        1,
    )

    combined = np.hstack([over_bgr, wrist_bgr])
    cv2.imshow(
        "Phase B Lazy Cameras (Green=Decoded, Dim=Skipped)",
        cv2.resize(combined, (768, 384), interpolation=cv2.INTER_NEAREST),
    )
    cv2.waitKey(1)

def run_mode(env: CubeToBoxEnv, mode: str) -> tuple[list[dict], MultiLayerBitFlipNet | None]:
    table_z = env.table_offset[2]
    cube_nominal_z = table_z + 0.022
    safe_z = table_z + 0.16
    high_safe_z = table_z + 0.27
    drop_z = table_z + 0.085

    hub = LazyVisionHub(
        env.sim,
        table_z=table_z,
        camera_name="overhead_rgb",
        width=256,
        height=256,
        brightness_noise=BRIGHTNESS_NOISE,
        seed=1234,
    )
    oracle = LazyDecisionOracle(table_z, cube_nominal_z, drop_z)
    selector = (
        MultiLayerBitFlipNet(num_flags=9 + NUM_DISTRACTORS, h1_size=64, h2_size=32, seed=42)
        if mode == "BitFlipRouter"
        else None
    )
    noise_rng = np.random.default_rng(999)
    distractor_bound = 1 << NUM_DISTRACTORS
    results = []

    print(f"\n==================== MODE: {mode} ====================")
    for episode, barrier_on in enumerate(BARRIER_SCHEDULE, start=1):
        np.random.seed(1000 + episode)  # Matched cube spawns across all 4 modes
        obs = env.reset()
        env.set_barrier(barrier_on)
        hub.reset_episode()

        init_act = np.zeros(env.action_dim)
        init_act[-1] = -1.0
        obs, _, _, _ = env.step(init_act)

        if mode in ("LazyTree", "LazyTree+Mem", "BitFlipRouter"):
            hub.prepare_step(obs["overhead_rgb_image"], obs["robot0_eye_in_hand_image"])
            hub.init_scene_scan(obs["robot0_eef_pos"])

        yes_count = 0
        no_count = 0
        total_queries = 0
        brain_ms = 0.0
        vis_complete = False
        grasp_attempts = 0
        post_release = False
        barrier_checked = False
        barrier_mem = False

        for step in range(520):
            eef = obs["robot0_eef_pos"]
            is_grasped = env.check_cube_grasped()
            hub.prepare_step(obs["overhead_rgb_image"], obs["robot0_eye_in_hand_image"])

            # Pre-generate simulated 16-bit distractor word OUTSIDE BrainMs timing
            distractor_bits = (
                int(noise_rng.integers(0, distractor_bound)) if mode == "BitFlipRouter" else 0
            )

            vis_before = hub.vision_ms
            t_dec0 = time.perf_counter()
            chosen_q = None
            ans = 0
            active_barrier_for_ctrl = barrier_mem

            if mode == "EagerTree":
                vis = hub.sense_eager_all(eef, is_grasped)
                active_barrier_for_ctrl = vis["barrier_active"]
                ez = float(eef[2])
                over_cube = _within_xy(eef, vis["est_cube_xy"], OVER_CUBE_SQ)
                at_cube_z = abs(ez - cube_nominal_z) < 0.012
                cube_lifted = is_grasped and (ez > table_z + 0.12)
                high_clearance = is_grasped and (ez > table_z + 0.22)
                over_box = _within_xy(eef, vis["est_box_xy"], OVER_BOX_SQ)
                at_drop_z = abs(ez - drop_z) < 0.022
                cube_in_box = vis["cube_in_box"]
                barrier_blocks = vis["barrier_active"] and not high_clearance

                for q_name in TREE_EVAL_ORDER:
                    total_queries += 1
                    if q_name == "IS_TASK_COMPLETE":
                        a = int(cube_in_box and not is_grasped)
                    elif q_name == "SHOULD_MOVE_OVER_CUBE":
                        a = int(not cube_in_box and not is_grasped and not over_cube)
                    elif q_name == "SHOULD_LOWER_TO_CUBE":
                        a = int(not cube_in_box and not is_grasped and over_cube and not at_cube_z)
                    elif q_name == "SHOULD_GRASP_CUBE":
                        a = int(not cube_in_box and not is_grasped and over_cube and at_cube_z)
                    elif q_name == "SHOULD_LIFT_CUBE":
                        a = int(is_grasped and not over_box and not cube_lifted)
                    elif q_name == "SHOULD_LIFT_OVER_BARRIER":
                        a = int(is_grasped and not over_box and cube_lifted and barrier_blocks)
                    elif q_name == "SHOULD_MOVE_TO_BOX":
                        a = int(is_grasped and not over_box and cube_lifted and not barrier_blocks)
                    elif q_name == "SHOULD_LOWER_TO_BOX":
                        a = int(is_grasped and over_box and not at_drop_z)
                    elif q_name == "SHOULD_RELEASE_IN_BOX":
                        a = int(is_grasped and over_box and at_drop_z)
                    if a == 1:
                        chosen_q, ans = q_name, 1
                        break
                    no_count += 1

            elif mode == "LazyTree":
                for q_name in TREE_EVAL_ORDER:
                    total_queries += 1
                    a = oracle.ask_lazy(q_name, eef, is_grasped, hub)
                    if a == 1:
                        chosen_q, ans = q_name, 1
                        break
                    no_count += 1
                # FIX: Latch barrier observation so motion controller holds high_safe_z smoothly
                # once high_clearance short-circuits the tree (eliminates up-and-down jitter).
                if hub._step_green_val is not None:
                    barrier_mem = bool(hub._step_green_val)
                active_barrier_for_ctrl = barrier_mem

            elif mode == "LazyTree+Mem":
                # Fair-footing baseline: same working memory (post_release + one-shot barrier_mem)
                # as BitFlipRouter, but still walking the unrouted decision tree sequentially.
                ez = float(eef[2])
                cube_lifted = is_grasped and (ez > table_z + 0.12)
                over_box = _within_xy(eef, hub.est_box_xy, OVER_BOX_SQ)
                if is_grasped and cube_lifted and not over_box and not barrier_checked:
                    barrier_mem = hub.query_barrier_active()
                    barrier_checked = True
                active_barrier_for_ctrl = barrier_mem

                for q_name in TREE_EVAL_ORDER:
                    total_queries += 1
                    a = oracle.ask_lazy(
                        q_name,
                        eef,
                        is_grasped,
                        hub,
                        post_release=post_release,
                        barrier_mem=barrier_mem if barrier_checked else None,
                    )
                    if a == 1:
                        chosen_q, ans = q_name, 1
                        break
                    no_count += 1
                if post_release and chosen_q != "IS_TASK_COMPLETE":
                    post_release = False
                    hub.invalidate_cube()

            elif mode == "BitFlipRouter":
                # Pack all 25 binary flags directly into a single 64-bit integer word
                ez = float(eef[2])
                over_cube = _within_xy(eef, hub.est_cube_xy, OVER_CUBE_SQ)
                at_cube_z = abs(ez - cube_nominal_z) < 0.012
                cube_lifted = is_grasped and (ez > table_z + 0.12)
                high_clearance = is_grasped and (ez > table_z + 0.22)
                over_box = _within_xy(eef, hub.est_box_xy, OVER_BOX_SQ)
                at_drop_z = abs(ez - drop_z) < 0.022

                if is_grasped and cube_lifted and not over_box and not barrier_checked:
                    barrier_mem = hub.query_barrier_active()
                    barrier_checked = True
                active_barrier_for_ctrl = barrier_mem

                real_mask = (
                    int(over_cube)
                    | (int(at_cube_z) << 1)
                    | (int(is_grasped) << 2)
                    | (int(cube_lifted) << 3)
                    | (int(high_clearance) << 4)
                    | (int(barrier_mem) << 5)
                    | (int(over_box) << 6)
                    | (int(at_drop_z) << 7)
                    | (int(post_release) << 8)
                )
                flag_mask = real_mask | (distractor_bits << 9)

                q_idx = selector.choose_question(flag_mask)
                chosen_q = QUESTIONS[q_idx]
                total_queries += 1
                ans = oracle.ask_lazy(
                    chosen_q,
                    eef,
                    is_grasped,
                    hub,
                    post_release=post_release,
                    barrier_mem=barrier_mem if barrier_checked else None,
                )
                selector.update(flag_mask, q_idx, ans)

                if chosen_q == "IS_TASK_COMPLETE" and ans == 0 and post_release:
                    post_release = False
                    hub.invalidate_cube()

            step_dec_ms = (time.perf_counter() - t_dec0) * 1000.0
            step_vis_ms = hub.vision_ms - vis_before
            brain_ms += max(0.0, step_dec_ms - step_vis_ms)
            if SHOW_CAM_VIEW:
                show_camera_hud(hub, mode, chosen_q, ans)

            if ans == 0:
                if mode == "BitFlipRouter":
                    no_count += 1
                hold = np.zeros(env.action_dim)
                hold[-1] = 1.0 if is_grasped else -1.0
                obs, _, _, _ = env.step(hold)
                if SHOW_3D_VIEWER:
                    env.render()
                continue

            yes_count += 1
            if chosen_q != "SHOULD_GRASP_CUBE":
                grasp_attempts = 0

            if chosen_q == "IS_TASK_COMPLETE":
                vis_complete = True
                break

            if chosen_q == "SHOULD_RELEASE_IN_BOX":
                for settle in range(34):
                    drop_action = np.zeros(env.action_dim)
                    drop_action[-1] = -1.0
                    if settle >= 12:
                        drop_action[2] = 0.55
                    obs, _, _, _ = env.step(drop_action)
                    if SHOW_3D_VIEWER:
                        env.render()
                post_release = True
                continue

            action, grasp_attempts = compute_action(
                env,
                chosen_q,
                eef,
                hub,
                active_barrier_for_ctrl,
                cube_nominal_z,
                safe_z,
                high_safe_z,
                drop_z,
                grasp_attempts,
            )
            obs, _, _, _ = env.step(action)
            if SHOW_3D_VIEWER:
                env.render()

        gt_in_box = env.check_cube_in_box(obs["cube_pos"]) and not env.check_cube_grasped()
        if selector is not None:
            selector.record_episode_outcome(vis_complete)

        cam_frames = hub.calls["over_hsv"] + hub.calls["wrist_hsv"]
        ch_calls = hub.calls["red"] + hub.calls["blue"] + hub.calls["green"] + hub.calls["wrist"]
        ep_row = {
            "ep": episode,
            "bar": barrier_on,
            "steps": yes_count + (no_count if mode == "BitFlipRouter" else 0),
            "yes": yes_count,
            "no": no_count,
            "queries": total_queries,
            "gt_ok": gt_in_box,
            "vis_ok": vis_complete,
            "cam_frames": cam_frames,
            "over_hsv": hub.calls["over_hsv"],
            "wrist_hsv": hub.calls["wrist_hsv"],
            "ch_calls": ch_calls,
            "vis_ms": hub.vision_ms,
            "brain_ms": brain_ms,
            "total_ms": hub.vision_ms + brain_ms,
            "sim_noise_ms": hub.sim_noise_ms,
        }
        results.append(ep_row)

        extra = ""
        if selector is not None:
            st = selector.stats()
            extra = (
                f" | L1={st['l1_neurons_used']} W2Neg={st['w2_neg_links']} "
                f"BP={st['backprop_events']} Bits={st['active_bits']}"
            )

        print(
            f"Ep {episode:2d} ({'ON ' if barrier_on else 'OFF'}): "
            f"OK={int(gt_in_box)}/{int(vis_complete)} | Q={total_queries:4d} (No={no_count:3d}) | "
            f"CamFrames={cam_frames:3d} (O:{hub.calls['over_hsv']:3d} W:{hub.calls['wrist_hsv']:3d}) | "
            f"Vis={hub.vision_ms:6.2f}ms Brain={brain_ms:5.2f}ms{extra}"
        )

    return results, selector


def summarize(name: str, rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "name": name,
        "gt_rate": sum(r["gt_ok"] for r in rows),
        "n": n,
        "queries": sum(r["queries"] for r in rows) / n,
        "q_per_step": sum(r["queries"] for r in rows) / max(1, sum(r["steps"] for r in rows)),
        "cam_frames": sum(r["cam_frames"] for r in rows) / n,
        "over_hsv": sum(r["over_hsv"] for r in rows) / n,
        "wrist_hsv": sum(r["wrist_hsv"] for r in rows) / n,
        "ch_calls": sum(r["ch_calls"] for r in rows) / n,
        "vis_ms": sum(r["vis_ms"] for r in rows) / n,
        "brain_ms": sum(r["brain_ms"] for r in rows) / n,
        "total_ms": sum(r["total_ms"] for r in rows) / n,
        "sim_noise_ms": sum(r["sim_noise_ms"] for r in rows) / n,
    }


def print_summary_table(title: str, summaries: list[dict]) -> None:
    print(f"\n--- {title} ---")
    header = (
        f"{'Mode':14s} | {'GT_OK':5s} | {'Queries/Ep':10s} | {'Q/Step':6s} | "
        f"{'CamFrames':9s} (Over/Wrst) | {'HSV_Ch':6s} | {'VisMs':7s} | {'BrainMs':7s} | {'TotalMs':7s}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s['name']:14s} | {s['gt_rate']:2d}/{s['n']:<2d} | {s['queries']:10.1f} | "
            f"{s['q_per_step']:6.2f} | {s['cam_frames']:9.1f} ({s['over_hsv']:4.1f}/{s['wrist_hsv']:4.1f}) | "
            f"{s['ch_calls']:6.1f} | {s['vis_ms']:7.2f} | {s['brain_ms']:7.2f} | {s['total_ms']:7.2f}"
        )

    router = summaries[-1]
    print("\nSavings of BitFlipRouter:")
    for base in summaries[:-1]:
        cam_pct = (1.0 - router["cam_frames"] / max(1e-6, base["cam_frames"])) * 100.0
        q_pct = (1.0 - router["queries"] / max(1e-6, base["queries"])) * 100.0
        speedup = base["total_ms"] / max(1e-6, router["total_ms"])
        print(
            f"  vs {base['name']:12s}: {cam_pct:5.1f}% fewer camera decodes | "
            f"{q_pct:5.1f}% fewer oracle queries | {speedup:5.2f}x faster robot compute"
        )
    audit = ", ".join(f"{s['name']}:{s['sim_noise_ms']:.1f}ms" for s in summaries)
    print(f"  (Audit: isolated SimNoiseMs/ep outside robot compute = {audit})")


def main():
    arm_cfg = suite.load_part_controller_config(default_controller="OSC_POSITION")
    arm_cfg["input_ref_frame"] = "world"
    controller_configs = refactor_composite_controller_config(arm_cfg, ROBOT_NAME, ["right"])

    env = CubeToBoxEnv(
        robots=ROBOT_NAME,
        controller_configs=controller_configs,
        has_renderer=SHOW_3D_VIEWER,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["overhead_rgb", "robot0_eye_in_hand"],
        camera_heights=256,
        camera_widths=256,
        render_camera=None,
        horizon=700,
    )

    print(
        f"=== Phase B (Patched 64-Bit Bitwise): Query-Cost Benchmark | "
        f"Robot={ROBOT_NAME} | BrightnessNoise={BRIGHTNESS_NOISE:.2f} | "
        f"Distractors={NUM_DISTRACTORS} (2^25 states) ==="
    )

    try:
        eager_rows, _ = run_mode(env, "EagerTree")
        lazy_rows, _ = run_mode(env, "LazyTree")
        lazy_mem_rows, _ = run_mode(env, "LazyTree+Mem")
        router_rows, selector = run_mode(env, "BitFlipRouter")

        print_summary_table(
            "ALL 20 EPISODES (Includes Cold-Start Online Learning on Ep 1-10)",
            [
                summarize("EagerTree", eager_rows),
                summarize("LazyTree", lazy_rows),
                summarize("LazyTree+Mem", lazy_mem_rows),
                summarize("BitFlipRouter", router_rows),
            ],
        )
        print_summary_table(
            "CONVERGED STEADY-STATE (Episodes 11-20)",
            [
                summarize("EagerTree", eager_rows[10:]),
                summarize("LazyTree", lazy_rows[10:]),
                summarize("LazyTree+Mem", lazy_mem_rows[10:]),
                summarize("BitFlipRouter", router_rows[10:]),
            ],
        )

        print("\n--- BitFlipRouter Distilled Binary Logic Rules (64-Bit Bitwise + Lazy Sensors) ---")
        print(selector.explain_rules(FLAG_NAMES))
        stem = f"models/{ROBOT_NAME.lower()}_noise{int(BRIGHTNESS_NOISE * 100):02d}"
        bin_bytes = selector.save(f"{stem}.bfn")
        json_bytes = selector.save(
            f"{stem}.json",
            flag_names=FLAG_NAMES,
            metadata={
                "robot": ROBOT_NAME,
                "brightness_noise": BRIGHTNESS_NOISE,
                "distractors": NUM_DISTRACTORS,
                "pipeline": "lazy_dual_camera_v1",
            },
        )
        print(
            f"\nSaved model files: {stem}.bfn ({bin_bytes} bytes) | "
            f"{stem}.json ({json_bytes} bytes)"
        )
    finally:
        if SHOW_CAM_VIEW:
            cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
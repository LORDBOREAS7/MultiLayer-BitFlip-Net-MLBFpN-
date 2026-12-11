import sys
import time
import cv2
import numpy as np
import robosuite as suite
from robosuite.controllers.composite.composite_controller_factory import (
    refactor_composite_controller_config,
)
from env_cube_in_box import CubeToBoxEnv
from perception.color_tracker import OverheadColorTracker
from brain.oracle_tree import DecisionTreeOracle, QUESTIONS
from brain.bitflip_network import MultiLayerBitFlipNet

# Optional CLI args: python run_robosuite_vision.py [RobotName] [BrightnessNoise]
ROBOT_NAME = sys.argv[1] if len(sys.argv) > 1 else "Panda"
BRIGHTNESS_NOISE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

NUM_DISTRACTORS = 16       # 2^25 = 33.55M state space
SHOW_3D_VIEWER = True      # Set False for faster headless runs
SHOW_TRACKER_VIEW = True   # Side-by-side Overhead + Wrist live OpenCV view

FLAG_NAMES = [
    "over_cube",
    "at_cube_z",
    "is_grasped",
    "cube_lifted",
    "high_clearance",
    "barrier_active",
    "over_box",
    "at_drop_z",
    "cube_in_box",
] + [f"noise_{i}" for i in range(NUM_DISTRACTORS)]


def read_vision_state(
    env: CubeToBoxEnv,
    obs: dict,
    tracker: OverheadColorTracker,
    noise_rng: np.random.Generator,
    cube_nominal_z: float,
    drop_z: float,
):
    """Derives ALL task flags from Overhead + Wrist RGB pixels, proprioception, and fingertip touch."""
    eef = obs["robot0_eef_pos"]
    is_grasped = env.check_cube_grasped()
    vis = tracker.update(
        obs["overhead_rgb_image"],
        eef,
        is_grasped,
        raw_wrist_rgb=obs["robot0_eye_in_hand_image"],
    )

    est_cube_xy = vis["est_cube_xy"]
    est_box_xy = vis["est_box_xy"]
    table_z = env.table_offset[2]

    xy_dist_cube = float(np.linalg.norm(eef[:2] - est_cube_xy)) if est_cube_xy is not None else 9.9
    xy_dist_box = float(np.linalg.norm(eef[:2] - est_box_xy)) if est_box_xy is not None else 9.9
    z_dist_cube = float(abs(eef[2] - cube_nominal_z))

    state = {
        "over_cube": xy_dist_cube < 0.015,
        "at_cube_z": z_dist_cube < 0.012,
        "is_grasped": is_grasped,
        "cube_lifted": bool(is_grasped and eef[2] > table_z + 0.12),
        "high_clearance": bool(is_grasped and eef[2] > table_z + 0.22),
        "barrier_active": vis["barrier_active"],
        "over_box": xy_dist_box < 0.025,
        "at_drop_z": abs(eef[2] - drop_z) < 0.022,
        "cube_in_box": vis["cube_in_box_visual"],
    }
    real_flags = (
        int(state["over_cube"]),
        int(state["at_cube_z"]),
        int(state["is_grasped"]),
        int(state["cube_lifted"]),
        int(state["high_clearance"]),
        int(state["barrier_active"]),
        int(state["over_box"]),
        int(state["at_drop_z"]),
        int(state["cube_in_box"]),
    )
    if NUM_DISTRACTORS > 0:
        distractors = tuple(int(b) for b in noise_rng.integers(0, 2, size=NUM_DISTRACTORS))
        flags = real_flags + distractors
    else:
        flags = real_flags
    return state, flags, vis


arm_cfg = suite.load_part_controller_config(default_controller="OSC_POSITION")
arm_cfg["input_ref_frame"] = "world"
controller_configs = refactor_composite_controller_config(
    arm_cfg, ROBOT_NAME, ["right"]
)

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

table_z = env.table_offset[2]
cube_nominal_z = table_z + 0.022
safe_z = table_z + 0.16
high_safe_z = table_z + 0.27
drop_z = table_z + 0.085

tracker = OverheadColorTracker(
    env.sim,
    table_z=table_z,
    camera_name="overhead_rgb",
    width=256,
    height=256,
    brightness_noise=BRIGHTNESS_NOISE,
)
oracle = DecisionTreeOracle()
selector = MultiLayerBitFlipNet(num_flags=9 + NUM_DISTRACTORS, h1_size=64, h2_size=32)
noise_rng = np.random.default_rng()

BARRIER_SCHEDULE = [False, True, True] + [ep % 2 == 1 for ep in range(4, 21)]
print(f"=== Dual-Camera Vision Run | Robot={ROBOT_NAME} | BrightnessNoise={BRIGHTNESS_NOISE:.2f} ===")

try:
    for episode, barrier_on in enumerate(BARRIER_SCHEDULE, start=1):
        obs = env.reset()
        env.set_barrier(barrier_on)
        tracker.reset()

        init_act = np.zeros(env.action_dim)
        init_act[-1] = -1.0
        obs, _, _, _ = env.step(init_act)

        yes_count = 0
        no_count = 0
        vis_complete = False
        verify_src = "NONE"
        hit_barrier = False
        grasp_attempts = 0
        vision_ms_total = 0.0
        vision_calls = 0
        init_cube_err_mm = None

        for step in range(520):
            eef = obs["robot0_eef_pos"]

            t0 = time.perf_counter()
            sim_state, flags, vis = read_vision_state(
                env, obs, tracker, noise_rng, cube_nominal_z, drop_z
            )
            vision_ms_total += (time.perf_counter() - t0) * 1000.0
            vision_calls += 1

            # External audit ONLY (never fed to the robot)
            if init_cube_err_mm is None and vis["est_cube_xy"] is not None:
                init_cube_err_mm = float(np.linalg.norm(vis["est_cube_xy"] - obs["cube_pos"][:2]) * 1000.0)

            if env.check_barrier_hit():
                hit_barrier = True

            q_idx = selector.choose_question(flags)
            q_name = QUESTIONS[q_idx]
            ans = oracle.ask(q_name, sim_state)
            selector.update(flags, q_idx, ans)

            if SHOW_TRACKER_VIEW:
                cv2.imshow("Dual-Camera Tracker (Overhead | Wrist)", tracker.render_debug_frame(vis, q_name, ans))
                cv2.waitKey(1)

            action = np.zeros(env.action_dim)
            action[-1] = 1.0 if sim_state["is_grasped"] else -1.0

            if ans == 0:
                no_count += 1
                obs, reward, done, info = env.step(action)
                if env.has_renderer:
                    env.render()
                continue

            yes_count += 1
            if q_name != "SHOULD_GRASP_CUBE":
                grasp_attempts = 0

            est_cube_xy = vis["est_cube_xy"]
            est_box_xy = vis["est_box_xy"]

            if q_name == "IS_TASK_COMPLETE":
                vis_complete = True
                verify_src = vis["verify_src"]
                break

            elif q_name == "SHOULD_MOVE_OVER_CUBE" and est_cube_xy is not None:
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
                action[:2] = 0.0
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                action[-1] = 1.0

            elif q_name == "SHOULD_LIFT_OVER_BARRIER":
                target = np.array([eef[0], eef[1], high_safe_z + 0.02])
                action[:2] = 0.0
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                action[-1] = 1.0

            elif q_name == "SHOULD_MOVE_TO_BOX" and est_box_xy is not None:
                travel_z = high_safe_z + 0.02 if sim_state["barrier_active"] else safe_z + 0.02
                target = np.array([est_box_xy[0], est_box_xy[1], travel_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 6.0, -0.7, 0.7)
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.5, 0.5)
                action[-1] = 1.0

            elif q_name == "SHOULD_LOWER_TO_BOX" and est_box_xy is not None:
                target = np.array([est_box_xy[0], est_box_xy[1], drop_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.5, 0.5)
                action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                action[-1] = 1.0

            elif q_name == "SHOULD_RELEASE_IN_BOX":
                # Open fingers -> lift straight up so the wrist camera looks cleanly into the box
                for settle in range(34):
                    drop_action = np.zeros(env.action_dim)
                    drop_action[-1] = -1.0
                    if settle >= 12:
                        drop_action[2] = 0.55
                    obs, reward, done, info = env.step(drop_action)
                    if env.has_renderer:
                        env.render()
                continue

            obs, reward, done, info = env.step(action)
            if env.has_renderer:
                env.render()

        final_box_err_mm = (
            float(np.linalg.norm(tracker.est_box_xy - env.box_xy) * 1000.0)
            if tracker.est_box_xy is not None
            else -1.0
        )
        gt_in_box = env.check_cube_in_box(obs["cube_pos"]) and not env.check_cube_grasped()
        selector.record_episode_outcome(vis_complete)
        st = selector.stats()
        avg_vis_ms = vision_ms_total / max(1, vision_calls)

        print(
            f"Ep {episode:2d} (Bar={'ON ' if barrier_on else 'OFF'}): "
            f"Yes={yes_count:3d}, No={no_count:3d}, VisDone={vis_complete}({verify_src:5s}), "
            f"GT_InBox={gt_in_box}, HitBar={hit_barrier}, "
            f"CubeErr={init_cube_err_mm or -1:4.1f}mm, BoxErr={final_box_err_mm:4.1f}mm, "
            f"VisMs={avg_vis_ms:.2f}, L1={st['l1_neurons_used']}, W2Neg={st['w2_neg_links']}, "
            f"BP={st['backprop_events']}, Bits={st['active_bits']}"
        )

    print("\n--- Distilled Binary Logic Rules (Dual-Camera Vision + Zero Gradients) ---")
    print(selector.explain_rules(FLAG_NAMES))
finally:
    if SHOW_TRACKER_VIEW:
        cv2.destroyAllWindows()
    env.close()
import argparse
import time
import cv2
import numpy as np
import robosuite as suite
import robosuite.macros as macros
from robosuite.controllers.composite.composite_controller_factory import (
    refactor_composite_controller_config,
)
from env_cube_in_box import CubeToBoxEnv
from perception.lazy_vision import LazyVisionHub
from brain.oracle_tree import QUESTIONS
from brain.bitflip_network import MultiLayerBitFlipNet

OVER_CUBE_SQ = 0.015 * 0.015
OVER_BOX_SQ = 0.025 * 0.025


def _within_xy(eef: np.ndarray, xy: np.ndarray | None, thresh_sq: float) -> bool:
    if xy is None:
        return False
    dx = float(eef[0] - xy[0])
    dy = float(eef[1] - xy[1])
    return (dx * dx + dy * dy) < thresh_sq


def _to_bgr(raw_rgb: np.ndarray, flip_opengl: bool) -> np.ndarray:
    img = raw_rgb[::-1] if (flip_opengl and macros.IMAGE_CONVENTION == "opengl") else raw_rgb
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)


def show_camera_hud(
    hub: LazyVisionHub,
    robot_name: str,
    q_name: str,
    ans: int | None,
    raw_over: np.ndarray | None = None,
    raw_wrist: np.ndarray | None = None,
) -> None:
    """Render side-by-side Overhead + Wrist camera HUD outside perception/brain timers."""
    if raw_over is not None and raw_wrist is not None:
        over_bgr = _to_bgr(raw_over, flip_opengl=True)
        wrist_bgr = _to_bgr(raw_wrist, flip_opengl=True)
        o_status, w_status = "SETTLE", "SETTLE"
        o_col = w_col = (0, 210, 255)
    else:
        if hub._over_rgb is None or hub._wrist_rgb is None:
            return
        over_ran = hub._over_hsv is not None
        wrist_ran = hub._wrist_hsv is not None
        over_bgr = _to_bgr(hub._over_rgb, flip_opengl=False)
        wrist_bgr = _to_bgr(hub._wrist_rgb, flip_opengl=False)

        # Slightly dim skipped frames so decoded frames flash bright green
        if not over_ran:
            over_bgr = (over_bgr * 0.55).astype(np.uint8)
        if not wrist_ran:
            wrist_bgr = (wrist_bgr * 0.55).astype(np.uint8)

        o_status = "ACTIVE" if over_ran else "SKIP"
        w_status = "ACTIVE" if wrist_ran else "SKIP"
        o_col = (0, 255, 0) if over_ran else (160, 160, 160)
        w_col = (0, 255, 0) if wrist_ran else (160, 160, 160)

    # Overlay locked box bounds & tracked cube centroid on overhead frame
    if hub.box_bbox_px is not None:
        bx, by, bw, bh = hub.box_bbox_px
        cv2.rectangle(over_bgr, (bx, by), (bx + bw, by + bh), (255, 160, 40), 2)
    if hub._step_red_blob is not None:
        cu, cv = int(hub._step_red_blob["u"]), int(hub._step_red_blob["v"])
        cv2.drawMarker(over_bgr, (cu, cv), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)

    cv2.rectangle(over_bgr, (0, 0), (255, 255), o_col, 3)
    cv2.rectangle(wrist_bgr, (0, 0), (255, 255), w_col, 3)

    ans_txt = "DROP" if ans is None else ("YES" if ans == 1 else "NO")
    hud_o1 = f"{robot_name} | OVER: {o_status}"
    hud_o2 = f"Q:{q_name[:18]} -> {ans_txt}"
    hud_w1 = f"WRIST: {w_status}"

    for img, text, pos, col in (
        (over_bgr, hud_o1, (6, 18), o_col),
        (over_bgr, hud_o2, (6, 36), (0, 255, 255)),
        (wrist_bgr, hud_w1, (6, 18), w_col),
    ):
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 2)
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    combined = np.hstack([over_bgr, wrist_bgr])
    cv2.imshow(
        "Deploy Cameras (Overhead | Wrist) - Green=Decoded, Dim=Skipped",
        cv2.resize(combined, (768, 384), interpolation=cv2.INTER_NEAREST),
    )
    cv2.waitKey(1)


def verify_question(
    q_name: str,
    eef: np.ndarray,
    is_grasped: bool,
    hub: LazyVisionHub,
    post_release: bool,
    barrier_mem: bool | None,
    table_z: float,
    cube_nominal_z: float,
    drop_z: float,
) -> int:
    ez = float(eef[2])
    at_cube_z = abs(ez - cube_nominal_z) < 0.012
    cube_lifted = is_grasped and (ez > table_z + 0.12)
    high_clearance = is_grasped and (ez > table_z + 0.22)
    at_drop_z = abs(ez - drop_z) < 0.022

    if q_name == "IS_TASK_COMPLETE":
        if is_grasped or not post_release:
            return 0
        return int(hub.query_cube_in_box(eef, is_grasped))
    if q_name == "SHOULD_MOVE_OVER_CUBE":
        if is_grasped or (post_release and hub.query_cube_in_box(eef, is_grasped)):
            return 0
        xy = hub.query_cube_xy(eef, is_grasped)
        return int(not _within_xy(eef, xy, OVER_CUBE_SQ))
    if q_name == "SHOULD_LOWER_TO_CUBE":
        if is_grasped or at_cube_z or (post_release and hub.query_cube_in_box(eef, is_grasped)):
            return 0
        return int(_within_xy(eef, hub.est_cube_xy, OVER_CUBE_SQ))
    if q_name == "SHOULD_GRASP_CUBE":
        if is_grasped or not at_cube_z or (post_release and hub.query_cube_in_box(eef, is_grasped)):
            return 0
        return int(_within_xy(eef, hub.est_cube_xy, OVER_CUBE_SQ))
    if q_name == "SHOULD_LIFT_CUBE":
        if not is_grasped or cube_lifted:
            return 0
        return int(not _within_xy(eef, hub.query_box_xy(eef), OVER_BOX_SQ))
    if q_name == "SHOULD_LIFT_OVER_BARRIER":
        if not is_grasped or not cube_lifted or high_clearance:
            return 0
        if _within_xy(eef, hub.query_box_xy(eef), OVER_BOX_SQ):
            return 0
        bar = barrier_mem if barrier_mem is not None else hub.query_barrier_active()
        return int(bar)
    if q_name == "SHOULD_MOVE_TO_BOX":
        if not is_grasped or not cube_lifted:
            return 0
        if _within_xy(eef, hub.query_box_xy(eef), OVER_BOX_SQ):
            return 0
        if high_clearance:
            return 1
        bar = barrier_mem if barrier_mem is not None else hub.query_barrier_active()
        return int(not bar)
    if q_name == "SHOULD_LOWER_TO_BOX":
        if not is_grasped or at_drop_z:
            return 0
        return int(_within_xy(eef, hub.query_box_xy(eef), OVER_BOX_SQ))
    if q_name == "SHOULD_RELEASE_IN_BOX":
        if not is_grasped or not at_drop_z:
            return 0
        return int(_within_xy(eef, hub.query_box_xy(eef), OVER_BOX_SQ))
    raise ValueError(f"Unknown question: {q_name}")


def main():
    parser = argparse.ArgumentParser(description="Deploy a saved .bfn or .json BitFlip model.")
    parser.add_argument("model_path", help="Path to saved .bfn or .json model file")
    parser.add_argument("--robot", default="Panda", help="Target robot (e.g., Panda or IIWA)")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--noise", type=float, default=0.0, help="Brightness flicker noise (e.g., 0.45)")
    parser.add_argument("--adapt", action="store_true", help="Allow online bit-flips during deployment")
    parser.add_argument("--render", action="store_true", help="Open MuJoCo 3D viewer AND camera HUD")
    parser.add_argument("--cam", action="store_true", help="Open live Overhead + Wrist camera HUD only")
    args = parser.parse_args()

    show_cam = args.cam or args.render

    selector = MultiLayerBitFlipNet.load(args.model_path, seed=42)
    num_distractors = max(0, selector.num_flags - 9)
    st0 = selector.stats()
    print(
        f"Loaded {args.model_path} | Flags={selector.num_flags} ({num_distractors} distractors) | "
        f"L1={st0['l1_neurons_used']} W2Neg={st0['w2_neg_links']} ActiveBits={st0['active_bits']} | "
        f"Mode={'ADAPTIVE' if args.adapt else 'FROZEN ZERO-SHOT'} | TargetRobot={args.robot}"
    )

    arm_cfg = suite.load_part_controller_config(default_controller="OSC_POSITION")
    arm_cfg["input_ref_frame"] = "world"
    controller_configs = refactor_composite_controller_config(arm_cfg, args.robot, ["right"])

    env = CubeToBoxEnv(
        robots=args.robot,
        controller_configs=controller_configs,
        has_renderer=args.render,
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

    hub = LazyVisionHub(
        env.sim,
        table_z=table_z,
        camera_name="overhead_rgb",
        width=256,
        height=256,
        brightness_noise=args.noise,
        seed=2026,
    )
    noise_rng = np.random.default_rng(777)
    distractor_bound = 1 << num_distractors if num_distractors > 0 else 1

    successes = 0
    total_no = 0

    try:
        for ep in range(1, args.episodes + 1):
            barrier_on = ep % 2 == 0
            obs = env.reset()
            env.set_barrier(barrier_on)
            hub.reset_episode()

            init_act = np.zeros(env.action_dim)
            init_act[-1] = -1.0
            obs, _, _, _ = env.step(init_act)

            hub.prepare_step(obs["overhead_rgb_image"], obs["robot0_eye_in_hand_image"])
            hub.init_scene_scan(obs["robot0_eef_pos"])
            if show_cam:
                show_camera_hud(hub, args.robot, "INIT_SCENE_SCAN", 1)

            yes_count = 0
            no_count = 0
            brain_ms = 0.0
            vis_complete = False
            grasp_attempts = 0
            post_release = False
            barrier_checked = False
            barrier_mem = False

            for _ in range(520):
                eef = obs["robot0_eef_pos"]
                is_grasped = env.check_cube_grasped()
                hub.prepare_step(obs["overhead_rgb_image"], obs["robot0_eye_in_hand_image"])
                distractor_bits = (
                    int(noise_rng.integers(0, distractor_bound)) if num_distractors > 0 else 0
                )

                vis_before = hub.vision_ms
                t0 = time.perf_counter()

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
                q_name = QUESTIONS[q_idx]
                ans = verify_question(
                    q_name,
                    eef,
                    is_grasped,
                    hub,
                    post_release,
                    barrier_mem if barrier_checked else None,
                    table_z,
                    cube_nominal_z,
                    drop_z,
                )

                if args.adapt:
                    selector.update(flag_mask, q_idx, ans)
                else:
                    if ans == 1:
                        selector.step_rejected_mask = 0
                    else:
                        selector.step_rejected_mask |= 1 << q_idx

                if q_name == "IS_TASK_COMPLETE" and ans == 0 and post_release:
                    post_release = False
                    hub.invalidate_cube()

                dt_ms = (time.perf_counter() - t0) * 1000.0
                brain_ms += max(0.0, dt_ms - (hub.vision_ms - vis_before))

                if show_cam:
                    show_camera_hud(hub, args.robot, q_name, ans)

                if ans == 0:
                    no_count += 1
                    hold = np.zeros(env.action_dim)
                    hold[-1] = 1.0 if is_grasped else -1.0
                    obs, _, _, _ = env.step(hold)
                    if args.render:
                        env.render()
                    continue

                yes_count += 1
                if q_name != "SHOULD_GRASP_CUBE":
                    grasp_attempts = 0
                if q_name == "IS_TASK_COMPLETE":
                    vis_complete = True
                    break

                if q_name == "SHOULD_RELEASE_IN_BOX":
                    for settle in range(34):
                        drop_action = np.zeros(env.action_dim)
                        drop_action[-1] = -1.0
                        if settle >= 12:
                            drop_action[2] = 0.55
                        obs, _, _, _ = env.step(drop_action)
                        if args.render:
                            env.render()
                        if show_cam:
                            show_camera_hud(
                                hub,
                                args.robot,
                                "RELEASE_SETTLE",
                                None,
                                raw_over=obs["overhead_rgb_image"],
                                raw_wrist=obs["robot0_eye_in_hand_image"],
                            )
                    post_release = True
                    continue

                action = np.zeros(env.action_dim)
                if q_name == "SHOULD_MOVE_OVER_CUBE" and hub.est_cube_xy is not None:
                    target = np.array([hub.est_cube_xy[0], hub.est_cube_xy[1], safe_z])
                    action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.8, 0.8)
                    action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                    action[-1] = -1.0
                elif q_name == "SHOULD_LOWER_TO_CUBE" and hub.est_cube_xy is not None:
                    target = np.array([hub.est_cube_xy[0], hub.est_cube_xy[1], cube_nominal_z])
                    action[:2] = np.clip((target[:2] - eef[:2]) * 10.0, -0.5, 0.5)
                    action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                    action[-1] = -1.0
                elif q_name == "SHOULD_GRASP_CUBE" and hub.est_cube_xy is not None:
                    grasp_attempts += 1
                    if grasp_attempts > 25:
                        action[:3] = np.array([0.0, 0.0, 0.35])
                        action[-1] = -1.0
                        if grasp_attempts > 35:
                            grasp_attempts = 0
                    else:
                        target = np.array([hub.est_cube_xy[0], hub.est_cube_xy[1], cube_nominal_z])
                        action[:3] = np.clip((target - eef) * 2.5, -0.12, 0.12)
                        action[-1] = 1.0
                elif q_name == "SHOULD_LIFT_CUBE":
                    action[2] = np.clip((safe_z + 0.02 - eef[2]) * 6.0, -0.6, 0.6)
                    action[-1] = 1.0
                elif q_name == "SHOULD_LIFT_OVER_BARRIER":
                    action[2] = np.clip((high_safe_z + 0.02 - eef[2]) * 6.0, -0.6, 0.6)
                    action[-1] = 1.0
                elif q_name == "SHOULD_MOVE_TO_BOX" and hub.est_box_xy is not None:
                    travel_z = high_safe_z + 0.02 if barrier_mem else safe_z + 0.02
                    target = np.array([hub.est_box_xy[0], hub.est_box_xy[1], travel_z])
                    action[:2] = np.clip((target[:2] - eef[:2]) * 6.0, -0.7, 0.7)
                    action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.5, 0.5)
                    action[-1] = 1.0
                elif q_name == "SHOULD_LOWER_TO_BOX" and hub.est_box_xy is not None:
                    target = np.array([hub.est_box_xy[0], hub.est_box_xy[1], drop_z])
                    action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.5, 0.5)
                    action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                    action[-1] = 1.0

                obs, _, _, _ = env.step(action)
                if args.render:
                    env.render()

            gt_ok = env.check_cube_in_box(obs["cube_pos"]) and not env.check_cube_grasped()
            selector.record_episode_outcome(vis_complete)
            successes += int(gt_ok)
            total_no += no_count
            cams = hub.calls["over_hsv"] + hub.calls["wrist_hsv"]

            print(
                f"Ep {ep:2d} (Bar={'ON ' if barrier_on else 'OFF'}): "
                f"OK={int(gt_ok)}/{int(vis_complete)} | Yes={yes_count:3d} No={no_count:2d} | "
                f"CamFrames={cams:2d} | Vis={hub.vision_ms:5.2f}ms Brain={brain_ms:5.2f}ms"
            )

        print(f"\nDeployment Summary: {successes}/{args.episodes} succeeded | Total No={total_no}")
    finally:
        if show_cam:
            cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
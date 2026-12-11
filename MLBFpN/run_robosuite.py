"""
This is for lookup table version (v1)

import time
import numpy as np
from env_cube_in_box import CubeToBoxEnv
from brain.oracle_tree import DecisionTreeOracle, QUESTIONS
from brain.bitflip_selector import BitFlipQuestionSelector


def read_physics_state(env: CubeToBoxEnv, obs: dict) -> tuple[dict, tuple[int, ...]]:
    eef = obs["robot0_eef_pos"]
    cube = obs["cube_pos"]
    table_z = env.table_offset[2]
    box_xy = env.box_xy
    drop_z = table_z + 0.085

    xy_dist_cube = float(np.linalg.norm(eef[:2] - cube[:2]))
    z_dist_cube = float(abs(eef[2] - cube[2]))
    xy_dist_box = float(np.linalg.norm(eef[:2] - box_xy))

    is_grasped = env.check_cube_grasped()
    cube_in_box = env.check_cube_in_box(cube)

    state = {
        "xy_dist_cube": xy_dist_cube,
        "z_dist_cube": z_dist_cube,
        "over_cube": xy_dist_cube < 0.018,
        "at_cube_z": z_dist_cube < 0.018,
        "is_grasped": is_grasped,
        "cube_lifted": cube[2] > table_z + 0.11,
        "over_box": xy_dist_box < 0.025,
        "at_drop_z": abs(eef[2] - drop_z) < 0.022,
        "cube_in_box": cube_in_box,
    }
    flags = (
        int(state["over_cube"]),
        int(state["at_cube_z"]),
        int(state["is_grasped"]),
        int(state["cube_lifted"]),
        int(state["over_box"]),
        int(state["at_drop_z"]),
        int(state["cube_in_box"]),
    )
    return state, flags


env = CubeToBoxEnv(
    robots="Sawyer",
    has_renderer=True,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    render_camera=None,
    horizon=600,
)

oracle = DecisionTreeOracle()
selector = BitFlipQuestionSelector(num_flags=7, seed=None)

table_z = env.table_offset[2]
box_xy = env.box_xy
safe_z = table_z + 0.17
drop_z = table_z + 0.085

try:
    for episode in range(1, 11):
        obs = env.reset()
        yes_count = 0
        no_count = 0
        ever_grasped = False
        released_in_box = False
        last_q = "NONE"

        for step in range(500):
            eef = obs["robot0_eef_pos"]
            cube = obs["cube_pos"]

            sim_state, flags = read_physics_state(env, obs)
            if sim_state["is_grasped"]:
                ever_grasped = True

            q_idx = selector.choose_question(flags)
            q_name = QUESTIONS[q_idx]
            ans = oracle.ask(q_name, sim_state)
            selector.update(flags, q_idx, ans)

            action = np.zeros(env.action_dim)
            action[-1] = 1.0 if sim_state["is_grasped"] else -1.0

            if ans == 0:
                no_count += 1
                obs, reward, done, info = env.step(action)
                env.render()
                time.sleep(0.01)
                continue

            yes_count += 1
            last_q = q_name

            if q_name == "IS_TASK_COMPLETE":
                released_in_box = True
                break

            elif q_name == "SHOULD_MOVE_OVER_CUBE":
                target = np.array([cube[0], cube[1], safe_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.8, 0.8)
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                action[-1] = -1.0

            elif q_name == "SHOULD_LOWER_TO_CUBE":
                target = np.array([cube[0], cube[1], cube[2]])
                action[:2] = np.clip((target[:2] - eef[:2]) * 10.0, -0.5, 0.5)
                action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                action[-1] = -1.0

            elif q_name == "SHOULD_GRASP_CUBE":
                # Hold still while the gripper finishes closing
                action[:3] = 0.0
                action[-1] = 1.0

            elif q_name == "SHOULD_LIFT_CUBE":
                target = np.array([eef[0], eef[1], safe_z + 0.02])
                action[:2] = 0.0
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                action[-1] = 1.0

            elif q_name == "SHOULD_MOVE_TO_BOX":
                target = np.array([box_xy[0], box_xy[1], safe_z + 0.02])
                action[:2] = np.clip((target[:2] - eef[:2]) * 6.0, -0.7, 0.7)
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.5, 0.5)
                action[-1] = 1.0

            elif q_name == "SHOULD_LOWER_TO_BOX":
                target = np.array([box_xy[0], box_xy[1], drop_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.5, 0.5)
                action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                action[-1] = 1.0

            elif q_name == "SHOULD_RELEASE_IN_BOX":
                for settle in range(30):
                    drop_action = np.zeros(env.action_dim)
                    drop_action[-1] = -1.0
                    if settle >= 12:
                        drop_action[2] = 0.4
                    obs, reward, done, info = env.step(drop_action)
                    env.render()
                    time.sleep(0.01)
                continue

            obs, reward, done, info = env.step(action)
            env.render()
            time.sleep(0.01)

        final_in_box = env.check_cube_in_box(obs["cube_pos"]) and not env.check_cube_grasped()
        released = bool(released_in_box and final_in_box)
        selector.record_episode_outcome(released)

        print(
            f"Episode {episode:2d}: Yes={yes_count:3d}, No={no_count:2d}, "
            f"Grasped={ever_grasped}, InsideBox={final_in_box}, "
            f"Released={released}, LastQ={last_q}, "
            f"dXY={sim_state['xy_dist_cube']:.3f}, dZ={sim_state['z_dist_cube']:.3f}"
        )
finally:
    env.close()
---------------------------------------------------------------------------------------------------------------------------"""   

# the following is for bit flipping neural network (v2) (where backprop didnt work)

"""
import time
import numpy as np
import robosuite as suite
from robosuite.controllers.composite.composite_controller_factory import (
    refactor_composite_controller_config,
)
from env_cube_in_box import CubeToBoxEnv
from brain.oracle_tree import DecisionTreeOracle, QUESTIONS
from brain.bitflip_network import MultiLayerBitFlipNet

# Set to 0 for clean comparison vs lookup table; set to 16 for 8.4M-state noise test
NUM_DISTRACTORS = 16
ROBOT_NAME = "Sawyer"

FLAG_NAMES = [
    "over_cube",
    "at_cube_z",
    "is_grasped",
    "cube_lifted",
    "over_box",
    "at_drop_z",
    "cube_in_box",
] + [f"noise_{i}" for i in range(NUM_DISTRACTORS)]


def read_physics_state(env: CubeToBoxEnv, obs: dict, noise_rng: np.random.Generator):
    eef = obs["robot0_eef_pos"]
    cube = obs["cube_pos"]
    table_z = env.table_offset[2]
    box_xy = env.box_xy
    drop_z = table_z + 0.085

    xy_dist_cube = float(np.linalg.norm(eef[:2] - cube[:2]))
    z_dist_cube = float(abs(eef[2] - cube[2]))
    xy_dist_box = float(np.linalg.norm(eef[:2] - box_xy))

    is_grasped = env.check_cube_grasped()
    cube_in_box = env.check_cube_in_box(cube)

    state = {
        "xy_dist_cube": xy_dist_cube,
        "z_dist_cube": z_dist_cube,
        "over_cube": xy_dist_cube < 0.013,
        "at_cube_z": z_dist_cube < 0.010,
        "is_grasped": is_grasped,
        "cube_lifted": cube[2] > table_z + 0.11,
        "over_box": xy_dist_box < 0.025,
        "at_drop_z": abs(eef[2] - drop_z) < 0.022,
        "cube_in_box": cube_in_box,
    }
    real_flags = (
        int(state["over_cube"]),
        int(state["at_cube_z"]),
        int(state["is_grasped"]),
        int(state["cube_lifted"]),
        int(state["over_box"]),
        int(state["at_drop_z"]),
        int(state["cube_in_box"]),
    )
    if NUM_DISTRACTORS > 0:
        distractors = tuple(int(b) for b in noise_rng.integers(0, 2, size=NUM_DISTRACTORS))
        flags = real_flags + distractors
    else:
        flags = real_flags
    return state, flags


# Built-in OSC_POSITION locks the gripper to its vertical start orientation automatically
arm_cfg = suite.load_part_controller_config(default_controller="OSC_POSITION")
arm_cfg["input_ref_frame"] = "world"
controller_configs = refactor_composite_controller_config(
    arm_cfg, ROBOT_NAME, ["right"]
)

env = CubeToBoxEnv(
    robots=ROBOT_NAME,
    controller_configs=controller_configs,
    has_renderer=True,        # Set False for fast headless benchmarking
    has_offscreen_renderer=False,
    use_camera_obs=False,
    render_camera=None,
    horizon=600,
)

oracle = DecisionTreeOracle()
selector = MultiLayerBitFlipNet(num_flags=7 + NUM_DISTRACTORS, h1_size=64, h2_size=32)
noise_rng = np.random.default_rng()

table_z = env.table_offset[2]
box_xy = env.box_xy
safe_z = table_z + 0.17
drop_z = table_z + 0.085

try:
    for episode in range(1, 16):
        obs = env.reset()
        yes_count = 0
        no_count = 0
        ever_grasped = False
        released_in_box = False
        last_q = "NONE"
        grasp_attempts = 0

        for step in range(500):
            eef = obs["robot0_eef_pos"]
            cube = obs["cube_pos"]

            sim_state, flags = read_physics_state(env, obs, noise_rng)
            if sim_state["is_grasped"]:
                ever_grasped = True

            q_idx = selector.choose_question(flags)
            q_name = QUESTIONS[q_idx]
            ans = oracle.ask(q_name, sim_state)
            selector.update(flags, q_idx, ans)

            action = np.zeros(env.action_dim)
            action[-1] = 1.0 if sim_state["is_grasped"] else -1.0

            if ans == 0:
                no_count += 1
                obs, reward, done, info = env.step(action)
                if env.has_renderer:
                    env.render()
                    time.sleep(0.008)
                continue

            yes_count += 1
            last_q = q_name
            if q_name != "SHOULD_GRASP_CUBE":
                grasp_attempts = 0

            if q_name == "IS_TASK_COMPLETE":
                released_in_box = True
                break

            elif q_name == "SHOULD_MOVE_OVER_CUBE":
                target = np.array([cube[0], cube[1], safe_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.8, 0.8)
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                action[-1] = -1.0

            elif q_name == "SHOULD_LOWER_TO_CUBE":
                target = np.array([cube[0], cube[1], cube[2]])
                action[:2] = np.clip((target[:2] - eef[:2]) * 10.0, -0.5, 0.5)
                action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                action[-1] = -1.0

            elif q_name == "SHOULD_GRASP_CUBE":
                grasp_attempts += 1
                if grasp_attempts > 25:
                    action[:3] = np.array([0.0, 0.0, 0.35])
                    action[-1] = -1.0
                    if grasp_attempts > 35:
                        grasp_attempts = 0
                else:
                    target = np.array([cube[0], cube[1], cube[2]])
                    action[:3] = np.clip((target - eef) * 2.5, -0.12, 0.12)
                    action[-1] = 1.0

            elif q_name == "SHOULD_LIFT_CUBE":
                target = np.array([eef[0], eef[1], safe_z + 0.02])
                action[:2] = 0.0
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                action[-1] = 1.0

            elif q_name == "SHOULD_MOVE_TO_BOX":
                target = np.array([box_xy[0], box_xy[1], safe_z + 0.02])
                action[:2] = np.clip((target[:2] - eef[:2]) * 6.0, -0.7, 0.7)
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.5, 0.5)
                action[-1] = 1.0

            elif q_name == "SHOULD_LOWER_TO_BOX":
                target = np.array([box_xy[0], box_xy[1], drop_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.5, 0.5)
                action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                action[-1] = 1.0

            elif q_name == "SHOULD_RELEASE_IN_BOX":
                for settle in range(30):
                    drop_action = np.zeros(env.action_dim)
                    drop_action[-1] = -1.0
                    if settle >= 12:
                        drop_action[2] = 0.4
                    obs, reward, done, info = env.step(drop_action)
                    if env.has_renderer:
                        env.render()
                        time.sleep(0.008)
                continue

            obs, reward, done, info = env.step(action)
            if env.has_renderer:
                env.render()
                time.sleep(0.008)

        final_in_box = env.check_cube_in_box(obs["cube_pos"]) and not env.check_cube_grasped()
        released = bool(released_in_box and final_in_box)
        selector.record_episode_outcome(released)

        st = selector.stats()
        print(
            f"Ep {episode:2d}: Yes={yes_count:3d}, No={no_count:3d}, "
            f"Released={released}, L1={st['l1_neurons_used']}, "
            f"ActiveBits={st['active_bits']}, Flips={st['total_bit_flips']}, "
            f"LastQ={last_q}"
        )

    print("\n--- Distilled Binary Logic Rules (Zero Weights / Zero Gradients) ---")
    print(selector.explain_rules(FLAG_NAMES))
finally:
    env.close()
----------------------------------------------------------------------------------------------------------------------------------------"""

# the following tests with the exception condition where a literall barrier is set. (v3)
import time
import numpy as np
import robosuite as suite
from robosuite.controllers.composite.composite_controller_factory import (
    refactor_composite_controller_config,
)
from env_cube_in_box import CubeToBoxEnv
from brain.oracle_tree import DecisionTreeOracle, QUESTIONS
from brain.bitflip_network import MultiLayerBitFlipNet

NUM_DISTRACTORS = 16
ROBOT_NAME = "Panda"  # Works cleanly on "IIWA" and "Panda"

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


def read_physics_state(env: CubeToBoxEnv, obs: dict, noise_rng: np.random.Generator):
    eef = obs["robot0_eef_pos"]
    cube = obs["cube_pos"]
    table_z = env.table_offset[2]
    box_xy = env.box_xy
    drop_z = table_z + 0.085

    xy_dist_cube = float(np.linalg.norm(eef[:2] - cube[:2]))
    z_dist_cube = float(abs(eef[2] - cube[2]))
    xy_dist_box = float(np.linalg.norm(eef[:2] - box_xy))

    is_grasped = env.check_cube_grasped()
    cube_in_box = env.check_cube_in_box(cube)

    state = {
        "xy_dist_cube": xy_dist_cube,
        "z_dist_cube": z_dist_cube,
        "over_cube": xy_dist_cube < 0.013,
        "at_cube_z": z_dist_cube < 0.010,
        "is_grasped": is_grasped,
        "cube_lifted": cube[2] > table_z + 0.11,
        "high_clearance": cube[2] > table_z + 0.20,
        "barrier_active": env.barrier_active,
        "over_box": xy_dist_box < 0.025,
        "at_drop_z": abs(eef[2] - drop_z) < 0.022,
        "cube_in_box": cube_in_box,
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
    return state, flags


arm_cfg = suite.load_part_controller_config(default_controller="OSC_POSITION")
arm_cfg["input_ref_frame"] = "world"
controller_configs = refactor_composite_controller_config(
    arm_cfg, ROBOT_NAME, ["right"]
)

env = CubeToBoxEnv(
    robots=ROBOT_NAME,
    controller_configs=controller_configs,
    has_renderer=True,        # Set False for instant headless benchmarking
    has_offscreen_renderer=False,
    use_camera_obs=False,
    render_camera=None,
    horizon=600,
)

oracle = DecisionTreeOracle()
selector = MultiLayerBitFlipNet(num_flags=9 + NUM_DISTRACTORS, h1_size=64, h2_size=32)
noise_rng = np.random.default_rng()

table_z = env.table_offset[2]
box_xy = env.box_xy
safe_z = table_z + 0.16
high_safe_z = table_z + 0.26
drop_z = table_z + 0.085

# Ep 1: OFF -> Ep 2 & 3: ON (forces W2_neg veto on Ep 3) -> alternating ON/OFF
BARRIER_SCHEDULE = [False, True, True] + [ep % 2 == 1 for ep in range(4, 21)]

try:
    for episode, barrier_on in enumerate(BARRIER_SCHEDULE, start=1):
        obs = env.reset()
        env.set_barrier(barrier_on)

        yes_count = 0
        no_count = 0
        released_in_box = False
        hit_barrier = False
        last_q = "NONE"
        grasp_attempts = 0

        for step in range(500):
            eef = obs["robot0_eef_pos"]
            cube = obs["cube_pos"]

            sim_state, flags = read_physics_state(env, obs, noise_rng)
            if env.check_barrier_hit():
                hit_barrier = True

            q_idx = selector.choose_question(flags)
            q_name = QUESTIONS[q_idx]
            ans = oracle.ask(q_name, sim_state)
            selector.update(flags, q_idx, ans)

            action = np.zeros(env.action_dim)
            action[-1] = 1.0 if sim_state["is_grasped"] else -1.0

            if ans == 0:
                no_count += 1
                obs, reward, done, info = env.step(action)
                if env.has_renderer:
                    env.render()
                    time.sleep(0.008)
                continue

            yes_count += 1
            last_q = q_name
            if q_name != "SHOULD_GRASP_CUBE":
                grasp_attempts = 0

            if q_name == "IS_TASK_COMPLETE":
                released_in_box = True
                break

            elif q_name == "SHOULD_MOVE_OVER_CUBE":
                target = np.array([cube[0], cube[1], safe_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.8, 0.8)
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.6, 0.6)
                action[-1] = -1.0

            elif q_name == "SHOULD_LOWER_TO_CUBE":
                target = np.array([cube[0], cube[1], cube[2]])
                action[:2] = np.clip((target[:2] - eef[:2]) * 10.0, -0.5, 0.5)
                action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                action[-1] = -1.0

            elif q_name == "SHOULD_GRASP_CUBE":
                grasp_attempts += 1
                if grasp_attempts > 25:
                    action[:3] = np.array([0.0, 0.0, 0.35])
                    action[-1] = -1.0
                    if grasp_attempts > 35:
                        grasp_attempts = 0
                else:
                    target = np.array([cube[0], cube[1], cube[2]])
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

            elif q_name == "SHOULD_MOVE_TO_BOX":
                travel_z = high_safe_z + 0.02 if sim_state["barrier_active"] else safe_z + 0.02
                target = np.array([box_xy[0], box_xy[1], travel_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 6.0, -0.7, 0.7)
                action[2] = np.clip((target[2] - eef[2]) * 6.0, -0.5, 0.5)
                action[-1] = 1.0

            elif q_name == "SHOULD_LOWER_TO_BOX":
                target = np.array([box_xy[0], box_xy[1], drop_z])
                action[:2] = np.clip((target[:2] - eef[:2]) * 8.0, -0.5, 0.5)
                action[2] = np.clip((target[2] - eef[2]) * 5.0, -0.45, 0.45)
                action[-1] = 1.0

            elif q_name == "SHOULD_RELEASE_IN_BOX":
                for settle in range(30):
                    drop_action = np.zeros(env.action_dim)
                    drop_action[-1] = -1.0
                    if settle >= 12:
                        drop_action[2] = 0.4
                    obs, reward, done, info = env.step(drop_action)
                    if env.has_renderer:
                        env.render()
                        time.sleep(0.008)
                continue

            obs, reward, done, info = env.step(action)
            if env.has_renderer:
                env.render()
                time.sleep(0.008)

        final_in_box = env.check_cube_in_box(obs["cube_pos"]) and not env.check_cube_grasped()
        released = bool(released_in_box and final_in_box)
        selector.record_episode_outcome(released)

        st = selector.stats()
        print(
            f"Ep {episode:2d} (Barrier={'ON ' if barrier_on else 'OFF'}): "
            f"Yes={yes_count:3d}, No={no_count:3d}, Released={released}, "
            f"HitBarrier={hit_barrier}, L1={st['l1_neurons_used']}, "
            f"W2Neg={st['w2_neg_links']}, Backprop={st['backprop_events']}, "
            f"ActiveBits={st['active_bits']}, Flips={st['total_bit_flips']}"
        )

    print("\n--- Distilled Binary Logic Rules (Zero Weights / Zero Gradients) ---")
    print(selector.explain_rules(FLAG_NAMES))
finally:
    env.close()
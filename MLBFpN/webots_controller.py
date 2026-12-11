import sys
from pathlib import Path

sys.path.append(str(Path.home() / "robot_theory"))

from controller import Robot
from brain.oracle_tree import DecisionTreeOracle, QUESTIONS
from brain.bitflip_selector import BitFlipQuestionSelector


robot = Robot()
timestep = int(robot.getBasicTimeStep())

oracle = DecisionTreeOracle()
selector = BitFlipQuestionSelector()
flags = (0, 0, 0, 0)

while robot.step(timestep) != -1:
    # Populate from Webots GPS / TouchSensor / Camera nodes
    sim_state = {
        "xy_dist_to_ball": 0.1,
        "z_dist_to_ball": 0.1,
        "gripper_touching_ball": False,
        "xy_dist_to_box": 0.2,
        "ball_inside_box": False,
    }

    q_idx = selector.choose_question(flags)
    ans = oracle.ask(QUESTIONS[q_idx], sim_state)
    selector.update(flags, q_idx, ans)

    if ans == 1:
        # Drive your Webots arm motors here
        pass
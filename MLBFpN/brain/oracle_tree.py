QUESTIONS = [
    "SHOULD_MOVE_OVER_CUBE",
    "SHOULD_LOWER_TO_CUBE",
    "SHOULD_GRASP_CUBE",
    "SHOULD_LIFT_CUBE",
    "SHOULD_LIFT_OVER_BARRIER",
    "SHOULD_MOVE_TO_BOX",
    "SHOULD_LOWER_TO_BOX",
    "SHOULD_RELEASE_IN_BOX",
    "IS_TASK_COMPLETE",
]


class DecisionTreeOracle:
    """Strictly binary Yes (1) / No (0) oracle with a compound barrier exception."""

    def ask(self, question: str, state: dict) -> int:
        over_cube = state["over_cube"]
        at_cube_z = state["at_cube_z"]
        is_grasped = state["is_grasped"]
        cube_lifted = state["cube_lifted"]
        high_clearance = state["high_clearance"]
        barrier_active = state["barrier_active"]
        over_box = state["over_box"]
        at_drop_z = state["at_drop_z"]
        cube_in_box = state["cube_in_box"]

        barrier_blocks = barrier_active and not high_clearance

        if question == "IS_TASK_COMPLETE":
            return int(cube_in_box and not is_grasped)
        if question == "SHOULD_MOVE_OVER_CUBE":
            return int(not cube_in_box and not is_grasped and not over_cube)
        if question == "SHOULD_LOWER_TO_CUBE":
            return int(not cube_in_box and not is_grasped and over_cube and not at_cube_z)
        if question == "SHOULD_GRASP_CUBE":
            return int(not cube_in_box and not is_grasped and over_cube and at_cube_z)
        if question == "SHOULD_LIFT_CUBE":
            return int(is_grasped and not over_box and not cube_lifted)
        if question == "SHOULD_LIFT_OVER_BARRIER":
            return int(is_grasped and not over_box and cube_lifted and barrier_blocks)
        if question == "SHOULD_MOVE_TO_BOX":
            return int(is_grasped and not over_box and cube_lifted and not barrier_blocks)
        if question == "SHOULD_LOWER_TO_BOX":
            return int(is_grasped and over_box and not at_drop_z)
        if question == "SHOULD_RELEASE_IN_BOX":
            return int(is_grasped and over_box and at_drop_z)

        raise ValueError(f"Unknown question: {question}")
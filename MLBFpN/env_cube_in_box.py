
# this code is just cube placed in box.(Forward prop only) (Backpropogation did not fire (W_neg did not fire) only forward propagation worked)
"""

import xml.etree.ElementTree as ET
import numpy as np
from robosuite.environments.manipulation.lift import Lift
from robosuite.utils.placement_samplers import UniformRandomSampler


class CubeToBoxEnv(Lift):
    #Lift table with a physical open-top box mounted next to the red cube.

    def __init__(self, **kwargs):
        self.box_xy = np.array([0.0, 0.17])   # Box center on table
        self.box_inner_half = 0.065           # 13 cm x 13 cm inner cavity
        self.box_wall_thick = 0.010           # 1 cm thick walls
        self.box_wall_height = 0.055          # 5.5 cm wall height
        self.box_floor_thick = 0.006          # 6 mm floor thickness
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()

        # Spawn the red cube on the table next to the empty box (never inside it)
        self.placement_initializer = UniformRandomSampler(
            name="ObjectSampler",
            mujoco_objects=self.cube,
            x_range=[-0.05, 0.05],
            y_range=[-0.15, -0.05],
            rotation=(-0.2, 0.2),
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
        )

        # Build a static physical open-top box directly on the tabletop
        bx, by = self.box_xy
        table_z = self.table_offset[2]
        ih = self.box_inner_half
        wt = self.box_wall_thick
        wh = self.box_wall_height
        ft = self.box_floor_thick
        oh = ih + wt

        box_body = ET.SubElement(
            self.model.worldbody,
            "body",
            name="target_box",
            pos=f"{bx} {by} {table_z}",
        )

        panels = [
            # (name, half-sizes, center pos, rgba)
            ("floor", (oh, oh, ft / 2), (0.0, 0.0, ft / 2), "0.12 0.28 0.48 1"),
            ("wall_px", (wt / 2, oh, wh / 2), (ih + wt / 2, 0.0, ft + wh / 2), "0.20 0.55 0.85 1"),
            ("wall_nx", (wt / 2, oh, wh / 2), (-(ih + wt / 2), 0.0, ft + wh / 2), "0.20 0.55 0.85 1"),
            ("wall_py", (ih, wt / 2, wh / 2), (0.0, ih + wt / 2, ft + wh / 2), "0.20 0.55 0.85 1"),
            ("wall_ny", (ih, wt / 2, wh / 2), (0.0, -(ih + wt / 2), ft + wh / 2), "0.20 0.55 0.85 1"),
        ]

        for name, size, pos, rgba in panels:
            size_s = f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}"
            pos_s = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
            # Collision geom (group 0)
            ET.SubElement(
                box_body,
                "geom",
                name=f"target_box_{name}_col",
                type="box",
                size=size_s,
                pos=pos_s,
                group="0",
                contype="1",
                conaffinity="1",
                condim="3",
                friction="1.0 0.005 0.0001",
                rgba=rgba,
            )
            # Visual geom (group 1 so it renders brightly in MuJoCo viewer)
            ET.SubElement(
                box_body,
                "geom",
                name=f"target_box_{name}_vis",
                type="box",
                size=size_s,
                pos=pos_s,
                group="1",
                contype="0",
                conaffinity="0",
                rgba=rgba,
            )

    def _get_gripper(self):
        g = self.robots[0].gripper
        return g[self.robots[0].arms[0]] if isinstance(g, dict) else g

    def check_cube_grasped(self) -> bool:
        #True only when both gripper pads physically contact the cube.
        return bool(
            self._check_grasp(
                gripper=self._get_gripper(),
                object_geoms=self.cube.contact_geoms,
            )
        )

    def check_cube_in_box(self, cube_pos: np.ndarray) -> bool:
        #True only when the cube is physically resting inside the box walls.
        table_z = self.table_offset[2]
        margin = 0.015  # Cube half-width clearance from inner walls
        in_x = abs(cube_pos[0] - self.box_xy[0]) < (self.box_inner_half - margin)
        in_y = abs(cube_pos[1] - self.box_xy[1]) < (self.box_inner_half - margin)
        in_z = (table_z <= cube_pos[2] <= table_z + self.box_wall_height)
        return bool(in_x and in_y and in_z)
-----------------------------------------------------------------------------------------------"""
        
# The following script includes a barrier(a literal wall) that acts as an exception rule, which is necessary for backpropagation to work (W_neg)


import xml.etree.ElementTree as ET
import numpy as np
from robosuite.environments.manipulation.lift import Lift
from robosuite.utils.placement_samplers import UniformRandomSampler


class CubeToBoxEnv(Lift):
    """Lift table with an open-top box and a retractable physical barrier wall."""

    def __init__(self, **kwargs):
        self.box_xy = np.array([0.0, 0.17])
        self.box_inner_half = 0.065
        self.box_wall_thick = 0.010
        self.box_wall_height = 0.055
        self.box_floor_thick = 0.006

        # Retractable hazard barrier placed between the cube (y <= -0.05) and box (y >= 0.095)
        self.barrier_y = 0.04
        self.barrier_height = 0.13
        self.barrier_active = False
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()

        self.placement_initializer = UniformRandomSampler(
            name="ObjectSampler",
            mujoco_objects=self.cube,
            x_range=[-0.05, 0.05],
            y_range=[-0.15, -0.05],
            rotation=(-0.2, 0.2),
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
        )

        # 1. Static physical open-top box on the tabletop
        bx, by = self.box_xy
        table_z = self.table_offset[2]
        ih = self.box_inner_half
        wt = self.box_wall_thick
        wh = self.box_wall_height
        ft = self.box_floor_thick
        oh = ih + wt

        box_body = ET.SubElement(
            self.model.worldbody,
            "body",
            name="target_box",
            pos=f"{bx} {by} {table_z}",
        )

        panels = [
            ("floor", (oh, oh, ft / 2), (0.0, 0.0, ft / 2), "0.12 0.28 0.48 1"),
            ("wall_px", (wt / 2, oh, wh / 2), (ih + wt / 2, 0.0, ft + wh / 2), "0.20 0.55 0.85 1"),
            ("wall_nx", (wt / 2, oh, wh / 2), (-(ih + wt / 2), 0.0, ft + wh / 2), "0.20 0.55 0.85 1"),
            ("wall_py", (ih, wt / 2, wh / 2), (0.0, ih + wt / 2, ft + wh / 2), "0.20 0.55 0.85 1"),
            ("wall_ny", (ih, wt / 2, wh / 2), (0.0, -(ih + wt / 2), ft + wh / 2), "0.20 0.55 0.85 1"),
        ]

        for name, size, pos, rgba in panels:
            size_s = f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}"
            pos_s = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
            ET.SubElement(
                box_body,
                "geom",
                name=f"target_box_{name}_col",
                type="box",
                size=size_s,
                pos=pos_s,
                group="0",
                contype="1",
                conaffinity="1",
                condim="3",
                friction="1.0 0.005 0.0001",
                rgba=rgba,
            )
            ET.SubElement(
                box_body,
                "geom",
                name=f"target_box_{name}_vis",
                type="box",
                size=size_s,
                pos=pos_s,
                group="1",
                contype="0",
                conaffinity="0",
                rgba=rgba,
            )

        # 2. Retractable physical barrier wall (mocap body so it raises/lowers between episodes)
        bh = self.barrier_height
        barrier_body = ET.SubElement(
            self.model.worldbody,
            "body",
            name="barrier_wall",
            mocap="true",
            pos=f"0.0 {self.barrier_y} {table_z - 0.50}",
        )
        b_size = f"0.1800 0.0080 {bh / 2:.4f}"
        b_pos = f"0.0000 0.0000 {bh / 2:.4f}"
        b_rgba = "0.10 0.85 0.15 1"  # Bright green (never clashes with IIWA's orange arm)

        ET.SubElement(
            barrier_body,
            "geom",
            name="barrier_wall_col",
            type="box",
            size=b_size,
            pos=b_pos,
            group="0",
            contype="1",
            conaffinity="1",
            condim="3",
            rgba=b_rgba,
        )
        ET.SubElement(
            barrier_body,
            "geom",
            name="barrier_wall_vis",
            type="box",
            size=b_size,
            pos=b_pos,
            group="1",
            contype="0",
            conaffinity="0",
            rgba=b_rgba,
        )
        ET.SubElement(
         self.model.worldbody,
         "camera",
         name="overhead_rgb",
         pos=f"0.0 0.0 {table_z + 0.85:.4f}",
         quat="1 0 0 0",
         fovy="45",
     )

    def set_barrier(self, active: bool) -> None:
        """Raise the barrier onto the table (True) or retract it beneath the table (False)."""
        self.barrier_active = bool(active)
        mocap_id = self.sim.model.body_mocapid[self.sim.model.body_name2id("barrier_wall")]
        z_base = self.table_offset[2] if self.barrier_active else self.table_offset[2] - 0.50
        self.sim.data.mocap_pos[mocap_id] = np.array([0.0, self.barrier_y, z_base])
        self.sim.forward()

    def _get_gripper(self):
        g = self.robots[0].gripper
        return g[self.robots[0].arms[0]] if isinstance(g, dict) else g

    def check_cube_grasped(self) -> bool:
        return bool(
            self._check_grasp(
                gripper=self._get_gripper(),
                object_geoms=self.cube.contact_geoms,
            )
        )

    def check_cube_in_box(self, cube_pos: np.ndarray) -> bool:
        table_z = self.table_offset[2]
        margin = 0.015
        in_x = abs(cube_pos[0] - self.box_xy[0]) < (self.box_inner_half - margin)
        in_y = abs(cube_pos[1] - self.box_xy[1]) < (self.box_inner_half - margin)
        in_z = table_z <= cube_pos[2] <= table_z + self.box_wall_height
        return bool(in_x and in_y and in_z)

    def check_barrier_hit(self) -> bool:
        """True if either the cube or gripper physically collides with the barrier."""
        if not self.barrier_active:
            return False
        return bool(
            self.check_contact(self.cube, ["barrier_wall_col"])
            or self.check_contact(self._get_gripper(), ["barrier_wall_col"])
        )
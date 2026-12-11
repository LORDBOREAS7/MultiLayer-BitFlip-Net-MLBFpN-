import time
import cv2
import numpy as np
import robosuite.macros as macros
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix,
    get_camera_intrinsic_matrix,
)


class LazyVisionHub:
    """
    On-demand dual-camera HSV perception hub for Phase B Query-Cost Benchmarking.
    - Separates simulated lighting/Gaussian sensor noise (`prepare_step`) from
      timed robot CPU vision (`vision_ms`), eliminating the 6ms/frame NumPy artifact.
    - Converts each camera frame RGB->HSV lazily (at most once per step, only if queried).
    - Tracks exact camera frame decodes, individual HSV channel calls, and OpenCV CPU ms.
    """

    def __init__(
        self,
        sim,
        table_z: float,
        camera_name: str = "overhead_rgb",
        width: int = 256,
        height: int = 256,
        brightness_noise: float = 0.0,
        seed: int | None = None,
    ):
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.table_z = float(table_z)
        self.brightness_noise = float(brightness_noise)
        self.rng = np.random.default_rng(seed)
        self._morph_kernel = np.ones((3, 3), dtype=np.uint8)

        # Pinhole geometry for overhead ray-plane projection
        self.K = get_camera_intrinsic_matrix(sim, camera_name, height, width)
        self.T_world_cam = get_camera_extrinsic_matrix(sim, camera_name)
        self.fx, self.fy = self.K[0, 0], self.K[1, 1]
        self.cx, self.cy = self.K[0, 2], self.K[1, 2]
        self.cam_origin = self.T_world_cam[:3, 3]
        self.cam_rot = self.T_world_cam[:3, :3]

        self.reset_episode()

    def reset_episode(self) -> None:
        self.est_cube_xy: np.ndarray | None = None
        self.est_box_xy: np.ndarray | None = None
        self.box_bbox_px: tuple[int, int, int, int] | None = None
        self.max_blue_area: float = 0.0
        self.box_locked: bool = False

        # Per-step buffers & lazy caches
        self._over_rgb: np.ndarray | None = None
        self._wrist_rgb: np.ndarray | None = None
        self._over_hsv: np.ndarray | None = None
        self._wrist_hsv: np.ndarray | None = None
        self._step_red_blob = None
        self._step_red_ran = False
        self._step_blue_ran = False
        self._step_green_val: bool | None = None
        self._step_in_box_val: bool | None = None

        # Episode telemetry
        self.vision_ms: float = 0.0
        self.sim_noise_ms: float = 0.0
        self.calls = {
            "over_hsv": 0,
            "wrist_hsv": 0,
            "red": 0,
            "blue": 0,
            "green": 0,
            "wrist": 0,
        }

    def invalidate_cube(self) -> None:
        self.est_cube_xy = None

    def _sim_capture(self, raw_rgb: np.ndarray, room_scale: float) -> np.ndarray:
        """Simulates physical camera frame arrival (outside robot CPU compute budget)."""
        img = raw_rgb[::-1] if macros.IMAGE_CONVENTION == "opengl" else raw_rgb
        if self.brightness_noise > 0.0:
            noisy = img.astype(np.float32) * room_scale + self.rng.normal(
                0.0, 6.0 * self.brightness_noise, img.shape
            )
            return np.clip(noisy, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    def prepare_step(self, raw_overhead_rgb: np.ndarray, raw_wrist_rgb: np.ndarray) -> None:
        """
        Loads the current step's raw camera frames BEFORE the robot CPU timer starts.
        Any simulated brightness flicker / Gaussian noise is timed strictly in sim_noise_ms.
        """
        t0 = time.perf_counter()
        room_scale = (
            float(self.rng.uniform(1.0 - self.brightness_noise, 1.0 + self.brightness_noise))
            if self.brightness_noise > 0.0
            else 1.0
        )
        self._over_rgb = self._sim_capture(raw_overhead_rgb, room_scale)
        self._wrist_rgb = self._sim_capture(raw_wrist_rgb, room_scale)
        self.sim_noise_ms += (time.perf_counter() - t0) * 1000.0

        # Clear per-step lazy caches
        self._over_hsv = None
        self._wrist_hsv = None
        self._step_red_blob = None
        self._step_red_ran = False
        self._step_blue_ran = False
        self._step_green_val = None
        self._step_in_box_val = None

    def _pixel_to_world_xy(self, u: float, v: float, z_plane: float) -> np.ndarray:
        d_cam = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        d_world = self.cam_rot @ d_cam
        t = (z_plane - self.cam_origin[2]) / d_world[2]
        return (self.cam_origin + t * d_world)[:2]

    @staticmethod
    def _red_mask(hsv: np.ndarray) -> np.ndarray:
        r1 = cv2.inRange(hsv, np.array([0, 95, 45]), np.array([7, 255, 255]))
        r2 = cv2.inRange(hsv, np.array([170, 95, 45]), np.array([179, 255, 255]))
        return cv2.bitwise_or(r1, r2)

    @staticmethod
    def _blue_mask(hsv: np.ndarray) -> np.ndarray:
        return cv2.inRange(hsv, np.array([95, 75, 40]), np.array([130, 255, 255]))

    @staticmethod
    def _largest_blob(mask: np.ndarray, min_area: float):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < min_area:
            return None
        m = cv2.moments(largest)
        if m["m00"] <= 1e-6:
            return None
        u = m["m10"] / m["m00"]
        v = m["m01"] / m["m00"]
        x, y, w, h = cv2.boundingRect(largest)
        return {"u": u, "v": v, "area": area, "bbox": (x, y, w, h)}

    def _ensure_overhead_hsv(self) -> np.ndarray:
        if self._over_hsv is None:
            self._over_hsv = cv2.cvtColor(self._over_rgb, cv2.COLOR_RGB2HSV)
            self.calls["over_hsv"] += 1
        return self._over_hsv

    def _ensure_wrist_hsv(self) -> np.ndarray:
        if self._wrist_hsv is None:
            self._wrist_hsv = cv2.cvtColor(self._wrist_rgb, cv2.COLOR_RGB2HSV)
            self.calls["wrist_hsv"] += 1
        return self._wrist_hsv

    def _run_overhead_red(self):
        if not self._step_red_ran:
            hsv = self._ensure_overhead_hsv()
            self._step_red_blob = self._largest_blob(self._red_mask(hsv), min_area=20.0)
            self._step_red_ran = True
            self.calls["red"] += 1
        return self._step_red_blob

    def _run_overhead_blue(self, eef_pos: np.ndarray) -> None:
        if self._step_blue_ran:
            return
        hsv = self._ensure_overhead_hsv()
        blue_blob = self._largest_blob(self._blue_mask(hsv), min_area=250.0)
        self._step_blue_ran = True
        self.calls["blue"] += 1
        if blue_blob is not None:
            area = float(blue_blob["area"])
            bx, by, bw, bh = blue_blob["bbox"]
            box_center_xy = self._pixel_to_world_xy(bx + bw / 2.0, by + bh / 2.0, self.table_z + 0.030)
            eef_clear = self.est_box_xy is None or np.linalg.norm(eef_pos[:2] - box_center_xy) > 0.08
            if eef_clear and area >= self.max_blue_area * 0.96:
                self.max_blue_area = max(self.max_blue_area, area)
                self.est_box_xy = box_center_xy
                self.box_bbox_px = (bx, by, bw, bh)
                self.box_locked = True

    def init_scene_scan(self, eef_pos: np.ndarray) -> None:
        """Initial 1-frame scene localization (red cube + static max-area blue box lock)."""
        t0 = time.perf_counter()
        self._run_overhead_blue(eef_pos)
        red_blob = self._run_overhead_red()
        if red_blob is not None:
            self.est_cube_xy = self._pixel_to_world_xy(red_blob["u"], red_blob["v"], self.table_z + 0.036)
        self.vision_ms += (time.perf_counter() - t0) * 1000.0

    def sense_eager_all(self, eef_pos: np.ndarray, is_grasped: bool) -> dict:
        """Baseline A (EagerTree): polls BOTH cameras and ALL 4 HSV pipelines every step."""
        t0 = time.perf_counter()
        self._run_overhead_blue(eef_pos)
        red_blob = self._run_overhead_red()

        hsv_over = self._ensure_overhead_hsv()
        green_mask = cv2.inRange(hsv_over, np.array([40, 90, 45]), np.array([85, 255, 255]))
        barrier_active = int(np.count_nonzero(green_mask)) >= 120
        self._step_green_val = barrier_active
        self.calls["green"] += 1

        overhead_in_box = False
        if not is_grasped and red_blob is not None and self.box_bbox_px is not None:
            bx, by, bw, bh = self.box_bbox_px
            mx, my = max(4.0, bw * 0.14), max(4.0, bh * 0.14)
            overhead_in_box = bool(
                (bx + mx) <= red_blob["u"] <= (bx + bw - mx)
                and (by + my) <= red_blob["v"] <= (by + bh - my)
            )

        wrist_in_box = self._run_wrist_verify(is_grasped)
        cube_in_box = bool(overhead_in_box or wrist_in_box)
        self._step_in_box_val = cube_in_box

        if red_blob is not None and not is_grasped and not cube_in_box:
            cand_xy = self._pixel_to_world_xy(red_blob["u"], red_blob["v"], self.table_z + 0.036)
            if self.est_cube_xy is None or np.linalg.norm(eef_pos[:2] - cand_xy) > 0.055:
                self.est_cube_xy = (
                    cand_xy if self.est_cube_xy is None else 0.7 * cand_xy + 0.3 * self.est_cube_xy
                )

        self.vision_ms += (time.perf_counter() - t0) * 1000.0
        return {
            "est_cube_xy": self.est_cube_xy,
            "est_box_xy": self.est_box_xy,
            "barrier_active": barrier_active,
            "cube_in_box": cube_in_box,
        }

    def _run_wrist_verify(self, is_grasped: bool) -> bool:
        hsv = self._ensure_wrist_hsv()
        red_blob = self._largest_blob(self._red_mask(hsv), min_area=35.0)
        blue_mask = cv2.morphologyEx(self._blue_mask(hsv), cv2.MORPH_OPEN, self._morph_kernel)
        self.calls["wrist"] += 1

        if is_grasped or red_blob is None:
            return False
        blue_ys, blue_xs = np.nonzero(blue_mask)
        if len(blue_xs) < 400:
            return False
        bx, by = int(blue_xs.min()), int(blue_ys.min())
        bw, bh = int(blue_xs.max() - bx + 1), int(blue_ys.max() - by + 1)
        if bw < 30 or bh < 30:
            return False
        mx, my = max(5.0, bw * 0.10), max(5.0, bh * 0.10)
        return bool(
            (bx + mx) <= red_blob["u"] <= (bx + bw - mx)
            and (by + my) <= red_blob["v"] <= (by + bh - my)
        )

    # --- Lazy on-demand sensor queries (timed strictly in vision_ms) ---

    def query_cube_xy(self, eef_pos: np.ndarray, is_grasped: bool) -> np.ndarray | None:
        """Refines cube XY via overhead red channel ONLY when unoccluded and not grasped."""
        if is_grasped:
            return self.est_cube_xy
        if self.est_cube_xy is not None and np.linalg.norm(eef_pos[:2] - self.est_cube_xy) <= 0.055:
            return self.est_cube_xy  # Wrist occludes overhead view; keep latched target

        t0 = time.perf_counter()
        red_blob = self._run_overhead_red()
        if red_blob is not None:
            cand_xy = self._pixel_to_world_xy(red_blob["u"], red_blob["v"], self.table_z + 0.036)
            if self.est_cube_xy is None or np.linalg.norm(eef_pos[:2] - cand_xy) > 0.055:
                self.est_cube_xy = (
                    cand_xy if self.est_cube_xy is None else 0.7 * cand_xy + 0.3 * self.est_cube_xy
                )
        self.vision_ms += (time.perf_counter() - t0) * 1000.0
        return self.est_cube_xy

    def query_box_xy(self, eef_pos: np.ndarray) -> np.ndarray | None:
        """Uses locked static box XY once acquired; runs overhead blue only if unlocked."""
        if self.box_locked and self.est_box_xy is not None:
            return self.est_box_xy
        t0 = time.perf_counter()
        self._run_overhead_blue(eef_pos)
        self.vision_ms += (time.perf_counter() - t0) * 1000.0
        return self.est_box_xy

    def query_barrier_active(self) -> bool:
        """Checks overhead green barrier mask lazily (cached within step)."""
        if self._step_green_val is not None:
            return self._step_green_val
        t0 = time.perf_counter()
        hsv = self._ensure_overhead_hsv()
        green_mask = cv2.inRange(hsv, np.array([40, 90, 45]), np.array([85, 255, 255]))
        self._step_green_val = int(np.count_nonzero(green_mask)) >= 120
        self.calls["green"] += 1
        self.vision_ms += (time.perf_counter() - t0) * 1000.0
        return self._step_green_val

    def query_cube_in_box(self, eef_pos: np.ndarray, is_grasped: bool) -> bool:
        """Checks wrist + overhead box verification lazily (cached within step)."""
        if is_grasped:
            return False
        if self._step_in_box_val is not None:
            return self._step_in_box_val

        t0 = time.perf_counter()
        if not self.box_locked:
            self._run_overhead_blue(eef_pos)
        red_blob = self._run_overhead_red()
        overhead_in_box = False
        if red_blob is not None and self.box_bbox_px is not None:
            bx, by, bw, bh = self.box_bbox_px
            mx, my = max(4.0, bw * 0.14), max(4.0, bh * 0.14)
            overhead_in_box = bool(
                (bx + mx) <= red_blob["u"] <= (bx + bw - mx)
                and (by + my) <= red_blob["v"] <= (by + bh - my)
            )
        # Short-circuit: if overhead already proves it's in the box, skip wrist; else verify via wrist
        wrist_in_box = False if overhead_in_box else self._run_wrist_verify(is_grasped)
        self._step_in_box_val = bool(overhead_in_box or wrist_in_box)
        self.vision_ms += (time.perf_counter() - t0) * 1000.0
        return self._step_in_box_val
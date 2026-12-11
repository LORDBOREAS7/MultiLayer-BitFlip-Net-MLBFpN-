import cv2
import numpy as np
import robosuite.macros as macros
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix,
    get_camera_intrinsic_matrix,
)


class OverheadColorTracker:
    """
    Zero-weight, zero-dataset dual-camera HSV color-blob tracker.
    - Overhead RGB: global cube/box localization (with max-area static box lock) + barrier check.
    - Wrist RGB (robot0_eye_in_hand): zero-occlusion post-drop cube-in-box verification.
    """

    def __init__(
        self,
        sim,
        table_z: float,
        camera_name: str = "overhead_rgb",
        width: int = 256,
        height: int = 256,
        brightness_noise: float = 0.0,
    ):
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.table_z = float(table_z)
        self.brightness_noise = float(brightness_noise)
        self.rng = np.random.default_rng()
        self._morph_kernel = np.ones((3, 3), dtype=np.uint8)

        # Pinhole intrinsics & world<-camera extrinsics for overhead ray-plane projection
        self.K = get_camera_intrinsic_matrix(sim, camera_name, height, width)
        self.T_world_cam = get_camera_extrinsic_matrix(sim, camera_name)
        self.fx, self.fy = self.K[0, 0], self.K[1, 1]
        self.cx, self.cy = self.K[0, 2], self.K[1, 2]
        self.cam_origin = self.T_world_cam[:3, 3]
        self.cam_rot = self.T_world_cam[:3, :3]

        self.reset()

    def reset(self) -> None:
        self.est_cube_xy: np.ndarray | None = None
        self.est_box_xy: np.ndarray | None = None
        self.box_bbox_px: tuple[int, int, int, int] | None = None
        self.max_blue_area: float = 0.0

    def _to_opencv_rgb(self, raw_rgb: np.ndarray, brightness_scale: float | None = None) -> np.ndarray:
        img = raw_rgb[::-1].copy() if macros.IMAGE_CONVENTION == "opengl" else raw_rgb.copy()
        if self.brightness_noise > 0.0:
            scale = (
                brightness_scale
                if brightness_scale is not None
                else float(self.rng.uniform(1.0 - self.brightness_noise, 1.0 + self.brightness_noise))
            )
            noisy = img.astype(np.float32) * scale + self.rng.normal(
                0.0, 6.0 * self.brightness_noise, img.shape
            )
            img = np.clip(noisy, 0, 255).astype(np.uint8)
        return img

    def _pixel_to_world_xy(self, u: float, v: float, z_plane: float) -> np.ndarray:
        d_cam = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        d_world = self.cam_rot @ d_cam
        t = (z_plane - self.cam_origin[2]) / d_world[2]
        return (self.cam_origin + t * d_world)[:2]

    @staticmethod
    def _red_mask(hsv: np.ndarray) -> np.ndarray:
        # Tight red bounds [0..7] and [170..179] avoid IIWA's orange arm links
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

    def _check_wrist_in_box(
        self, wrist_rgb: np.ndarray, is_grasped: bool
    ) -> tuple[bool, dict | None, tuple[int, int, int, int] | None]:
        """Look straight down from the gripper to verify red cube inside blue box walls."""
        hsv = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2HSV)
        red_mask = self._red_mask(hsv)
        blue_mask = cv2.morphologyEx(self._blue_mask(hsv), cv2.MORPH_OPEN, self._morph_kernel)

        red_blob = self._largest_blob(red_mask, min_area=35.0)
        blue_ys, blue_xs = np.nonzero(blue_mask)
        wrist_box_bbox = None
        if len(blue_xs) >= 400:
            bx, by = int(blue_xs.min()), int(blue_ys.min())
            bw = int(blue_xs.max() - bx + 1)
            bh = int(blue_ys.max() - by + 1)
            if bw >= 30 and bh >= 30:
                wrist_box_bbox = (bx, by, bw, bh)

        in_box = False
        if not is_grasped and red_blob is not None and wrist_box_bbox is not None:
            bx, by, bw, bh = wrist_box_bbox
            cu, cv = red_blob["u"], red_blob["v"]
            mx = max(5.0, bw * 0.10)
            my = max(5.0, bh * 0.10)
            in_box = bool((bx + mx) <= cu <= (bx + bw - mx) and (by + my) <= cv <= (by + bh - my))

        return in_box, red_blob, wrist_box_bbox

    def update(
        self,
        raw_overhead_rgb: np.ndarray,
        eef_pos: np.ndarray,
        is_grasped: bool,
        raw_wrist_rgb: np.ndarray | None = None,
    ) -> dict:
        # Shared room-light scale so both cameras experience the exact same flicker per step
        room_scale = (
            float(self.rng.uniform(1.0 - self.brightness_noise, 1.0 + self.brightness_noise))
            if self.brightness_noise > 0.0
            else 1.0
        )

        rgb = self._to_opencv_rgb(raw_overhead_rgb, brightness_scale=room_scale)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        red_mask = self._red_mask(hsv)
        blue_mask = self._blue_mask(hsv)
        green_mask = cv2.inRange(hsv, np.array([40, 90, 45]), np.array([85, 255, 255]))

        red_blob = self._largest_blob(red_mask, min_area=20.0)
        blue_blob = self._largest_blob(blue_mask, min_area=250.0)
        green_pixels = int(np.count_nonzero(green_mask))

        # --- FIX 1: Max-Area Static Box Lock (immune to forearm/gripper occlusion) ---
        if blue_blob is not None:
            area = float(blue_blob["area"])
            bx, by, bw, bh = blue_blob["bbox"]
            box_center_xy = self._pixel_to_world_xy(bx + bw / 2.0, by + bh / 2.0, self.table_z + 0.030)
            eef_clear_of_box = self.est_box_xy is None or np.linalg.norm(eef_pos[:2] - box_center_xy) > 0.08
            if eef_clear_of_box and area >= self.max_blue_area * 0.96:
                self.max_blue_area = max(self.max_blue_area, area)
                self.est_box_xy = box_center_xy
                self.box_bbox_px = (bx, by, bw, bh)

        # Overhead visual cube-in-box check against the locked unoccluded box rectangle
        cube_visible = red_blob is not None
        cube_px = (red_blob["u"], red_blob["v"]) if cube_visible else None
        overhead_in_box = False
        if not is_grasped and cube_visible and self.box_bbox_px is not None:
            bx, by, bw, bh = self.box_bbox_px
            cu, cv = cube_px
            mx = max(4.0, bw * 0.14)
            my = max(4.0, bh * 0.14)
            overhead_in_box = bool(
                (bx + mx) <= cu <= (bx + bw - mx) and (by + my) <= cv <= (by + bh - my)
            )

        # --- FIX 2: Wrist Camera (eye-in-hand) Zero-Occlusion Verification ---
        wrist_rgb = None
        wrist_in_box = False
        wrist_red_blob = None
        wrist_box_bbox = None
        if raw_wrist_rgb is not None:
            wrist_rgb = self._to_opencv_rgb(raw_wrist_rgb, brightness_scale=room_scale)
            wrist_in_box, wrist_red_blob, wrist_box_bbox = self._check_wrist_in_box(wrist_rgb, is_grasped)

        cube_in_box_visual = bool(overhead_in_box or wrist_in_box)

        # Update red cube world target only when unoccluded and NOT already inside the box
        if cube_visible and not is_grasped and not cube_in_box_visual:
            cand_xy = self._pixel_to_world_xy(red_blob["u"], red_blob["v"], self.table_z + 0.036)
            eef_clear = np.linalg.norm(eef_pos[:2] - cand_xy) > 0.055
            if self.est_cube_xy is None or eef_clear:
                self.est_cube_xy = (
                    cand_xy if self.est_cube_xy is None else 0.7 * cand_xy + 0.3 * self.est_cube_xy
                )

        if overhead_in_box and wrist_in_box:
            verify_src = "BOTH"
        elif wrist_in_box:
            verify_src = "WRIST"
        elif overhead_in_box:
            verify_src = "OVER"
        else:
            verify_src = "NONE"

        return {
            "rgb": rgb,
            "wrist_rgb": wrist_rgb,
            "est_cube_xy": self.est_cube_xy,
            "est_box_xy": self.est_box_xy,
            "cube_visible": cube_visible,
            "cube_px": cube_px,
            "box_bbox_px": self.box_bbox_px,
            "barrier_active": green_pixels >= 120,
            "green_pixels": green_pixels,
            "overhead_in_box": overhead_in_box,
            "wrist_in_box": wrist_in_box,
            "cube_in_box_visual": cube_in_box_visual,
            "verify_src": verify_src,
            "red_blob": red_blob,
            "wrist_red_blob": wrist_red_blob,
            "wrist_box_bbox": wrist_box_bbox,
            "room_scale": room_scale,
        }

    def render_debug_frame(self, vis: dict, q_name: str, ans: int) -> np.ndarray:
        """Render side-by-side Overhead + Wrist camera HUD."""
        over_bgr = cv2.cvtColor(vis["rgb"], cv2.COLOR_RGB2BGR)
        if vis["box_bbox_px"] is not None:
            bx, by, bw, bh = vis["box_bbox_px"]
            cv2.rectangle(over_bgr, (bx, by), (bx + bw, by + bh), (255, 160, 40), 2)
        if vis["red_blob"] is not None:
            cu, cv = int(vis["cube_px"][0]), int(vis["cube_px"][1])
            cv2.drawMarker(over_bgr, (cu, cv), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)

        hud1 = f"OVERHEAD | Bar:{'ON' if vis['barrier_active'] else 'OFF'} | Lgt:{vis['room_scale']:.2f}"
        hud2 = f"Q:{q_name[:17]} -> {'YES' if ans else 'NO'}"
        cv2.putText(over_bgr, hud1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 20, 20), 2)
        cv2.putText(over_bgr, hud1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)
        cv2.putText(over_bgr, hud2, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (20, 20, 20), 2)
        cv2.putText(over_bgr, hud2, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 255, 255), 1)

        if vis["wrist_rgb"] is not None:
            wrist_bgr = cv2.cvtColor(vis["wrist_rgb"], cv2.COLOR_RGB2BGR)
            if vis["wrist_box_bbox"] is not None:
                bx, by, bw, bh = vis["wrist_box_bbox"]
                cv2.rectangle(wrist_bgr, (bx, by), (bx + bw, by + bh), (255, 160, 40), 2)
            if vis["wrist_red_blob"] is not None:
                cu, cv = int(vis["wrist_red_blob"]["u"]), int(vis["wrist_red_blob"]["v"])
                cv2.drawMarker(wrist_bgr, (cu, cv), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
            w_hud = f"WRIST | InBox:{vis['verify_src']}"
            cv2.putText(wrist_bgr, w_hud, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 2)
            cv2.putText(wrist_bgr, w_hud, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 120), 1)
            combined = np.hstack([over_bgr, wrist_bgr])
            return cv2.resize(combined, (768, 384), interpolation=cv2.INTER_NEAREST)

        return cv2.resize(over_bgr, (512, 512), interpolation=cv2.INTER_NEAREST)
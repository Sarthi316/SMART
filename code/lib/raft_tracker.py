"""
Camera tracker used by SMART: the FIFA starter kit's CameraTracker with the optical-flow step
replaced by RAFT-small dense flow.

Per frame:
  1. RAFT flow from the previous to the current frame.
  2. Sample the flow at every 4th pixel inside the convex hull of the projected pitch landmarks.
  3. Drop flow vectors more than 3 × MAD from the median (removes moving players).
  4. SVD cross-covariance on normalised bearings → relative rotation.
Fallbacks: sparse RAFT flow at the projected landmarks, then Lucas-Kanade (as in the kit).
Frame 0 additionally gets the kit's line-mask refinement, which the kit itself skips on frame 0.
"""

import numpy as np
import cv2
import torch
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

from lib.camera_tracker import CameraTracker, CameraState, optical_flow_pyrlk, extract_lane_lines_mask


class RaftCameraTracker(CameraTracker):

    def __init__(self, *args, raft_weights: str, flow_filter_k: float = 3.0, dense_stride: int = 4,
                 device: str = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.flow_filter_k = float(flow_filter_k)
        self.dense_stride = int(dense_stride)
        model = raft_small(weights=None, progress=False)
        model.load_state_dict(torch.load(raft_weights, map_location="cpu"))
        self._raft = model.to(self.device).eval()
        self._raft_transforms = Raft_Small_Weights.DEFAULT.transforms()

    def track(self, frame_idx: int, frame: np.ndarray, K: np.ndarray, dist_coeffs: np.ndarray):
        result = super().track(frame_idx, frame, K, dist_coeffs)
        if frame_idx == 0:
            mask = cv2.bitwise_and(extract_lane_lines_mask(frame), self._create_field_mask(frame))
            dist_map, _, _ = self._make_dist_map(mask)
            self._update_mask_refine(dist_map=dist_map, state_curr=self.state)
            self.camera_states[-1] = self.state.copy()
        return result

    # ── flow ──────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _raft_flow(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> np.ndarray:
        """Dense flow prev → curr, (H, W, 2) in pixels."""
        def to_tensor(bgr):
            return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0)
        t1, t2 = self._raft_transforms(to_tensor(prev_frame), to_tensor(curr_frame))
        flow_list = self._raft(t1.to(self.device), t2.to(self.device))
        return flow_list[-1][0].cpu().numpy().transpose(1, 2, 0)

    def _sample_flow(self, flow: np.ndarray, pts: np.ndarray):
        """Bilinear flow lookup at sub-pixel points → (next points, in-bounds mask)."""
        H, W = flow.shape[:2]
        x = pts[:, 0].astype(np.float64)
        y = pts[:, 1].astype(np.float64)
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x0c, x1c = np.clip(x0, 0, W - 1), np.clip(x0 + 1, 0, W - 1)
        y0c, y1c = np.clip(y0, 0, H - 1), np.clip(y0 + 1, 0, H - 1)
        wx = (x - x0)[:, None]
        wy = (y - y0)[:, None]
        flow_at = (1 - wy) * ((1 - wx) * flow[y0c, x0c] + wx * flow[y0c, x1c]) + \
                  wy       * ((1 - wx) * flow[y1c, x0c] + wx * flow[y1c, x1c])
        pts_next = (pts + flow_at).astype(np.float32)
        in_src = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        in_dst = ((pts_next[:, 0] >= 0) & (pts_next[:, 0] < W) &
                  (pts_next[:, 1] >= 0) & (pts_next[:, 1] < H))
        return pts_next, in_src & in_dst

    def _flow_consistency_filter(self, pts_prev: np.ndarray, pts_next: np.ndarray) -> np.ndarray:
        """Keep flow vectors within flow_filter_k × MAD of the median on both axes."""
        if self.flow_filter_k <= 0 or len(pts_prev) < 4:
            return np.ones(len(pts_prev), dtype=bool)
        flow = pts_next.astype(np.float64) - pts_prev.astype(np.float64)
        med = np.median(flow, axis=0)
        mad = np.maximum(np.median(np.abs(flow - med), axis=0), 1e-3)
        keep = np.all(np.abs(flow - med) <= self.flow_filter_k * mad, axis=1)
        if keep.sum() < 6:
            keep = np.ones(len(pts_prev), dtype=bool)
        return keep

    def _rotate_from_correspondences(self, pts_prev, pts_next, state_prev, state_curr):
        pts_prev_norm = self._prep_points(pts_prev, state_prev.K, state_prev.k)
        pts_next_norm = self._prep_points(pts_next, state_curr.K, state_curr.k)
        M = pts_next_norm.T @ pts_prev_norm
        U, S, Vt = np.linalg.svd(M)
        R_rel = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        self.state.R = R_rel @ state_prev.R

    def _update_flow(self, frame, prev_frame, state_prev: CameraState, state_curr: CameraState,
                     dist_map=None, dist_labels=None, label2yx=None) -> None:
        pts_2d_prev_all, vis = self._project_pitch_points(
            state_prev.K, state_prev.k, state_prev.R, state_prev.t, frame.shape[:2])
        pts_2d_prev = pts_2d_prev_all[vis].astype(np.float32)

        if len(pts_2d_prev) < 6:
            return self._update_flow_lk(frame, prev_frame, state_prev, state_curr, dist_map, dist_labels, label2yx)
        try:
            flow = self._raft_flow(prev_frame, frame)
        except Exception:
            return self._update_flow_lk(frame, prev_frame, state_prev, state_curr, dist_map, dist_labels, label2yx)

        if self._update_flow_dense(flow, frame, state_prev, state_curr):
            return

        # sparse fallback: RAFT flow at the projected landmarks
        pts_2d_next, status = self._sample_flow(flow, pts_2d_prev)
        self.debug_vis.draw_optical_flow(pts_2d_prev, pts_2d_next, status)
        pts_prev_ok, pts_next_ok = pts_2d_prev[status], pts_2d_next[status]
        keep = self._flow_consistency_filter(pts_prev_ok, pts_next_ok)
        pts_prev_ok, pts_next_ok = pts_prev_ok[keep], pts_next_ok[keep]
        if len(pts_prev_ok) < 3:
            return self._update_flow_lk(frame, prev_frame, state_prev, state_curr, dist_map, dist_labels, label2yx)
        self._rotate_from_correspondences(pts_prev_ok, pts_next_ok, state_prev, state_curr)

    def _update_flow_dense(self, flow, frame, state_prev, state_curr) -> bool:
        pts_2d_all, vis = self._project_pitch_points(
            state_prev.K, state_prev.k, state_prev.R, state_prev.t, frame.shape[:2])
        pts_2d_vis = pts_2d_all[vis].astype(np.float32)
        if len(pts_2d_vis) < 6:
            return False

        H_img, W_img = frame.shape[:2]
        mask = np.zeros((H_img, W_img), dtype=np.uint8)
        hull = cv2.convexHull(pts_2d_vis.reshape(-1, 1, 2).astype(np.int32))
        cv2.fillConvexPoly(mask, hull.reshape(-1, 2), 255)

        s = self.dense_stride
        ys_all, xs_all = np.where(mask > 0)
        on_grid = (ys_all % s == 0) & (xs_all % s == 0)
        ys, xs = ys_all[on_grid], xs_all[on_grid]
        if len(ys) < 6:
            return False

        pts_prev = np.stack([xs, ys], axis=1).astype(np.float32)
        pts_next = pts_prev + flow[ys, xs]
        in_bounds = ((pts_next[:, 0] >= 0) & (pts_next[:, 0] < W_img) &
                     (pts_next[:, 1] >= 0) & (pts_next[:, 1] < H_img))
        pts_prev, pts_next = pts_prev[in_bounds], pts_next[in_bounds]
        if len(pts_prev) < 6:
            return False

        keep = self._flow_consistency_filter(pts_prev, pts_next)
        pts_prev, pts_next = pts_prev[keep], pts_next[keep]
        if len(pts_prev) < 6:
            return False
        self._rotate_from_correspondences(pts_prev, pts_next, state_prev, state_curr)
        return True

    def _update_flow_lk(self, frame, prev_frame, state_prev, state_curr,
                        dist_map=None, dist_labels=None, label2yx=None) -> None:
        """Last-resort fallback: Lucas-Kanade on the projected pitch landmarks."""
        pts_2d_prev_all, valid = self._project_pitch_points(
            state_prev.K, state_prev.k, state_prev.R, state_prev.t, frame.shape[:2])
        pts_2d_prev = pts_2d_prev_all[valid]
        if dist_labels is not None and label2yx is not None and dist_map is not None:
            pts_int = pts_2d_prev.astype(np.int32)
            labels = dist_labels[pts_int[:, 1], pts_int[:, 0]]
            dist = dist_map[pts_int[:, 1], pts_int[:, 0]]
            pts_2d_prev = label2yx[labels[dist < 20]]
        pts_2d_prev = pts_2d_prev.astype(np.float32)
        pts_2d_next, status = optical_flow_pyrlk(prev_frame, frame, pts_2d_prev)
        self.debug_vis.draw_optical_flow(pts_2d_prev, pts_2d_next, status)
        self._rotate_from_correspondences(pts_2d_prev[status], pts_2d_next[status], state_prev, state_curr)

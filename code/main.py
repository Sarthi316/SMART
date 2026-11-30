"""
Stage 2 — world-space FIFA-15 skeletons for every player.

Per sequence:
  1. Temporal refiner on the fine-tuned SMPLest-X 3D pose (camera space, pelvis-relative).
  2. RAFT camera tracking from the given first-frame camera (R_0, t_0).
  3. Placement: rotate the pose to world space, then anchor its lowest 2D joint
     (in the lower 60% of the box) to the plane z = FOOT_HEIGHT by ray casting.
  4. L-BFGS translation fit of the projected joint centroid to the 2D centroid,
     trajectory smoothing (MAD outlier removal + interpolation + Gaussian), second L-BFGS fit.

Output: npz {seq: (N_players, T, 15, 3) float32}, NaN where a player is absent.

intersection_over_plane, ray_from_xy, project_points_th, minimize_reprojection_error and
fine_tune_translation are adapted from the FIFA Skeletal Tracking Starter Kit 2026
(MIT License, Copyright (c) 2025 G3P-Workshop).

Usage (from the SMART folder):
    python code/main.py -s ../FIFA-Skeletal-Tracking-Starter-Kit-2026/data/sequences_val.txt -o outputs/submission_val.npz
"""

import sys
import argparse
from pathlib import Path

_CODE = Path(__file__).resolve().parent
_SMART = _CODE.parent
_DEFAULT_KIT = _SMART.parent / "FIFA-Skeletal-Tracking-Starter-Kit-2026"

ap = argparse.ArgumentParser()
ap.add_argument("--sequences", "-s", required=True, type=Path)
ap.add_argument("--output", "-o", required=True, type=Path)
ap.add_argument("--kit", type=Path, default=_DEFAULT_KIT,
                help="FIFA starter kit folder: its lib/ is imported and its data/ is read")
ap.add_argument("--weights", type=Path, default=_SMART / "weights")
ap.add_argument("--skel_dir", type=Path, default=_SMART / "outputs",
                help="folder holding skel_2d_pretrained/ and skel_3d_finetuned/ from preprocess.py")
args = ap.parse_args()

for _p in [str(_CODE), str(args.kit.resolve())]:   # our lib/ and the kit's lib/ share the `lib` namespace
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import cv2
import torch
import torch.optim as optim
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

from lib.postprocess import interpolate_with_gap
from lib.camera_tracker import CameraTrackerOptions
from lib.raft_tracker import RaftCameraTracker
from lib.temporal_refiner import load_temporal_refiner, apply_temporal_refiner

FOOT_HEIGHT = 0.05   # metres: height of the anchored foot joint above the pitch plane


# ── geometry ──────────────────────────────────────────────────────────────────

def intersection_over_plane(o, d, z_plane=0.0):
    t = (z_plane - o[2]) / d[2]
    return o + t * d


def ray_from_xy(xy, K, R, t, k1=0.0, k2=0.0):
    p_norm = np.linalg.inv(K) @ np.array([xy[0], xy[1], 1.0])
    x_d, y_d = p_norm[0], p_norm[1]
    r2 = x_d**2 + y_d**2
    factor = 1 + k1 * r2 + k2 * (r2**2)
    d_cam = np.array([x_d / factor, y_d / factor, 1.0])
    direction = R.T @ d_cam
    direction = direction / np.linalg.norm(direction)
    origin = -R.T @ t
    return origin, direction


def project_points_th(obj_pts, R, C, K, k):
    pts_c = (R @ ((obj_pts - C).unsqueeze(-1))).squeeze(-1)
    img_pts = pts_c[:, :2] / pts_c[:, 2:]
    r2 = (img_pts**2).sum(dim=-1, keepdim=True)
    r2 = torch.clamp(r2, 0, 0.5 / min(max(torch.abs(k).max().item(), 1.0), 1.0))
    p = torch.arange(1, k.shape[-1] + 1, device=k.device)
    img_pts = img_pts * (torch.ones_like(r2) + (k * r2.pow(p)).sum(-1, keepdim=True))
    img_pts_h = torch.cat([img_pts, torch.ones_like(img_pts[:, :1])], dim=-1)
    return (K @ img_pts_h.unsqueeze(-1)).squeeze(-1)[:, :2]


# ── placement refinement ──────────────────────────────────────────────────────

def minimize_reprojection_error(pts_3d, pts_2d, R, C, K, k, iterations=10):
    """L-BFGS on a per-sample 3D translation (bounded ±3 m in x/y, ±0.2 m in z)."""
    t = torch.nn.Parameter(torch.zeros_like(pts_3d).clone().detach().requires_grad_(True))
    offset = torch.tensor([3, 3, 0.2], dtype=pts_3d.dtype, device=pts_3d.device)
    lower_bounds = t - offset
    upper_bounds = t + offset

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(project_points_th(pts_3d + t, R, C, K, k), pts_2d)
        loss.backward()
        return loss

    optimizer = optim.LBFGS([t], line_search_fn="strong_wolfe")
    for _ in range(iterations):
        optimizer.step(closure)
        with torch.no_grad():
            t.copy_(torch.clamp(t, lower_bounds, upper_bounds))
    return t.detach()


def fine_tune_translation(predictions, skels_2d, cameras, Rt, boxes):
    """Per-(player, frame) translation aligning the projected 3D joint centroid with the 2D centroid."""
    P = predictions.shape[0]
    skel2d_pt = skels_2d.transpose(1, 0, 2, 3)                       # (P, T, 15, 2)

    joint_mask = ~np.isnan(predictions).any(axis=-1) & ~np.isnan(skel2d_pt).any(axis=-1)
    n_valid = joint_mask.sum(axis=-1)                                 # (P, T)
    denom = np.where(n_valid[..., None] > 0, n_valid[..., None], 1.0)
    centroid_3d = np.where(joint_mask[..., None], predictions, 0.0).sum(axis=2) / denom
    centroid_2d = np.where(joint_mask[..., None], skel2d_pt, 0.0).sum(axis=2) / denom

    R_arr = np.array([k[0] for k in Rt])
    t_arr = np.array([k[1] for k in Rt])
    C_arr = (-t_arr[:, None] @ R_arr).squeeze(1)
    cam = {
        "K": cameras["K"][None].repeat(P, axis=0),
        "R": R_arr[None].repeat(P, axis=0),
        "C": C_arr[None].repeat(P, axis=0),
        "k": cameras["k"][None, ..., :2].repeat(P, axis=0),
    }

    valid = (~np.isnan(boxes).any(axis=-1).transpose(1, 0)
             & (n_valid >= 3)
             & ~np.isnan(centroid_3d).any(axis=-1)
             & ~np.isnan(centroid_2d).any(axis=-1))

    traj_3d = minimize_reprojection_error(
        pts_3d=torch.tensor(centroid_3d[valid], dtype=torch.float32).to("cuda"),
        pts_2d=torch.tensor(centroid_2d[valid], dtype=torch.float32).to("cuda"),
        R=torch.tensor(cam["R"][valid], dtype=torch.float32).to("cuda"),
        C=torch.tensor(cam["C"][valid], dtype=torch.float32).to("cuda"),
        K=torch.tensor(cam["K"][valid], dtype=torch.float32).to("cuda"),
        k=torch.tensor(cam["k"][valid], dtype=torch.float32).to("cuda"),
    )
    return traj_3d, valid


def smooth_trajectory(skels_3d, sigma=3.0, outlier_k=5.0):
    """
    One player's (T, 15, 3) world trajectory: drop frames whose torso-centroid jump exceeds
    median + outlier_k × MAD, interpolate gaps ≤ 3 frames, Gaussian-smooth (sigma frames),
    and translate the whole skeleton by the smoothed torso delta (pose shape unchanged).
    """
    mid_hip = skels_3d[..., [7, 8], :].mean(axis=-2)
    torso = skels_3d[..., [1, 2, 7, 8], :].mean(axis=-2)

    disp = np.linalg.norm(np.diff(torso, axis=0), axis=-1)
    valid_disp = disp[~np.isnan(disp)]
    torso_clean = torso.copy().astype(float)
    if len(valid_disp) > 4:
        med = np.median(valid_disp)
        mad = np.median(np.abs(valid_disp - med)) + 1e-6
        torso_clean[np.where(disp > med + outlier_k * mad)[0] + 1] = np.nan

    torso_interp = interpolate_with_gap(torso_clean, max_gap=3)

    torso_filtered = np.full_like(torso_interp, np.nan, dtype=float)
    for dim in range(3):
        col = torso_interp[:, dim].astype(float)
        nan_mask = np.isnan(col)
        if nan_mask.all():
            continue
        if nan_mask.any():
            idx_valid = np.where(~nan_mask)[0]
            col = np.interp(np.arange(len(col)), idx_valid, col[idx_valid])
        torso_filtered[:, dim] = gaussian_filter1d(col, sigma=sigma, mode='reflect')
        torso_filtered[nan_mask & np.isnan(torso_interp[:, dim]), dim] = np.nan

    mid_hip_filtered = mid_hip + (torso_filtered - torso)
    was_valid = ~np.isnan(mid_hip).any(axis=-1)
    is_now_nan = np.isnan(mid_hip_filtered).any(axis=-1)
    mid_hip_filtered[was_valid & is_now_nan] = mid_hip[was_valid & is_now_nan]

    return skels_3d - mid_hip[..., None, :] + mid_hip_filtered[..., None, :]


# ── per-sequence pipeline ─────────────────────────────────────────────────────

def process_sequence(boxes, cameras, skels_3d, skels_2d, video_path, pitch_points, raft_weights):
    NUM_FRAMES, NUM_PERSONS, _ = boxes.shape
    predictions = np.full((NUM_PERSONS, NUM_FRAMES, 15, 3), np.nan)

    # camera tracking
    tracker = RaftCameraTracker(
        pitch_points=pitch_points,
        fps=50.0,
        options=CameraTrackerOptions(
            refine_interval=np.clip(NUM_FRAMES // 500, a_min=1, a_max=1),
            debug_stages=(),
        ),
        raft_weights=raft_weights,
        flow_filter_k=3.0,
        dense_stride=4,
    )
    tracker.initialize(frame_idx=0, K=cameras["K"][0], k=cameras["k"][0],
                       R=cameras["R"][0], t=cameras["t"][0])
    Rt = []
    video = cv2.VideoCapture(str(video_path))
    for frame_idx in (pbar := tqdm(range(NUM_FRAMES), desc=f"{video_path.stem}")):
        success, img = video.read()
        if not success:
            print(f"Failed to read frame {frame_idx} from {video_path}")
            break
        state = tracker.track(frame_idx=frame_idx, frame=img,
                              K=cameras["K"][frame_idx], dist_coeffs=cameras["k"][frame_idx])
        yaw, pitch, roll = state.get_ypr()
        pbar.set_postfix_str(f"yaw={yaw:.1f}, pitch={pitch:.1f}, roll={roll:.1f}")
        Rt.append((state.R.copy(), state.t.copy()))
    video.release()

    # placement: world rotation + foot-ray anchoring
    for frame_idx in range(len(Rt)):
        for person in range(NUM_PERSONS):
            box = boxes[frame_idx, person]
            if np.isnan(box).any():
                continue
            skel_2d = skels_2d[frame_idx, person]
            K = cameras["K"][frame_idx]
            k = cameras["k"][frame_idx]
            R, t = Rt[frame_idx]

            skel_3d = skels_3d[frame_idx, person].copy() @ R      # camera → world orientation

            threshold = box[1] + 0.4 * (box[3] - box[1])          # lower 60% of the box
            valid_kpts = np.where(~np.isnan(skel_2d[:, 1]) & (skel_2d[:, 1] >= threshold))[0]
            IDX = int(valid_kpts[np.argmax(skel_2d[valid_kpts, 1])]) if len(valid_kpts) > 0 \
                else int(np.argmax(skel_2d[:, 1]))
            x, y = skel_2d[IDX]
            o, d = ray_from_xy((x, y), K, R, t, k[0], k[1])
            skel_3d = skel_3d - skel_3d[IDX] + intersection_over_plane(o, d, z_plane=FOOT_HEIGHT)
            predictions[person, frame_idx] = skel_3d

    # reprojection fit → smoothing → reprojection fit
    traj_3d, valid = fine_tune_translation(predictions, skels_2d, cameras, Rt, boxes)
    predictions[valid] = predictions[valid] + traj_3d.cpu().numpy()[:, None, :]
    for person in range(NUM_PERSONS):
        predictions[person] = smooth_trajectory(predictions[person])
    traj_3d, valid = fine_tune_translation(predictions, skels_2d, cameras, Rt, boxes)
    predictions[valid] = predictions[valid] + traj_3d.cpu().numpy()[:, None, :]

    return predictions.astype(np.float32)


def main():
    data = args.kit.resolve() / "data"
    weights = args.weights.resolve()
    skel_dir = args.skel_dir.resolve()
    sequences = [l.strip() for l in args.sequences.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    pitch_points = np.loadtxt(data / "pitch_points.txt")
    refiner = load_temporal_refiner(str(weights / "temporal_refiner.pth"),
                                    device="cuda" if torch.cuda.is_available() else "cpu")

    solutions = {}
    for seq in sequences:
        cameras = dict(np.load(data / "cameras" / f"{seq}.npz"))
        boxes = np.load(data / "boxes" / f"{seq}.npy")
        skel2d = np.load(skel_dir / "skel_2d_pretrained" / f"{seq}.npy")
        skel3d = apply_temporal_refiner(refiner, np.load(skel_dir / "skel_3d_finetuned" / f"{seq}.npy"))
        solutions[seq] = process_sequence(boxes, cameras, skel3d, skel2d, data / "videos" / f"{seq}.mp4",
                                          pitch_points, str(weights / "raft_small.pth"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **solutions)
    print(f"\nSaved predictions to {args.output}")


if __name__ == "__main__":
    main()

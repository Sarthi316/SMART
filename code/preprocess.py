"""
Stage 1 — run SMPLest-X on every ground-truth player box.

    --model pretrained  → <out>/skel_2d_pretrained/{seq}.npy  (T, N, 15, 2)  2D joints used by main.py
    --model finetuned   → <out>/skel_3d_finetuned/{seq}.npy   (T, N, 15, 3)  3D pose used by main.py

Usage (from the SMART folder):
    python code/preprocess.py -s ../FIFA-Skeletal-Tracking-Starter-Kit-2026/data/sequences_val.txt --model pretrained
    python code/preprocess.py -s ../FIFA-Skeletal-Tracking-Starter-Kit-2026/data/sequences_val.txt --model finetuned
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import cv2
from tqdm import trange

_CODE = Path(__file__).resolve().parent
_SMART = _CODE.parent
sys.path.insert(0, str(_CODE))


def load_sequences(path: Path) -> list:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]


def read_frames(video_path: Path, num_frames: int) -> list:
    frames = []
    cap = cv2.VideoCapture(str(video_path))
    for _ in trange(num_frames, desc=f"Reading {video_path.stem}", leave=False):
        ret, frame = cap.read()
        frames.append(frame if ret else None)
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", "-s", required=True, type=Path)
    ap.add_argument("--model", required=True, choices=["pretrained", "finetuned"])
    ap.add_argument("--kit", type=Path, default=_SMART.parent / "FIFA-Skeletal-Tracking-Starter-Kit-2026",
                    help="FIFA starter kit folder; videos and boxes are read from <kit>/data/")
    ap.add_argument("--weights", type=Path, default=_SMART / "weights")
    ap.add_argument("--out", type=Path, default=_SMART / "outputs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    data = args.kit.resolve() / "data"
    out_dir = args.out.resolve() / ("skel_2d_pretrained" if args.model == "pretrained" else "skel_3d_finetuned")
    out_dir.mkdir(parents=True, exist_ok=True)

    from lib.smplestx_lifter import SMPLestXLifter
    lifter = SMPLestXLifter(args.weights, finetuned=(args.model == "finetuned"), device=args.device)

    for seq in load_sequences(args.sequences):
        out_path = out_dir / f"{seq}.npy"
        if out_path.exists() and not args.overwrite:
            print(f"[SKIP] {seq} — {out_path} exists")
            continue
        print(f"\n=== {seq} ===")
        boxes = np.load(data / "boxes" / f"{seq}.npy")                       # (T, N, 4) xyxy
        frames = read_frames(data / "videos" / f"{seq}.mp4", boxes.shape[0])
        skel_3d, skel_2d = lifter.lift(frames, boxes)
        np.save(out_path, skel_2d if args.model == "pretrained" else skel_3d)
        print(f"  saved {out_path}")

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()

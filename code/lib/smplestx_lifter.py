"""
SMPLest-X (ViT-H) per-frame body recovery on ground-truth player boxes.

Output per sequence (FIFA-15 joint order):
    skel_3d : (T, N, 15, 3) camera-space joints, pelvis-relative
    skel_2d : (T, N, 15, 2) the model's own 2D joint projection, in image pixels

FIFA-15: 0 Nose, 1 RShoulder, 2 LShoulder, 3 RElbow, 4 LElbow, 5 RWrist, 6 LWrist,
         7 RHip, 8 LHip, 9 RKnee, 10 LKnee, 11 RAnkle, 12 LAnkle, 13 RBigToe, 14 LBigToe
"""

import os
import sys
import datetime
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import trange

_SMPLESTX_ROOT = Path(__file__).resolve().parent / "SMPLest-X"   # upstream repo clone

NUM_JOINTS_FIFA = 15
SMPLX_TO_FIFA15 = [24, 9, 8, 11, 10, 13, 12, 2, 1, 4, 3, 6, 5, 17, 14]


def _patch_syspath():
    """Put SMPLest-X first on sys.path and hide other `main` modules (SMPLest-X has a `main/` package)."""
    root = str(_SMPLESTX_ROOT)
    sys.path[:] = [p for p in sys.path if not (Path(p or ".") / "main.py").exists()]
    if root not in sys.path:
        sys.path.insert(0, root)
    for key in list(sys.modules):
        if key == "main" or key.startswith("main."):
            del sys.modules[key]
    os.chdir(root)   # SMPLest-X resolves its body-model paths relative to its root


class SMPLestXLifter:
    def __init__(self, weights_dir: str, finetuned: bool, device: str = "cuda"):
        """
        weights_dir: folder with config_base.py and smplest_x_h.pth.tar (public SMPLest-X ViT-H)
                     and smart_smplestx_finetuned.pth.tar
        finetuned:   False → public SMPLest-X ViT-H; True → SMART fine-tuned weights on top
        """
        self.device = torch.device(device)
        self.transform = transforms.ToTensor()

        weights_dir = Path(weights_dir).resolve()
        config_path = weights_dir / "config_base.py"
        pretrained_path = weights_dir / "smplest_x_h.pth.tar"
        finetuned_path = weights_dir / "smart_smplestx_finetuned.pth.tar"

        orig_cwd = os.getcwd()
        _patch_syspath()

        from main.config import Config
        from main.base import Tester
        from human_models.human_models import SMPLX
        from utils.data_utils import process_bbox, generate_patch_image

        sys.dont_write_bytecode = True               # keep weights/ free of __pycache__
        cfg = Config.load_config(str(config_path))
        sys.dont_write_bytecode = False
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cfg.update_config({
            "model": {"pretrained_model_path": str(pretrained_path)},
            "log": {"exp_name": f"lifter_{ts}", "log_dir": f"./outputs/lifter_{ts}/log"},
        })
        cfg.prepare_log()

        SMPLX(cfg.model.human_model_path)   # body-model singleton, needed before the decoder is built

        tester = Tester(cfg)
        tester._make_model()                # loads the pretrained ViT-H weights

        if finetuned:
            ft = torch.load(str(finetuned_path), map_location="cpu")
            ft_state = OrderedDict()
            for k, v in ft["network"].items():
                if "module" not in k:
                    k = "module." + k
                ft_state[k] = v
            tester.model.load_state_dict(ft_state, strict=False)
            print(f"[SMPLestXLifter] Loaded fine-tuned weights: {finetuned_path}")

        tester.model.eval()
        self.cfg = cfg
        self.tester = tester
        self.process_bbox = process_bbox
        self.generate_patch_image = generate_patch_image
        os.chdir(orig_cwd)

    @torch.no_grad()
    def lift(self, frames: list, bboxes: np.ndarray) -> tuple:
        """frames: T BGR uint8 images; bboxes: (T, N, 4) xyxy, NaN where a player is absent."""
        T = len(frames)
        N = bboxes.shape[1]
        skel_3d = np.full((T, N, NUM_JOINTS_FIFA, 3), np.nan, dtype=np.float32)
        skel_2d = np.full((T, N, NUM_JOINTS_FIFA, 2), np.nan, dtype=np.float32)

        input_img_shape = self.cfg.model.input_img_shape   # (512, 384) H x W
        output_hm_shape = self.cfg.model.output_hm_shape   # (16, 16, 12) D x H x W
        bbox_ratio = getattr(self.cfg.data, "bbox_ratio", 1.2)

        for t in trange(T, desc="SMPLest-X", leave=False):
            frame = frames[t]
            if frame is None:
                continue
            H, W = frame.shape[:2]

            patches, inv_transs, valid_n = [], [], []
            for n in range(N):
                box = bboxes[t, n]
                if np.isnan(box).any():
                    continue
                x1, y1, x2, y2 = box
                bbox_xywh = np.array([x1, y1, abs(x2 - x1), abs(y2 - y1)], dtype=np.float32)
                bbox = self.process_bbox(bbox=bbox_xywh, img_width=W, img_height=H,
                                         input_img_shape=input_img_shape, ratio=bbox_ratio)
                if bbox is None:
                    continue
                patch, _, inv_trans = self.generate_patch_image(
                    cvimg=frame[:, :, ::-1], bbox=bbox,            # model expects RGB
                    scale=1.0, rot=0.0, do_flip=False, out_shape=input_img_shape)
                patches.append(self.transform(patch.astype(np.float32) / 255.0))
                inv_transs.append(inv_trans)
                valid_n.append(n)

            if not patches:
                continue

            batch = torch.stack(patches).to(self.device)        # all players of this frame
            out = self.tester.model({"img": batch}, {}, {}, "test")
            joint_cams = out["smplx_joint_cam"].detach().cpu().numpy()    # (B, 137, 3)
            joint_projs = out["smplx_joint_proj"].detach().cpu().numpy()  # (B, 137, 2) heatmap space

            for i, n in enumerate(valid_n):
                jc = joint_cams[i]
                if np.isnan(jc).any():
                    continue
                skel_3d[t, n] = jc[SMPLX_TO_FIFA15]

                # heatmap space → crop pixels → original image pixels
                jp = joint_projs[i][SMPLX_TO_FIFA15]
                x_crop = jp[:, 0] / output_hm_shape[2] * input_img_shape[1]
                y_crop = jp[:, 1] / output_hm_shape[1] * input_img_shape[0]
                pts_h = np.concatenate([np.stack([x_crop, y_crop], axis=1),
                                        np.ones((15, 1), dtype=np.float32)], axis=1)
                skel_2d[t, n] = (inv_transs[i] @ pts_h.T).T.astype(np.float32)

        return skel_3d, skel_2d

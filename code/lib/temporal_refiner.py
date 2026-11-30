"""
temporal_refiner.py — Temporal transformer that refines SMPLest-X per-frame 3D predictions.

Architecture:
  Input:  (B, W, 15, 3) noisy per-frame camera-space root-relative joints
  Output: (B, W, 15, 3) residual-corrected joints (output = input + delta)

  1. Flatten joints: (B, W, 45)
  2. Linear embed → (B, W, d_model)
  3. Sinusoidal positional encoding
  4. Transformer encoder (temporal self-attention)
  5. Linear decode → (B, W, 45)
  6. Residual: output = input + delta

Usage in main.py:
    from lib.temporal_refiner import load_temporal_refiner, apply_temporal_refiner
    refiner = load_temporal_refiner("lib/temporal_refiner/refiner_best.pth")
    skel_3d = apply_temporal_refiner(refiner, skel_3d)   # (T, N, 15, 3) → refined
"""

import math
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

WINDOW  = 27
N_JOINT = 15
C_DIM   = 3
IN_DIM  = N_JOINT * C_DIM   # 45


class _SinPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TemporalRefiner(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 4, window: int = WINDOW, dropout: float = 0.1):
        super().__init__()
        self.window = window
        self.embed   = nn.Linear(IN_DIM, d_model)
        self.pos_enc = _SinPosEnc(d_model, max_len=window + 4)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.decode = nn.Linear(d_model, IN_DIM)
        # Zero-init decode so initial predictions = identity (no change)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, W, 15, 3)
        returns: (B, W, 15, 3)
        """
        B, W, J, C = x.shape
        h = x.reshape(B, W, IN_DIM)          # (B, W, 45)
        h = self.embed(h)                     # (B, W, d_model)
        h = self.pos_enc(h)
        h = self.transformer(h)               # (B, W, d_model)
        delta = self.decode(h).reshape(B, W, J, C)
        return x + delta                      # residual


# ── checkpoint I/O ────────────────────────────────────────────────────────────

def load_temporal_refiner(path: str, device: str = "cpu") -> TemporalRefiner:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TemporalRefiner(
        d_model  = ckpt.get("d_model",  128),
        n_heads  = ckpt.get("n_heads",  4),
        n_layers = ckpt.get("n_layers", 4),
        window   = ckpt.get("window",   WINDOW),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    err = ckpt.get("val_mpjpe_mm", float("nan"))
    print(f"[TemporalRefiner] Loaded {path}  val_mpjpe={err:.1f}mm")
    return model.to(device)


@torch.no_grad()
def apply_temporal_refiner(
    model: TemporalRefiner,
    skel_3d: np.ndarray,       # (T, N, 15, 3) camera-space root-relative
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> np.ndarray:
    """
    Apply temporal refiner to a full sequence.
    Processes each player independently with a sliding window.
    NaN frames are left as NaN in output.

    Returns: (T, N, 15, 3) refined array (same shape/dtype as input)
    """
    T, N = skel_3d.shape[:2]
    W = model.window
    out = skel_3d.copy()

    model = model.to(device)

    for n in range(N):
        traj = skel_3d[:, n, :, :]           # (T, 15, 3)
        nan_mask = np.isnan(traj).any(axis=(1, 2))   # (T,)

        # Fill NaN with 0 for model input
        traj_filled = np.where(np.isnan(traj), 0.0, traj).astype(np.float32)

        # Batch all windows at once
        half = W // 2
        indices = np.stack([
            np.clip(np.arange(t - half, t + half + 1), 0, T - 1)
            for t in range(T)
        ])                                    # (T, W)
        windows = traj_filled[indices]        # (T, W, 15, 3)

        x = torch.from_numpy(windows).to(device)
        pred = model(x)                       # (T, W, 15, 3)

        # Only keep the center frame output
        center_pred = pred[:, half, :, :].cpu().numpy()   # (T, 15, 3)

        # Restore NaN where input was NaN
        center_pred[nan_mask] = np.nan
        out[:, n, :, :] = center_pred

    return out

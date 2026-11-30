# SMART — FIFA Skeleton Tracking Light 2026 | Rank 6 | CVSports - CVPR26

Inference code for **SMART: SMPLest-X Mesh Adaptation and RAFT Tracking**.
Result on the validation split: score **0.648** (global MPJPE 0.370 m, local MPJPE 0.0555 m).
The score is `global + 5 × local` MPJPE.

## Contents

```
SMART/
  code/preprocess.py            stage 1: SMPLest-X on every player box
  code/main.py                  stage 2: temporal refiner, RAFT camera tracking, world placement, smoothing
  code/lib/smplestx_lifter.py   SMPLest-X wrapper
  code/lib/raft_tracker.py      RAFT-small camera tracker
  code/lib/temporal_refiner.py  temporal transformer applied to the 3D pose
  weights/                      model weights (downloaded separately, see Setup step 5)
  splits/                       WorldPose clips used to train the weights
  run_inference.sh
  requirements.txt
```

## Setup

Run all setup commands from `<root>`, with this layout:

```
<root>/
  SMART/                                    ← this folder, with weights/ inside it
  FIFA-Skeletal-Tracking-Starter-Kit-2026/  ← official starter kit, with the competition data in its data/
```

1. **Environment** (Python 3.10, CUDA 12.4):
   ```bash
   conda create -p <env> python=3.10 && conda activate <env>
   pip install -r SMART/requirements.txt
   ```
2. **FIFA starter kit** (MIT), tested at commit `224ab60`:
   ```bash
   git clone https://github.com/FIFA-Skeletal-Light-Tracking-Challenge/FIFA-Skeletal-Tracking-Starter-Kit-2026
   git -C FIFA-Skeletal-Tracking-Starter-Kit-2026 checkout 224ab60fff9cbea8030983046250eb22d77087e5
   ```
   The kit already ships `data/pitch_points.txt` and `data/sequences_val.txt`. Add the organisers' `boxes/`,
   `cameras/` and `videos/` folders to its `data/`.
   SMART imports the kit's `lib/camera_tracker.py` and `lib/postprocess.py`.
3. **SMPLest-X code**, used as a library:
   ```bash
   git clone https://github.com/SMPLCap/SMPLest-X SMART/code/lib/SMPLest-X
   (cd SMART/code/lib/SMPLest-X && git checkout fdebd887a317f9004b435c57812d1a8936295360 \
     && touch main/__init__.py models/__init__.py utils/__init__.py human_models/__init__.py)
   ```
4. **SMPL-X body model** (license required, cannot be redistributed). Create the folder
   `mkdir -p SMART/code/lib/SMPLest-X/human_models/human_model_files/smplx` and put these files in it:
   - `SMPLX_NEUTRAL.npz/.pkl`, `SMPLX_MALE.npz/.pkl` and `SMPLX_FEMALE.npz/.pkl`, from `models/smplx/` of
     `models_smplx_v1_1.zip` (https://smpl-x.is.tue.mpg.de)
   - `SMPLX_to_J14.pkl`, `MANO_SMPLX_vertex_ids.pkl` and `SMPL-X__FLAME_vertex_ids.npy`, from
     `common/utils/human_model_files/smplx/` of the HuggingFace Space `caizhongang/SMPLer-X`
5. **Weights**: create `SMART/weights/` and put five files in it. The code downloads nothing at run time.

   From the SMART weights folder, https://drive.google.com/drive/folders/1GmuggYNY73vLdYUFhZJgKoAZ3KUD9zaQ?usp=sharing:

   | File | Size | What it is |
   |---|---|---|
   | `smart_smplestx_finetuned.pth.tar` | 2.8 GB | SMART fine-tuned SMPLest-X ViT-H (network only) |
   | `temporal_refiner.pth` | 3.3 MB | SMART temporal refiner |
   | `raft_small.pth` | 4 MB | torchvision RAFT-small (`Raft_Small_Weights.C_T_V2`) |

   From the public SMPLest-X release, folder `smplest_x_h/` of https://huggingface.co/waanqii/SMPLest-X
   (keep the original file names):

   | File | Size | What it is |
   |---|---|---|
   | `smplest_x_h.pth.tar` | 8.2 GB | public SMPLest-X ViT-H weights |
   | `config_base.py` | 3 KB | SMPLest-X ViT-H model config |

   SHA-256 checksums let you confirm the three SMART files downloaded from Drive are complete and unaltered.
   Run this; every file should report `OK`:
```bash
cd SMART/weights && sha256sum -c <<'EOF'
54c49b70277f3c09ea9f2f21b22a973b78f4876f99718e46fdef6d7b1a60320b  smart_smplestx_finetuned.pth.tar
1cdb2964cb35339ac2a13c01e8ec1a3de93cf0f1b4147d89bf107c0f2ea20899  temporal_refiner.pth
01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27  raft_small.pth
EOF
```

## Run

```bash
cd SMART && bash run_inference.sh val
```

If the starter kit is somewhere else, prefix the command with `KIT=/path/to/FIFA-Skeletal-Tracking-Starter-Kit-2026`.

| Step | Output | Time (val, 1× A10G) |
|---|---|---|
| 1a `preprocess.py --model pretrained` | `outputs/skel_2d_pretrained/{seq}.npy`: 2D joints, (T, N, 15, 2) | ~51 min |
| 1b `preprocess.py --model finetuned` | `outputs/skel_3d_finetuned/{seq}.npy`: 3D pose, (T, N, 15, 3) | ~51 min |
| 2 `main.py` | `outputs/submission_val.npz`: `{seq: (N_players, T, 15, 3)}` world-space FIFA-15 joints, NaN where absent | ~27 min |

Steps 1a/1b skip sequences that already have outputs; pass `--overwrite` to rerun them.
FIFA-15 order: Nose, RShoulder, LShoulder, RElbow, LElbow, RWrist, LWrist, RHip, LHip, RKnee, LKnee,
RAnkle, LAnkle, RBigToe, LBigToe.

**Reproducibility:** steps 1b and 2 reproduce our arrays bit for bit. Step 1a matches our 2D joints to within
1.2e-4 px, but those tiny differences shift a small share of the foot anchors in step 2. As a result, the final
global positions differ from our submission by 1.8 mm on average, and the score changes by at most ±0.002.

## WorldPose overlap

`splits/worldpose_finetune_train_70.txt` and `splits/worldpose_finetune_val_19.txt` are the clip lists stored in
the fine-tuned checkpoint.

## License

SMART code (this repository): MIT, see `LICENSE`. Parts of `code/main.py` are adapted from the FIFA starter kit (MIT, Copyright (c) 2025 G3P-Workshop).

SMPLest-X code and weights: S-Lab License 1.0 (non-commercial). The fine-tuned weights are also derived from
WorldPose (ETH Zurich, non-commercial research use only). SMPL-X: its own license, obtained from its website.

## Citation

If you use this code or the weights, please cite:

```bibtex
@misc{rawat2026smartsmplestxmeshadaptation,
      title={SMART: SMPLest-X Mesh Adaptation and RAFT Tracking for Soccer Pose Estimation},
      author={Parthsarthi Rawat},
      year={2026},
      eprint={2605.31551},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.31551},
}
```

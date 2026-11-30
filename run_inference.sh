#!/bin/bash
# SMART inference on the validation split. Run from this folder:  bash run_inference.sh val
# Writes outputs/skel_2d_pretrained/, outputs/skel_3d_finetuned/ and outputs/submission_<split>.npz
set -e
cd "$(dirname "$0")"
SPLIT=${1:-val}
KIT=${KIT:-../FIFA-Skeletal-Tracking-Starter-Kit-2026}
SEQS=$KIT/data/sequences_${SPLIT}.txt

# Stage 1a: 2D joints from the public SMPLest-X ViT-H
python code/preprocess.py -s "$SEQS" --kit "$KIT" --model pretrained
# Stage 1b: 3D pose from the SMART fine-tuned SMPLest-X
python code/preprocess.py -s "$SEQS" --kit "$KIT" --model finetuned
# Stage 2: temporal refiner, RAFT camera tracking, world placement, smoothing
python code/main.py -s "$SEQS" --kit "$KIT" -o outputs/submission_${SPLIT}.npz

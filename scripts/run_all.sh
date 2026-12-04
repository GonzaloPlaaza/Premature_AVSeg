#!/usr/bin/env bash
# End-to-end public benchmark on i-ROP: train 5 folds, out-of-fold predictions, baselines, evaluation.
# Prerequisite: the i-ROP images are in data/irop/ (see README). Usage: bash scripts/run_all.sh [experiment_name]
set -euo pipefail
cd "$(dirname "$0")/.."
EXP=experiments/${1:-native_e200}

for k in 1 2 3 4 5; do python train.py --fold $k --out "$EXP"; done

bash baselines/setup_baselines.sh
python inference.py --oof "$EXP" --checkpoint last_model.pth --out predictions/ours_oof
python baselines/run_automorph.py --dataset irop --out predictions/automorph
python baselines/run_retsam.py    --dataset irop --out predictions/retsam
python inference.py --weights external/weights/OCULAR-Net.pth --geometry resize:1024 --dataset irop --out predictions/ocularnet

python evaluate.py --dataset irop --pred_root predictions --methods ours_oof ocularnet retsam automorph --ref ours_oof --out results/irop

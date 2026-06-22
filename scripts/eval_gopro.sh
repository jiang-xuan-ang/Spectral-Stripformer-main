#!/usr/bin/env bash
set -e

DATA_ROOT=${DATA_ROOT:-datasets/GoPro/test}
CKPT=${CKPT:-checkpoints/sfi_net_gopro_v1.0.0.pth}
CONFIG=${CONFIG:-configs/spectral_stripformer.yaml}
SAVE_DIR=${SAVE_DIR:-results/}

python evaluation/eval_gopro.py \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --data_root "$DATA_ROOT" \
  --crop_border 16 \
  --model_color bgr \
  --save_dir "$SAVE_DIR"

#!/usr/bin/env bash
set -e

DATA_ROOT=${DATA_ROOT:-datasets/GoPro}
CKPT=${CKPT:-checkpoints/spectral_stripformer_gopro.pth}
CONFIG=${CONFIG:-configs/spectral_stripformer.yaml}
SAVE_DIR=${SAVE_DIR:-results/}
PRETRAINED=${PRETRAINED:-checkpoints/spectral_stripformer_stage1.pth}

EXTRA_ARGS=()
if [ -f "$PRETRAINED" ]; then
  EXTRA_ARGS+=(--pretrained "$PRETRAINED")
fi
if [ -f "$CKPT" ]; then
  EXTRA_ARGS+=(--resume "$CKPT")
fi

python train.py \
  --config "$CONFIG" \
  --data_root "$DATA_ROOT" \
  --stage stage2 \
  --save_dir "$SAVE_DIR" \
  --use_minimal_loss_wrapper \
  "${EXTRA_ARGS[@]}"

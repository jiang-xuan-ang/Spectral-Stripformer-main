#!/usr/bin/env bash
set -e

DATA_ROOT=${DATA_ROOT:-datasets/GoPro}
CKPT=${CKPT:-checkpoints/sfi_net_gopro_v1.0.0.pth}
CONFIG=${CONFIG:-configs/spectral_stripformer.yaml}
SAVE_DIR=${SAVE_DIR:-results/}

python benchmarks/benchmark_resolution.py \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --height 1080 \
  --width 1920 \
  --precision fp16 \
  --warmup 30 \
  --repeat 100 \
  --output "$SAVE_DIR/benchmark_1080p.json"

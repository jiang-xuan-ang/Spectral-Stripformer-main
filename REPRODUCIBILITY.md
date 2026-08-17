# Reproducibility map

This document maps each reported result to the public artifact needed to inspect or rerun it. The public datasets are not redistributed; obtain them from the original project pages listed in [DATASETS.md](DATASETS.md).

| Manuscript table | Public source table | Primary artifact | Protocol summary |
|---|---|---|---|
| Table 3, GoPro comparison | `results/table3_gopro.csv` | `checkpoints/sfi_net_gopro_v1.0.0.pth`, `scripts/eval_gopro.sh` | 1111 GoPro test pairs, RGB PSNR/SSIM, crop border 16, BGR model input after subtracting 0.5 |
| Table 4, cross-dataset evaluation | `results/table4_cross_dataset.csv` | `scripts/eval_hide.sh`, `scripts/eval_realblur_j.sh`, `scripts/eval_realblur_r.sh` | GoPro-trained checkpoint; HIDE/RealBlur crop border 0; RealBlur uses ECC alignment on valid regions |
| Table 5, high-resolution efficiency | `results/table5_efficiency.csv` | `scripts/benchmark_720p.sh`, `scripts/benchmark_1080p.sh` | NVIDIA RTX 4090, FP16 inference, FP32 FFT path, batch size 1, 30 warm-ups, 100 measured forward passes, CUDA synchronization; centered uniform synthetic input; output postprocessing excluded from timing |
| Table 6, component analysis | `results/table6_ablation.csv` | `configs/ablation_bottleneck_*.yaml` | The ablation flags modify the 12 bottleneck SFABs only; decoder SFABs retain their full settings and the convolutional encoders are unchanged. Shared stage-1 initialization and stage-2 protocol; author evaluation summaries are archived in `results/provenance/` |

The checkpoint is validated to load strictly into the full-model configuration with 18.97863 M parameters. The source tables record reported values exactly as shown in the manuscript. Third-party baseline weights are not redistributed; official sources are listed in [checkpoints/README.md](checkpoints/README.md).

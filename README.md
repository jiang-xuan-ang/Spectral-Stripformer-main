# SFI-Net: Frequency-Gated Strip Fourier Interaction

This repository accompanies the manuscript *Frequency-Gated Strip Fourier Interaction for Efficient High-Resolution Dynamic Scene Deblurring*. SFI-Net is an encoder-decoder deblurring network built around Strip Fourier Interaction (SFI), a directional frequency-domain interaction operator.

SFI converts features into horizontal and vertical strip sequences, applies one-dimensional rFFT/irFFT along strip length, reweights spectral coefficients with an amplitude-guided gate, and recalibrates reconstructed strip responses before bidirectional fusion. The method is evaluated as a high-resolution quality-efficiency trade-off, not as a universal state-of-the-art claim.

## Release contents

- `checkpoints/sfi_net_gopro_v1.0.0.pth`: author-released GoPro checkpoint used for the reported SFI-Net results.
- `configs/`: full-model and bottleneck-only controlled-ablation configurations.
- `evaluation/` and `scripts/`: evaluation and benchmark entry points.
- `results/`: editable CSV source tables for manuscript Tables 3--6 and their provenance notes.
- `results/provenance/`: strict evaluation summaries that map the reported values to the author-run protocol.

Public GoPro, HIDE, RealBlur-J, and RealBlur-R datasets, as well as third-party baseline checkpoints, are not redistributed. See [DATASETS.md](DATASETS.md) and [checkpoints/README.md](checkpoints/README.md).

## Reported SFI-Net results

The reported GoPro result is 33.21 dB PSNR and 0.9628 SSIM. Under the documented NVIDIA RTX 4090 FP16 protocol, the reported 720p/1080p latency is 174.60/457.00 ms and peak memory is 1543.20/3282.70 MiB. The editable source values and evaluation conditions are in [results/README.md](results/README.md).

## Installation

```bash
conda env create -f environment.yml
conda activate spectral-stripformer
pip install -r requirements.txt
```

The environment files record the package families used by the public scripts. Record resolved package versions in an environment lock file when reproducing this archival release on a different system.

## Evaluation and benchmarking

The released checkpoint is loaded strictly. Quality evaluation decodes images as RGB, converts the model input to BGR, subtracts 0.5, converts the model output back to RGB, and adds 0.5 before clamping and metric computation. This matches the reported SFI-Net protocol.

```bash
CKPT=checkpoints/sfi_net_gopro_v1.0.0.pth bash scripts/eval_gopro.sh
CKPT=checkpoints/sfi_net_gopro_v1.0.0.pth bash scripts/eval_hide.sh
CKPT=checkpoints/sfi_net_gopro_v1.0.0.pth bash scripts/eval_realblur_j.sh
CKPT=checkpoints/sfi_net_gopro_v1.0.0.pth bash scripts/eval_realblur_r.sh
CKPT=checkpoints/sfi_net_gopro_v1.0.0.pth bash scripts/benchmark_720p.sh
CKPT=checkpoints/sfi_net_gopro_v1.0.0.pth bash scripts/benchmark_1080p.sh
```

The benchmark protocol uses one image per forward pass, 30 warm-up iterations, 100 timed passes, CUDA synchronization, FP16 inference, and FP32 FFT operations. It times a centered uniform synthetic input (`uniform[0,1]-0.5`) and does not time output postprocessing. FLOPs are profiler estimates and may undercount FFT or complex operations.

## Training scope

The public training wrappers expose the architecture-level two-stage GoPro workflow. They decode RGB images, reorder channels to BGR, and center inputs and targets by subtracting 0.5, matching the released checkpoint interface. The paper checkpoint used the authors' complete loss setup, including Charbonnier, edge, and contrastive losses. The compact public wrapper implements Charbonnier and edge losses only. It is suitable for architecture-level training and adaptation, but it must not be presented as an exact reconstruction of the released checkpoint.

## Citation, licence, and archival DOI

Code, documentation, result tables, and the author-released checkpoint are distributed under the [MIT License](LICENSE). Use [CITATION.cff](CITATION.cff) to cite this version.

The repository includes `.zenodo.json` for GitHub--Zenodo archiving. After the `v1.0.0` GitHub Release is created through an enabled Zenodo integration, add the issued DOI to the repository and manuscript. See [RELEASE.md](RELEASE.md).

## Naming and backward compatibility

The manuscript terminology is **SFI-Net** for the complete network, **SFI** for Strip Fourier Interaction, and **SFAB** for Strip Fourier-Aware Block. Legacy implementation identifiers such as `models/spectral_stripformer.py`, `SpectralStripformer`, `SpectralStripInteraction`, `Stripformer2`, and the `spectral-stripformer` environment name are retained only to preserve checkpoint, import-path, and command compatibility. They do not denote the current method terminology.

## Limitations

The released checkpoint is trained on GoPro. Cross-dataset behavior is mixed on HIDE, RealBlur-J, and RealBlur-R, and fixed horizontal and vertical directions may not represent all real motion patterns. Efficiency depends on the GPU, FFT implementation, precision, memory layout, and deployment framework.

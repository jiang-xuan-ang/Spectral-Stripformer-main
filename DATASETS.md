# Dataset Preparation

Datasets are not included in this repository. Prepare the public datasets with the following minimum layout:

```text
datasets/
|-- GoPro/
|   |-- train/
|   `-- test/
|-- HIDE/
|   `-- test/
`-- RealBlur/
    |-- RealBlur_J/
    `-- RealBlur_R/
```

GoPro is used for training and in-domain testing. HIDE, RealBlur-J, and RealBlur-R are used only for zero-shot evaluation with GoPro-trained weights.

Evaluation settings:

| Dataset | Use | Crop border | Notes |
|---|---|---:|---|
| GoPro | training and testing | 16 | RGB PSNR/SSIM |
| HIDE | zero-shot testing | 0 | RGB PSNR/SSIM |
| RealBlur-J | zero-shot testing | 0 | ECC alignment, valid aligned regions |
| RealBlur-R | zero-shot testing | 0 | ECC alignment, valid aligned regions |

Official dataset/project pages:

- GoPro: https://seungjunnah.github.io/Datasets/gopro
- HIDE: https://github.com/joanshen0508/HA_deblur
- RealBlur: https://cg.postech.ac.kr/research/realblur/

The evaluation scripts discover paired images from common `blur`/`sharp` or `blur`/`gt` subfolders. If the official dataset layout differs, create symlinks or copy-free directory views that match the layout above.

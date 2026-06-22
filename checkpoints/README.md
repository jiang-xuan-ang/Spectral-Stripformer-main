# Checkpoints

## Author-released SFI-Net checkpoint

The GoPro-trained checkpoint supporting the reported SFI-Net results is included in this release.

| File | Version | SHA256 | Parameters | Intended use |
|---|---|---|---:|---|
| `sfi_net_gopro_v1.0.0.pth` | v1.0.0 | `21143682bcc1735164bf9155a63daa4ec15aa32ec81a501d0fbca7f534d15341` | 18.97863 M | GoPro evaluation, cross-dataset evaluation, and the documented 720p/1080p benchmark protocol |

The checkpoint is strictly compatible with `configs/spectral_stripformer.yaml`. It is distributed under the repository [MIT License](../LICENSE). Verify the checksum before use:

```bash
sha256sum checkpoints/sfi_net_gopro_v1.0.0.pth
```

The ablation configurations are included for inspection. Their checkpoint files are not part of this initial public release.

## Baseline checkpoints

The baseline checkpoints used for EVSSM, FFTformer, LoFormer, NAFNet, Restormer, and Stripformer were downloaded from the official repositories or official release channels of the corresponding methods. They are not redistributed in this repository.

Users should download baseline checkpoints from the original official sources and follow the corresponding licenses and usage terms.

The original download dates of some baseline checkpoints were not recorded. Instead, the table below reports the official source verified during repository preparation and the SHA256 checksum of the local checkpoint files used in our evaluation when available.

`Source verified on` records when the official source was checked during repository preparation; it is not the original checkpoint download date.

| Method | Official repository / release page | Local checkpoint filename | Source verified on | Local SHA256 | Notes |
|---|---|---|---|---|---|
| EVSSM | [kkkls/EVSSM](https://github.com/kkkls/EVSSM) | net_g_GoPro.pth | 2026-06-11 | 215ce276f27c806259a92b741b66ef61b5d86d068c7efbcb2757a5eea2d0fc19 | Official checkpoint; not redistributed; official repository provides the checkpoint release channel |
| FFTformer | [kkkls/FFTformer](https://github.com/kkkls/FFTformer) | fftformer_GoPro.pth | 2026-06-11 | 336717b7c4e97b66af112cc7878106cb185b698bd872c2a8247911507540b2a3 | Official checkpoint; not redistributed; local filename recorded from evaluation setup |
| LoFormer | [INVOKERer/LoFormer](https://github.com/INVOKERer/LoFormer) | LoFormer.pth | 2026-06-11 | 06a5205c611cc19b03bdf6e9105a2d0fe4d2c052e7249efa68a53846dec12797 | Official checkpoint; not redistributed; official repository links pretrained deblurring models |
| NAFNet | [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet) | NAFNet-GoPro-width64.pth | 2026-06-11 | 329d3ab4077b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f | Official checkpoint; not redistributed; GoPro width64 model |
| Restormer | [swz30/Restormer](https://github.com/swz30/Restormer) | motion_deblurring.pth | 2026-06-11 | 194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31 | Official checkpoint; not redistributed; motion deblurring model |
| Stripformer | [pp00704831/Stripformer-ECCV-2022-](https://github.com/pp00704831/Stripformer-ECCV-2022-) | Stripformer_gopro.pth | 2026-06-11 | e2f751897ae22d673553d4f67cea6924f48056c0a5ed95a07f380827a917e3bb | Official checkpoint; not redistributed; GoPro model |

## Expected local structure

After downloading third-party baseline checkpoints manually, place them as follows:

```text
checkpoints/
|-- sfi_net_gopro_v1.0.0.pth
`-- baselines/
    |-- evssm/
    |-- fftformer/
    |-- loformer/
    |-- nafnet/
    |-- restormer/
    `-- stripformer/
```

The evaluation scripts use these paths as examples. Users may modify the paths according to their local setup.

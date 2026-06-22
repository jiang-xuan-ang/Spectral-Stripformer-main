# SFI-Net model card

## Model details

SFI-Net is an encoder-decoder network for single-image dynamic scene deblurring. Its directional Spectral Strip Interaction operator applies one-dimensional spectral modulation along horizontal and vertical feature strips.

- Released artifact: `checkpoints/sfi_net_gopro_v1.0.0.pth`
- Architecture configuration: `configs/spectral_stripformer.yaml`
- Parameter count: 18.97863 M
- Training source: GoPro blurred/sharp image pairs

## Intended use

Use the released checkpoint to reproduce the reported SFI-Net evaluation and benchmark protocol, to inspect the architecture, and as an initialization point for research on image restoration. Use the public GoPro, HIDE, and RealBlur datasets only under their original terms.

## Evaluation scope

The released checkpoint supports the reported GoPro, HIDE, RealBlur-J, and RealBlur-R evaluations. GoPro is the in-domain dataset. HIDE and RealBlur are zero-shot evaluations using GoPro-trained weights. See [results/README.md](results/README.md) for the source tables and protocol mapping.

## Limitations

The checkpoint does not establish universal superiority in restoration quality or latency. Cross-dataset performance is mixed, fixed horizontal and vertical directions may not represent all real motion patterns, and runtime depends on hardware and software implementation.

## Licence

The checkpoint and accompanying code are released under the repository [MIT License](LICENSE). Third-party baseline checkpoints and datasets are excluded and remain subject to their original licences.

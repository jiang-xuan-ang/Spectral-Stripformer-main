# Color and normalization protocol

All quality metrics are calculated on RGB images in the `[0,1]` domain after required model-specific postprocessing. The table below records the protocol used by the original common evaluation harness for the reported comparisons.

| Model | Model-input channel order | Input transform | Output transform before metrics |
|---|---|---|---|
| Stripformer | BGR | RGB decode, channel flip, subtract 0.5 | channel flip to RGB, add 0.5, clamp to `[0,1]` |
| SFI-Net (legacy `Stripformer2`) | BGR | RGB decode, channel flip, subtract 0.5 | channel flip to RGB, add 0.5, clamp to `[0,1]` |
| EVSSM | RGB | none | clamp to `[0,1]` |
| FFTformer | RGB | none | clamp to `[0,1]` |
| LoFormer | RGB | none | clamp to `[0,1]` |
| NAFNet | RGB | none | clamp to `[0,1]` |
| Restormer | RGB | none | clamp to `[0,1]` |

SFI-Net's public evaluation scripts implement the second row explicitly. Do not apply BGR conversion or `+0.5` to the RGB/no-normalization models listed above during quality evaluation.

## Efficiency measurements

The reported high-resolution efficiency measurements time forward inference only. The original benchmark harness generated a uniform `[0,1]` tensor and centered it by subtracting 0.5 for all models. It did not convert output tensors back to image space, and it did not compute image-quality metrics. For synthetic i.i.d. benchmark tensors, channel ordering does not change tensor shape or the operation graph; color conversion is therefore not part of the timed forward path.

# Author evaluation summaries

The files in this directory are compact, author-generated summaries of the strict evaluation protocol used to prepare the reported tables.

- `gopro_strict_summary.txt`: GoPro PSNR/SSIM results for the compared methods.
- `hide_strict_summary.txt`: HIDE zero-shot results.
- `realblur_strict_summary.txt`: RealBlur-J and RealBlur-R zero-shot results after ECC alignment.
- `efficiency_summary.txt`: fixed-resolution FP32 and FP16 latency, memory, parameter, and profiler-estimated FLOP measurements.
- `ablation_strict_summary.txt`: GoPro component-ablation results.

The summaries use the legacy internal model label `Stripformer2`, which denotes SFI-Net in the current manuscript and repository. They exclude images, public dataset files, and third-party checkpoint binaries.

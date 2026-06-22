# Environment scope

The public package specifies Python 3.10 and its required package families in `environment.yml` and `requirements.txt`. The exact frozen package versions used for the reported experiments were not retained in this public subset.

For a new reproduction, create the environment from the supplied files, record the resolved Conda and pip versions, and include the GPU driver, CUDA runtime, PyTorch version, and FFT backend in the resulting benchmark report. Do not represent a newly created environment as the original training environment without an author-verified lock file.

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import build_model, load_checkpoint


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def estimate_flops(model, x, use_amp):
    try:
        from torch.profiler import ProfilerActivity, profile

        activities = [ProfilerActivity.CPU]
        if x.is_cuda:
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities, record_shapes=True, with_flops=True) as prof:
            if use_amp and x.is_cuda:
                with torch.amp.autocast("cuda", enabled=True):
                    model(x)
            else:
                model(x)
        flops = sum(evt.flops for evt in prof.key_averages())
        return flops / 1e9 if flops else None
    except Exception as exc:
        print(f"[flops] profiler estimate unavailable: {exc}")
        return None


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def make_benchmark_input(height, width, device):
    """Match the reported forward-only benchmark input distribution.

    The benchmark measures forward latency and peak memory only. It uses a
    uniformly distributed synthetic tensor in [0, 1], then centers it in
    [-0.5, 0.5]. No output conversion is timed or reported.
    """
    return torch.rand(1, 3, height, width, device=device) - 0.5


def main():
    parser = argparse.ArgumentParser("Benchmark Spectral Stripformer at a fixed resolution")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--output", default=None)
    parser.add_argument("--skip_flops", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the reported latency and peak-memory benchmark protocol.")

    device = torch.device("cuda")
    model = build_model(args.config)
    model = load_checkpoint(model, args.checkpoint, device).eval()
    use_amp = args.precision == "fp16"
    x = make_benchmark_input(args.height, args.width, device)

    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for _ in range(args.warmup):
            if use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    model(x)
            else:
                model(x)
        synchronize(device)

        timings = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            if use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    model(x)
            else:
                model(x)
            synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)

    peak_memory_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    flops_est_g = None if args.skip_flops else estimate_flops(model, x, use_amp)

    result = {
        "latency_mean_ms": float(statistics.mean(timings)),
        "latency_std_ms": float(statistics.pstdev(timings)) if len(timings) > 1 else 0.0,
        "peak_memory_mib": float(peak_memory_mib),
        "params_m": float(count_params(model)),
        "flops_est_g": flops_est_g,
        "height": args.height,
        "width": args.width,
        "precision": args.precision,
        "input_distribution": "uniform[0,1]-0.5",
        "output_postprocessing_timed": False,
        "warmup": args.warmup,
        "repeat": args.repeat,
    }

    print("FLOPs are profiler-estimated and may undercount FFT/complex operations.")
    print(json.dumps(result, indent=2))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()

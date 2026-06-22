import argparse
import json
import math
import os
import sys
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from skimage.metrics import structural_similarity
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.spectral_stripformer import SpectralStripformer


IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def crop_border(img, border):
    if border <= 0:
        return img
    h, w = img.shape[:2]
    if h <= 2 * border or w <= 2 * border:
        raise ValueError(f"Image too small for crop border {border}: {img.shape}")
    return img[border:-border, border:-border, ...]


def rgb_psnr(pred, target, data_range=1.0):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * math.log10((data_range * data_range) / mse))


def rgb_ssim(pred, target, data_range=1.0):
    return float(structural_similarity(target, pred, channel_axis=2, data_range=data_range))


def pad_to_multiple(x, multiple=32):
    h, w = x.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, h, w


def crop_back(x, h, w):
    return x[..., :h, :w]


def _candidate_sharp_paths(blur_path):
    parts = list(Path(blur_path).parts)
    candidates = []
    for idx, part in enumerate(parts):
        lower = part.lower()
        if lower in {"blur", "blurred", "input", "inputs"}:
            for sharp_name in ("sharp", "gt", "GT", "target", "targets"):
                new_parts = parts.copy()
                new_parts[idx] = sharp_name
                candidates.append(Path(*new_parts))
    return candidates


def discover_pairs(data_root, dataset_name):
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    dataset_name = dataset_name.lower()
    if dataset_name.startswith("realblur"):
        suffix = "J" if "j" in dataset_name else "R"
        for list_root in (root, root.parent):
            list_path = list_root / f"RealBlur_{suffix}_test_list.txt"
            if list_path.exists():
                pairs = []
                for line in list_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        gt_path = list_root / parts[0]
                        blur_path = list_root / parts[1]
                        if blur_path.exists() and gt_path.exists():
                            pairs.append((blur_path, gt_path))
                if pairs:
                    return sorted(pairs)

    if dataset_name == "hide":
        gt_root = root / "GT"
        test_root = root / "test"
        pairs = []
        if gt_root.exists() and test_root.exists():
            for blur_path in sorted(test_root.rglob("*")):
                if blur_path.suffix.lower() in IMG_EXTENSIONS:
                    gt_path = gt_root / blur_path.name
                    if gt_path.exists():
                        pairs.append((blur_path, gt_path))
            if pairs:
                return pairs

    blur_files = []
    for ext in IMG_EXTENSIONS:
        blur_files.extend(glob(str(root / "**" / "blur" / f"*{ext}"), recursive=True))
        blur_files.extend(glob(str(root / "**" / "blurred" / f"*{ext}"), recursive=True))
        blur_files.extend(glob(str(root / "**" / "input" / f"*{ext}"), recursive=True))

    pairs = []
    for blur_path in sorted(set(blur_files)):
        for sharp_path in _candidate_sharp_paths(blur_path):
            if sharp_path.exists():
                pairs.append((Path(blur_path), sharp_path))
                break

    if not pairs:
        raise RuntimeError(
            f"No paired images found under {root}. Expected common blur/sharp, blur/gt, or HIDE/RealBlur list-file layouts."
        )
    return pairs


def image_align_ecc(restored, target):
    z = restored.astype(np.float32)
    x = target.astype(np.float32)
    denom = np.sum(z * z)
    if denom > 0:
        z = (np.sum(x * z) / denom) * z

    warp_mode = cv2.MOTION_HOMOGRAPHY
    warp_matrix = np.eye(3, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 0)

    x_gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    z_gray = cv2.cvtColor(z, cv2.COLOR_RGB2GRAY)
    try:
        _, warp_matrix = cv2.findTransformECC(
            x_gray,
            z_gray,
            warp_matrix,
            warp_mode,
            criteria,
            inputMask=None,
            gaussFiltSize=5,
        )
    except cv2.error:
        pass

    h, w = x.shape[:2]
    aligned = cv2.warpPerspective(
        z,
        warp_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    mask = cv2.warpPerspective(
        np.ones_like(z, dtype=np.float32),
        warp_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return aligned * mask, x * mask, mask


def masked_psnr(pred, target, mask, data_range=1.0):
    denom = np.sum(mask)
    if denom <= 0:
        return float("nan")
    mse = np.sum((pred - target) ** 2, dtype=np.float64) / denom
    if mse == 0:
        return float("inf")
    return float(10.0 * math.log10((data_range * data_range) / mse))


def masked_ssim(pred, target, mask, data_range=1.0):
    value, ssim_map = structural_similarity(
        target,
        pred,
        channel_axis=2,
        gaussian_weights=True,
        data_range=data_range,
        full=True,
        use_sample_covariance=False,
    )
    del value
    masked = ssim_map * mask
    radius = int(3.5 * 1.5 + 0.5)
    win_size = 2 * radius + 1
    pad = (win_size - 1) // 2
    if masked.shape[0] > 2 * pad and masked.shape[1] > 2 * pad:
        masked = masked[pad:-pad, pad:-pad, :]
        mask = mask[pad:-pad, pad:-pad, :]
    denom = mask.sum(axis=(0, 1))
    denom[denom == 0] = 1.0
    per_channel = masked.sum(axis=(0, 1)) / denom
    return float(np.mean(per_channel))


def build_model(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg.get("model", {})
    return SpectralStripformer(
        enable_fft=bool(model_cfg.get("enable_fft", True)),
        use_gate=bool(model_cfg.get("use_gate", True)),
        stripe_mode=str(model_cfg.get("stripe_mode", "both")),
        proj_ks=int(model_cfg.get("proj_ks", 1)),
    )


def load_checkpoint(model, checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict):
        for key in ("model_state", "state_dict", "params"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    state = {}
    for key, value in ckpt.items():
        state[key.replace("module.", "", 1) if key.startswith("module.") else key] = value
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint keys do not match the configured SFI-Net architecture. "
            "Use a checkpoint released for this repository and configuration."
        ) from exc
    return model.to(device)


def infer_one(model, img_rgb, device, precision="fp32", normalize=True, model_color="bgr", pad_multiple=32):
    x = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    if normalize:
        x = x - 0.5
    if model_color == "bgr":
        x = x.flip(dims=[1])
    x, h, w = pad_to_multiple(x, pad_multiple)
    use_amp = precision.lower() == "fp16" and device.type == "cuda"
    with torch.no_grad():
        if use_amp:
            with torch.amp.autocast("cuda", enabled=True):
                y = model(x)
        else:
            y = model(x)
    y = crop_back(y, h, w)
    if model_color == "bgr":
        y = y.flip(dims=[1])
    if normalize:
        y = y + 0.5
    y = torch.clamp(y[0], 0, 1).float().cpu().numpy().transpose(1, 2, 0)
    return y


def evaluate_dataset(args, dataset_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.config)
    model = load_checkpoint(model, args.checkpoint, device)
    model.eval()

    pairs = discover_pairs(args.data_root, dataset_name)
    if args.limit:
        pairs = pairs[: args.limit]

    os.makedirs(args.save_dir, exist_ok=True)
    total_psnr = []
    total_ssim = []
    records = []

    for blur_path, sharp_path in tqdm(pairs, desc=f"Evaluating {dataset_name}"):
        blur = read_rgb(blur_path)
        sharp = read_rgb(sharp_path)
        pred = infer_one(
            model,
            blur,
            device,
            precision=args.precision,
            normalize=args.normalize,
            model_color=args.model_color,
            pad_multiple=args.pad_multiple,
        )

        if dataset_name.lower().startswith("realblur"):
            pred_eval, sharp_eval, mask = image_align_ecc(pred, sharp)
            if args.crop_border > 0:
                pred_eval = crop_border(pred_eval, args.crop_border)
                sharp_eval = crop_border(sharp_eval, args.crop_border)
                mask = crop_border(mask, args.crop_border)
            psnr = masked_psnr(pred_eval, sharp_eval, mask)
            ssim = masked_ssim(pred_eval, sharp_eval, mask)
        else:
            pred_eval = crop_border(pred, args.crop_border)
            sharp_eval = crop_border(sharp, args.crop_border)
            psnr = rgb_psnr(pred_eval, sharp_eval)
            ssim = rgb_ssim(pred_eval, sharp_eval)

        total_psnr.append(psnr)
        total_ssim.append(ssim)
        records.append({"blur": str(blur_path), "sharp": str(sharp_path), "psnr": psnr, "ssim": ssim})

    result = {
        "dataset": dataset_name,
        "data_root": str(args.data_root),
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "crop_border": args.crop_border,
        "valid_images": len(records),
        "psnr": float(np.mean(total_psnr)) if total_psnr else None,
        "ssim": float(np.mean(total_ssim)) if total_ssim else None,
        "per_image": records,
    }

    out_path = Path(args.save_dir) / f"{dataset_name.lower()}_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, indent=2))
    print(f"Saved metrics to {out_path}")
    return result


def add_common_eval_args(parser: argparse.ArgumentParser):
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--crop_border", type=int, required=True)
    parser.add_argument("--save_dir", default="results/")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--pad_multiple", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--model_color",
        choices=["rgb", "bgr"],
        default="bgr",
        help="SFI-Net checkpoints use BGR channel order after input normalization.",
    )
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    return parser

import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import discover_pairs, read_rgb
from models.spectral_stripformer import SpectralStripformer


class GoProPairDataset(Dataset):
    def __init__(self, root, crop_size, training=True):
        self.root = Path(root)
        self.crop_size = int(crop_size)
        self.training = bool(training)
        self.pairs = discover_pairs(self.root, "GoPro")

    def __len__(self):
        return len(self.pairs)

    def _augment(self, blur, sharp):
        h, w = blur.shape[:2]
        if h < self.crop_size or w < self.crop_size:
            pad_h = max(0, self.crop_size - h)
            pad_w = max(0, self.crop_size - w)
            blur = cv2.copyMakeBorder(blur, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            sharp = cv2.copyMakeBorder(sharp, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            h, w = blur.shape[:2]

        if self.training:
            top = random.randint(0, h - self.crop_size)
            left = random.randint(0, w - self.crop_size)
        else:
            top = (h - self.crop_size) // 2
            left = (w - self.crop_size) // 2

        blur = blur[top : top + self.crop_size, left : left + self.crop_size, :]
        sharp = sharp[top : top + self.crop_size, left : left + self.crop_size, :]

        if self.training and random.random() < 0.5:
            blur = np.flip(blur, axis=1)
            sharp = np.flip(sharp, axis=1)
        if self.training and random.random() < 0.5:
            blur = np.flip(blur, axis=0)
            sharp = np.flip(sharp, axis=0)
        if self.training:
            k = random.randint(0, 3)
            if k:
                blur = np.rot90(blur, k)
                sharp = np.rot90(sharp, k)
        return np.ascontiguousarray(blur), np.ascontiguousarray(sharp)

    def __getitem__(self, index):
        blur_path, sharp_path = self.pairs[index]
        blur = read_rgb(blur_path)
        sharp = read_rgb(sharp_path)
        blur, sharp = self._augment(blur, sharp)
        # The released SFI-Net checkpoint uses BGR channel order with inputs
        # and targets centered in [-0.5, 0.5]. Images are decoded as RGB.
        blur = torch.from_numpy(blur.transpose(2, 0, 1)).float().flip(0) - 0.5
        sharp = torch.from_numpy(sharp.transpose(2, 0, 1)).float().flip(0) - 0.5
        return blur, sharp


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x, y):
        diff = x - y
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.tensor([[0.05, 0.25, 0.40, 0.25, 0.05]], dtype=torch.float32)
        kernel = torch.matmul(k.t(), k).unsqueeze(0).repeat(3, 1, 1, 1)
        self.register_buffer("kernel", kernel, persistent=False)
        self.loss = CharbonnierLoss()

    def conv_gauss(self, img):
        channels, _, kw, kh = self.kernel.shape
        img = F.pad(img, (kw // 2, kh // 2, kw // 2, kh // 2), mode="replicate")
        return F.conv2d(img, self.kernel, groups=channels)

    def laplacian_kernel(self, current):
        filtered = self.conv_gauss(current)
        down = filtered[:, :, ::2, ::2]
        up = torch.zeros_like(filtered)
        up[:, :, ::2, ::2] = down * 4.0
        filtered = self.conv_gauss(up)
        return current - filtered

    def forward(self, x, y):
        return self.loss(self.laplacian_kernel(x), self.laplacian_kernel(y))


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(cfg):
    model_cfg = cfg.get("model", {})
    return SpectralStripformer(
        enable_fft=bool(model_cfg.get("enable_fft", True)),
        use_gate=bool(model_cfg.get("use_gate", True)),
        stripe_mode=str(model_cfg.get("stripe_mode", "both")),
        proj_ks=int(model_cfg.get("proj_ks", 1)),
    )


def load_state_if_available(model, path, device):
    if not path:
        return
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        print(f"[checkpoint] not found, skipping load: {ckpt_path}")
        return
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        for key in ("model_state", "state_dict", "params"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in ckpt.items()}
    model.load_state_dict(state, strict=False)
    model.to(device)
    print(f"[checkpoint] loaded: {ckpt_path}")


def main():
    parser = argparse.ArgumentParser("Minimal two-stage GoPro training wrapper")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--save_dir", default="results/")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--use_minimal_loss_wrapper",
        action="store_true",
        help=(
            "Use the public training wrapper with Charbonnier and edge losses only. "
            "The paper checkpoint was trained with the authors' full loss setup, "
            "including the contrastive-loss term documented in the manuscript."
        ),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg["train"]
    loss_cfg = cfg.get("loss", {})

    if float(loss_cfg.get("contrastive_weight", 0.0)) > 0 and not args.use_minimal_loss_wrapper:
        raise RuntimeError(
            "This public training wrapper does not include the contrastive-loss term used for the "
            "paper checkpoint. Re-run with --use_minimal_loss_wrapper only for architecture-level "
            "training experiments, or use the authors' full training code to reproduce the reported checkpoint."
        )
    if float(loss_cfg.get("contrastive_weight", 0.0)) > 0:
        print(
            "[loss] using the public Charbonnier+edge minimal wrapper; "
            "the contrastive-loss term documented in the paper is not included in this wrapper."
        )

    if args.stage == "stage1":
        crop_size = int(train_cfg["stage1_crop_size"])
        epochs = int(train_cfg["stage1_epochs"])
        batch_size = int(train_cfg["stage1_batch_size"])
        accum_steps = 1
        output_name = "spectral_stripformer_stage1.pth"
    else:
        crop_size = int(train_cfg["stage2_crop_size"])
        epochs = int(train_cfg["stage2_epochs"])
        batch_size = int(train_cfg["stage2_batch_size"])
        effective_batch = int(train_cfg.get("effective_batch_size", batch_size))
        accum_steps = max(1, effective_batch // batch_size)
        output_name = "spectral_stripformer_gopro.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    load_state_if_available(model, args.pretrained, device)
    load_state_if_available(model, args.resume, device)

    dataset = GoProPairDataset(Path(args.data_root) / "train", crop_size=crop_size, training=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(train_cfg["lr_min"]))
    char_loss = CharbonnierLoss()
    edge_loss = EdgeLoss().to(device)
    edge_weight = float(loss_cfg.get("edge_weight", 0.0))

    os.makedirs(args.save_dir, exist_ok=True)
    model.train()
    for epoch in range(epochs):
        progress = tqdm(loader, desc=f"{args.stage} epoch {epoch + 1}/{epochs}")
        optimizer.zero_grad(set_to_none=True)
        for step, (blur, sharp) in enumerate(progress):
            blur = blur.to(device, non_blocking=True)
            sharp = sharp.to(device, non_blocking=True)
            pred = model(blur)
            loss = char_loss(pred, sharp) + edge_weight * edge_loss(pred, sharp)
            (loss / accum_steps).backward()
            if (step + 1) % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()

    output_path = Path(args.save_dir) / output_name
    torch.save(model.state_dict(), output_path)
    print(f"Saved checkpoint to {output_path}")


if __name__ == "__main__":
    main()

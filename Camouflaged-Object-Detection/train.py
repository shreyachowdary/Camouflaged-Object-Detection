#!/usr/bin/env python
"""Training script for Camouflaged Object Detection."""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import CODDataset
from models import CODUNet


def load_config(config_path: str) -> dict:
    """Load YAML config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_model(cfg: dict) -> nn.Module:
    """Build model from config."""
    m_cfg = cfg["model"]
    model = CODUNet(
        backbone=m_cfg.get("backbone", "resnet50"),
        pretrained=m_cfg.get("pretrained", True),
        num_classes=m_cfg.get("num_classes", 1),
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default="configs/default.yaml", help="Config YAML path")
    parser.add_argument("--dataset-dir", "-d", default=None, help="Base dataset directory")
    parser.add_argument("--output-dir", "-o", default=None, help="Output checkpoint directory")
    parser.add_argument("--resume", "-r", default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    d_cfg = cfg["dataset"]
    t_cfg = cfg["training"]
    o_cfg = cfg["output"]

    dataset_dir = args.dataset_dir or d_cfg.get("train_images")
    if dataset_dir:
        dataset_dir = Path(dataset_dir)
        train_images = str(dataset_dir / "images" / "train") if (dataset_dir / "images" / "train").exists() else str(dataset_dir / "train" / "images")
        train_masks = str(dataset_dir / "masks" / "train") if (dataset_dir / "masks" / "train").exists() else str(dataset_dir / "train" / "masks")
    else:
        train_images = d_cfg.get("train_images") or ""
        train_masks = d_cfg.get("train_masks") or ""

    if not train_images or not Path(train_images).exists():
        print("Warning: Train images path not found. Create datasets/COD10K/images/train and masks/train.")
        return

    input_size = tuple(d_cfg.get("input_size", [352, 352]))
    train_ds = CODDataset(
        images_dir=train_images,
        masks_dir=train_masks,
        input_size=input_size,
        augment=d_cfg.get("augment", True),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=t_cfg.get("batch_size", 8),
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    model = get_model(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=t_cfg.get("lr", 1e-4),
        weight_decay=t_cfg.get("weight_decay", 5e-4),
    )
    epochs = t_cfg.get("epochs", 80)
    save_freq = o_cfg.get("save_freq", 5)
    output_dir = Path(args.output_dir or o_cfg.get("checkpoint_dir", "checkpoints"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        try:
            ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt.get("model", ckpt), strict=False)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0)
    else:
        start_epoch = 0

    criterion = nn.BCELoss()
    best_loss = float("inf")

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for batch in pbar:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad()
            pred = model(images)
            loss = criterion(pred, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "optimizer": optimizer.state_dict(),
                "loss": avg_loss,
            }, output_dir / "best.pth")

        if (epoch + 1) % save_freq == 0:
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "optimizer": optimizer.state_dict(),
                "loss": avg_loss,
            }, output_dir / f"epoch_{epoch+1}.pth")

    print(f"Training complete. Best loss: {best_loss:.4f}")
    print(f"Checkpoints saved to {output_dir}")


if __name__ == "__main__":
    main()

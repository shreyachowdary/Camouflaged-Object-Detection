#!/usr/bin/env python
"""Single-image inference for Camouflaged Object Detection."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import CODUNet


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_model(checkpoint_path: str, config_path: str = None) -> torch.nn.Module:
    """Load model from checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)

    if config_path and Path(config_path).exists():
        cfg = load_config(config_path)
        model = CODUNet(
            backbone=cfg["model"].get("backbone", "resnet50"),
            pretrained=False,
            num_classes=cfg["model"].get("num_classes", 1),
        )
    else:
        model = CODUNet(backbone="resnet50", pretrained=False, num_classes=1)

    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()
    return model, device


def preprocess(image: np.ndarray, size: tuple = (352, 352)) -> torch.Tensor:
    """Preprocess image for model input."""
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size[1], size[0]))
    img = img.astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    img = img.transpose(2, 0, 1)[np.newaxis, ...]
    return torch.from_numpy(img).float()


def postprocess(pred: torch.Tensor, orig_shape: tuple) -> np.ndarray:
    """Resize prediction to original image size."""
    pred = pred.squeeze().cpu().numpy()
    pred = (pred * 255).astype(np.uint8)
    pred = cv2.resize(pred, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_LINEAR)
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", required=True, help="Path to checkpoint (.pth)")
    parser.add_argument("--input", "-i", required=True, help="Input image path")
    parser.add_argument("--output", "-o", default="./results/image_pred.png", help="Output path")
    parser.add_argument("--config", "-c", default=None, help="Config YAML (optional)")
    parser.add_argument("--size", nargs=2, type=int, default=[352, 352], help="Input size H W")
    args = parser.parse_args()

    model, device = load_model(args.model, args.config)
    size = tuple(args.size)

    image = cv2.imread(args.input)
    if image is None:
        print(f"Error: Could not read image {args.input}")
        return

    orig_shape = image.shape[:2]
    x = preprocess(image, size).to(device)

    with torch.no_grad():
        pred = model(x)

    mask = postprocess(pred, orig_shape)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, mask)
    print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    main()

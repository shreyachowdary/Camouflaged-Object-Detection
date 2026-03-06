#!/usr/bin/env python
"""
Generate YOLOv5-style validation batch grid with red bounding boxes.
Output: results/val_batch_labels.jpg (like runs/train/exp/val_batch1_labels.jpg)
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models import CODUNet


def load_model(checkpoint_path: str, config_path: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = yaml.safe_load(open(config_path)) if config_path and Path(config_path).exists() else {}
    model = CODUNet(
        backbone=cfg.get("model", {}).get("backbone", "resnet34"),
        pretrained=False,
        num_classes=1,
    )
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    model = model.to(device).eval()
    return model, device


def preprocess(image, size=(256, 256)):
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size[1], size[0]))
    img = img.astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    img = img.transpose(2, 0, 1)[np.newaxis, ...]
    return torch.from_numpy(img).float()


def postprocess(pred, orig_shape):
    pred = pred.squeeze().cpu().numpy()
    pred = (pred * 255).astype(np.uint8)
    return cv2.resize(pred, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_LINEAR)


def create_detection_view(image, pred, conf_thresh=0.5):
    img = image.copy()
    binary = (pred > (conf_thresh * 255)).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) < 100:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
        (tw, th), _ = cv2.getTextSize("Object", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x, y - th - 8), (x + tw + 4, y), (0, 0, 255), -1)
        cv2.putText(img, "Object", (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def main():
    model_path = ROOT / "checkpoints" / "sample_exp" / "best.pth"
    config_path = ROOT / "configs" / "sample_quick.yaml"
    sample_dir = ROOT / "datasets" / "sample" / "images" / "test"
    if not sample_dir.exists():
        sample_dir = ROOT / "datasets" / "sample" / "images" / "train"
    out_path = ROOT / "results" / "val_batch_labels.jpg"

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return
    if not sample_dir.exists():
        print(f"Sample dir not found: {sample_dir}")
        return

    model, device = load_model(str(model_path), str(config_path))
    images = sorted(sample_dir.glob("*.png"))[:16] or sorted(sample_dir.glob("*.jpg"))[:16]
    results = []
    for p in images:
        im = cv2.imread(str(p))
        if im is None:
            continue
        x = preprocess(im, (256, 256)).to(device)
        with torch.no_grad():
            pred = model(x)
        mask = postprocess(pred, im.shape[:2])
        det = create_detection_view(im, mask)
        results.append(det)

    n_per_row = 4
    cell_h, cell_w = 200, 200
    rows = []
    for i in range(0, len(results), n_per_row):
        row_imgs = results[i : i + n_per_row]
        cells = [cv2.resize(im, (cell_w, cell_h)) for im in row_imgs]
        while len(cells) < n_per_row:
            cells.append(np.zeros((cell_h, cell_w, 3), dtype=np.uint8) + 40)
        rows.append(np.hstack(cells))
    grid = np.vstack(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

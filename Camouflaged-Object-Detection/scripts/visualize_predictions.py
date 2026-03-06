#!/usr/bin/env python
"""Visualize predictions with overlay and heatmap."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.visualization import visualize_prediction, create_heatmap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", required=True, help="Input image path")
    parser.add_argument("--pred", "-p", required=True, help="Prediction mask path")
    parser.add_argument("--gt", "-g", default=None, help="Ground truth mask (optional)")
    parser.add_argument("--output", "-o", default="./results/vis.png", help="Output path")
    parser.add_argument("--heatmap", action="store_true", help="Also save heatmap")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pred = np.array(cv2.imread(args.pred, cv2.IMREAD_GRAYSCALE))
    gt = np.array(cv2.imread(args.gt, cv2.IMREAD_GRAYSCALE)) if args.gt and Path(args.gt).exists() else None

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    vis = visualize_prediction(image, pred, gt_mask=gt, output_path=args.output)
    print(f"Saved visualization to {args.output}")

    if args.heatmap:
        hm = create_heatmap(pred)
        hm_path = str(Path(args.output).with_stem(Path(args.output).stem + "_heatmap"))
        cv2.imwrite(hm_path, cv2.cvtColor(hm, cv2.COLOR_RGB2BGR))
        print(f"Saved heatmap to {hm_path}")


if __name__ == "__main__":
    main()

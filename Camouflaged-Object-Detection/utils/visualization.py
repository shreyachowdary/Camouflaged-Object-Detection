"""Visualization utilities for COD predictions."""

import numpy as np
from pathlib import Path


def visualize_prediction(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray = None,
    output_path: str = None,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Create visualization overlay of prediction on image.
    Optionally include ground truth for comparison.

    Args:
        image: RGB image (H, W, 3), values 0-255.
        pred_mask: Prediction mask (H, W), values 0-1 or 0-255.
        gt_mask: Optional ground truth mask.
        output_path: Path to save visualization.
        alpha: Overlay transparency.

    Returns:
        Visualization as numpy array (H, W, 3).
    """
    import cv2

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.max() <= 1:
        image = (image * 255).astype(np.uint8)

    pred = pred_mask.copy()
    if pred.max() <= 1:
        pred = (pred * 255).astype(np.uint8)
    pred = cv2.resize(pred, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    overlay = image.copy()
    overlay[pred > 127] = [0, 255, 0]
    vis = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)

    if gt_mask is not None:
        gt = gt_mask.copy()
        if gt.max() <= 1:
            gt = (gt * 255).astype(np.uint8)
        gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        overlay_gt = image.copy()
        overlay_gt[gt > 127] = [255, 0, 0]
        vis_gt = cv2.addWeighted(image, 1 - alpha, overlay_gt, alpha, 0)
        vis = np.hstack([vis, vis_gt])

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    return vis


def create_heatmap(pred_mask: np.ndarray, colormap: int = 2) -> np.ndarray:
    """Create heatmap from prediction mask. colormap: 2=JET."""
    import cv2
    pred = (pred_mask * 255).astype(np.uint8) if pred_mask.max() <= 1 else pred_mask.astype(np.uint8)
    heatmap = cv2.applyColorMap(pred, colormap)
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

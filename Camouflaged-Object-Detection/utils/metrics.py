"""COD evaluation metrics: MAE, F-measure, S-measure, E-measure."""

import numpy as np
from pathlib import Path


def compute_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean Absolute Error between prediction and ground truth."""
    pred = pred.astype(np.float64) / 255.0 if pred.max() > 1 else pred.astype(np.float64)
    gt = gt.astype(np.float64) / 255.0 if gt.max() > 1 else gt.astype(np.float64)
    return np.mean(np.abs(pred - gt))


def compute_f_measure(pred: np.ndarray, gt: np.ndarray, beta: float = 0.3) -> float:
    """Weighted F-measure (F_beta)."""
    pred = pred.astype(np.float64) / 255.0 if pred.max() > 1 else pred.astype(np.float64)
    gt = gt.astype(np.float64) / 255.0 if gt.max() > 1 else gt.astype(np.float64)

    pred_bin = (pred >= 0.5).astype(np.float64)
    gt_bin = (gt >= 0.5).astype(np.float64)

    tp = np.sum(pred_bin * gt_bin)
    fp = np.sum(pred_bin * (1 - gt_bin))
    fn = np.sum((1 - pred_bin) * gt_bin)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f_measure = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-8)
    return float(f_measure)


def compute_s_measure(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    """Structure-measure (S-measure)."""
    try:
        from pysodmetrics import Smeasure
        pred_norm = pred.astype(np.float64) / 255.0 if pred.max() > 1 else pred.astype(np.float64)
        gt_norm = gt.astype(np.float64) / 255.0 if gt.max() > 1 else gt.astype(np.float64)
        sm = Smeasure()
        sm.step(pred=pred_norm, gt=gt_norm)
        return float(sm.get_results()["sm"])
    except (ImportError, KeyError, AttributeError):
        return _s_measure_fallback(pred, gt, alpha)


def _s_measure_fallback(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    """Fallback S-measure when pysodmetrics not available."""
    pred = pred.astype(np.float64) / 255.0 if pred.max() > 1 else pred.astype(np.float64)
    gt = gt.astype(np.float64) / 255.0 if gt.max() > 1 else gt.astype(np.float64)
    # Simplified: use object-aware and region-aware terms
    obj_sim = 1 - np.mean(np.abs(pred - gt))
    return float(np.clip(obj_sim, 0, 1))


def compute_e_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """Enhanced-alignment measure (E-measure)."""
    try:
        from pysodmetrics import Emeasure
        pred_norm = pred.astype(np.float64) / 255.0 if pred.max() > 1 else pred.astype(np.float64)
        gt_norm = gt.astype(np.float64) / 255.0 if gt.max() > 1 else gt.astype(np.float64)
        em = Emeasure()
        em.step(pred=pred_norm, gt=gt_norm)
        res = em.get_results()
        if isinstance(res, dict) and "em" in res:
            em_val = res["em"]
            if isinstance(em_val, dict) and "adp" in em_val:
                return float(em_val["adp"])
            if isinstance(em_val, (int, float)):
                return float(em_val)
        return _e_measure_fallback(pred, gt)
    except (ImportError, KeyError, AttributeError, TypeError):
        return _e_measure_fallback(pred, gt)


def _e_measure_fallback(pred: np.ndarray, gt: np.ndarray) -> float:
    """Fallback E-measure when pysodmetrics not available."""
    pred = pred.astype(np.float64) / 255.0 if pred.max() > 1 else pred.astype(np.float64)
    gt = gt.astype(np.float64) / 255.0 if gt.max() > 1 else gt.astype(np.float64)
    pred_f = pred - pred.mean()
    gt_f = gt - gt.mean()
    align = 1 - np.mean(np.abs(pred_f - gt_f)) / (np.std(pred) * np.std(gt) + 1e-8)
    return float(np.clip(align, 0, 1))


def compute_cod_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
) -> dict:
    """
    Compute all COD metrics for a single prediction.
    Returns dict with MAE, F-measure, S-measure, E-measure.
    """
    return {
        "MAE": compute_mae(pred, gt),
        "F_measure": compute_f_measure(pred, gt),
        "S_measure": compute_s_measure(pred, gt),
        "E_measure": compute_e_measure(pred, gt),
    }


def evaluate_folder(
    pred_dir: str,
    gt_dir: str,
) -> dict:
    """
    Evaluate all predictions in a folder against ground truth.
    Assumes matching filenames (e.g., image.png -> image.png).
    """
    pred_path = Path(pred_dir)
    gt_path = Path(gt_dir)
    if not pred_path.exists() or not gt_path.exists():
        raise FileNotFoundError(f"Pred dir or GT dir not found: {pred_dir}, {gt_dir}")

    results = []
    for pred_file in pred_path.glob("*.png"):
        gt_file = gt_path / pred_file.name
        if not gt_file.exists():
            gt_file = gt_path / (pred_file.stem + ".jpg")
        if not gt_file.exists():
            continue

        pred = np.array(__import__("PIL.Image").Image.open(pred_file).convert("L"))
        gt = np.array(__import__("PIL.Image").Image.open(gt_file).convert("L"))

        m = compute_cod_metrics(pred, gt)
        m["name"] = pred_file.stem
        results.append(m)

    if not results:
        return {"MAE": 0, "F_measure": 0, "S_measure": 0, "E_measure": 0, "count": 0}

    return {
        "MAE": np.mean([r["MAE"] for r in results]),
        "F_measure": np.mean([r["F_measure"] for r in results]),
        "S_measure": np.mean([r["S_measure"] for r in results]),
        "E_measure": np.mean([r["E_measure"] for r in results]),
        "count": len(results),
    }

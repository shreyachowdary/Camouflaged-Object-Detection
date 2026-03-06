#!/usr/bin/env python
"""Evaluation script for COD metrics (MAE, F-measure, S-measure, E-measure)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.metrics import evaluate_folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", "-p", required=True, help="Directory of prediction masks")
    parser.add_argument("--gt-dir", "-g", required=True, help="Directory of ground truth masks")
    args = parser.parse_args()

    results = evaluate_folder(args.pred_dir, args.gt_dir)

    print("\n=== COD Evaluation Results ===")
    print(f"MAE:       {results['MAE']:.4f}")
    print(f"F-measure: {results['F_measure']:.4f}")
    print(f"S-measure: {results['S_measure']:.4f}")
    print(f"E-measure: {results['E_measure']:.4f}")
    print(f"Samples:   {results.get('count', 'N/A')}")
    print("==============================\n")


if __name__ == "__main__":
    main()

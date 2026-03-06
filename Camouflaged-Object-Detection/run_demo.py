#!/usr/bin/env python
"""
Quick demo: create sample data, train, infer, evaluate, visualize.
Run from project root: python run_demo.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list, desc: str) -> bool:
    print(f"\n{'='*60}\n{desc}\n{'='*60}")
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
    return r.returncode == 0


def main():
    print("Camouflaged Object Detection - Full Demo Pipeline")

    if not (ROOT / "datasets" / "sample" / "images" / "train").exists():
        run(["scripts/create_sample_data.py"], "1. Creating sample dataset")
    else:
        print("\nSample dataset already exists. Skipping creation.")

    run(
        ["train.py", "-c", "configs/sample_quick.yaml", "-d", "datasets/sample", "-o", "checkpoints/sample_exp"],
        "2. Training (5 epochs on sample data)",
    )

    run(
        ["inference_batch.py", "-m", "checkpoints/sample_exp/best.pth", "-i", "datasets/sample/images/test", "-o", "results/test_preds", "-c", "configs/sample_quick.yaml"],
        "3. Batch inference on test images",
    )

    run(
        ["evaluate.py", "-p", "results/test_preds", "-g", "datasets/sample/masks/test"],
        "4. Evaluation (MAE, F-measure, S-measure, E-measure)",
    )

    run(
        ["scripts/visualize_predictions.py", "-i", "datasets/sample/images/test/sample_020.png", "-p", "results/test_preds/sample_020.png", "-g", "datasets/sample/masks/test/sample_020.png", "-o", "results/vis_demo.png", "--heatmap"],
        "5. Visualization",
    )

    print("\n" + "=" * 60)
    print("Demo complete! Check results/ for outputs.")
    print("=" * 60)


if __name__ == "__main__":
    main()

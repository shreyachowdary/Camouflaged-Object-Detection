#!/usr/bin/env python
"""
Dataset preparation utility.
Creates symlinks or copies to organize dataset into standard structure.
Use when your dataset is arranged differently.
"""

import argparse
from pathlib import Path


def ensure_structure(base: Path) -> None:
    """Create standard directory structure if not exists."""
    for d in ["images/train", "images/test", "masks/train", "masks/test"]:
        (base / d).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", "-b", default="datasets", help="Base datasets directory")
    parser.add_argument("--dataset", "-d", required=True, help="Dataset name (e.g., COD10K, CAMO)")
    args = parser.parse_args()

    base = Path(args.base) / args.dataset
    ensure_structure(base)
    print(f"Created structure at {base}")
    print("  images/train, images/test")
    print("  masks/train, masks/test")
    print("\nPlace your images and masks in the appropriate folders.")


if __name__ == "__main__":
    main()

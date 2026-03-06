#!/usr/bin/env python
"""
Dataset conversion script for COD datasets.
Converts various dataset layouts to the standard structure:
  datasets/
    <DATASET>/
      images/
        train/
        test/
      masks/
        train/
        test/
"""

import argparse
import shutil
from pathlib import Path


def convert_cod10k(src: Path, dst: Path) -> None:
    """Convert COD10K structure. COD10K often has Train/Test with Img/GT subdirs."""
    for split in ["Train", "Test", "train", "test"]:
        split_dir = src / split
        if not split_dir.exists():
            continue
        img_src = None
        gt_src = None
        for candidate in [split_dir / "Image", split_dir / "Img", split_dir / "images"]:
            if candidate.exists():
                img_src = candidate
                break
        for candidate in [split_dir / "GT", split_dir / "Mask", split_dir / "masks"]:
            if candidate.exists():
                gt_src = candidate
                break
        if img_src is None or gt_src is None:
            continue
        split_name = "train" if "rain" in split.lower() else "test"
        (dst / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dst / "masks" / split_name).mkdir(parents=True, exist_ok=True)
        for f in img_src.iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                shutil.copy2(f, dst / "images" / split_name / f.name)
        for f in gt_src.iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                shutil.copy2(f, dst / "masks" / split_name / f.name)


def convert_camo(src: Path, dst: Path) -> None:
    """Convert CAMO structure."""
    for split in ["Train", "Test", "train", "test"]:
        split_dir = src / split
        if not split_dir.exists():
            continue
        img_src = None
        gt_src = None
        for c in [split_dir / "Image", split_dir / "images"]:
            if c.exists():
                img_src = c
                break
        for c in [split_dir / "GT", split_dir / "Mask", split_dir / "masks"]:
            if c.exists():
                gt_src = c
                break
        if img_src is None or gt_src is None:
            continue
        split_name = "train" if "rain" in split.lower() else "test"
        (dst / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dst / "masks" / split_name).mkdir(parents=True, exist_ok=True)
        for f in img_src.iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                shutil.copy2(f, dst / "images" / split_name / f.name)
        for f in gt_src.iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                shutil.copy2(f, dst / "masks" / split_name / f.name)


def convert_flat_to_standard(src: Path, dst: Path, images_sub: str = "images", masks_sub: str = "masks") -> None:
    """Convert flat structure (images/ and masks/ at same level) to standard."""
    img_src = src / images_sub
    gt_src = src / masks_sub
    if not img_src.exists() or not gt_src.exists():
        print(f"Source dirs not found: {img_src}, {gt_src}")
        return
    (dst / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dst / "masks" / "train").mkdir(parents=True, exist_ok=True)
    for f in img_src.iterdir():
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            shutil.copy2(f, dst / "images" / "train" / f.name)
    for f in gt_src.iterdir():
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            shutil.copy2(f, dst / "masks" / "train" / f.name)
    print(f"Converted to {dst}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Source dataset directory")
    parser.add_argument("--output", "-o", default=None, help="Output directory (default: datasets/<name>)")
    parser.add_argument("--dataset", "-d", choices=["cod10k", "camo", "chameleon", "flat"], default="flat",
                        help="Dataset type / structure")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"Input path not found: {src}")
        return

    dst = Path(args.output) if args.output else Path("datasets") / src.name
    dst.mkdir(parents=True, exist_ok=True)

    if args.dataset == "cod10k":
        convert_cod10k(src, dst)
    elif args.dataset == "camo":
        convert_camo(src, dst)
    elif args.dataset == "chameleon":
        convert_flat_to_standard(src, dst)
    else:
        convert_flat_to_standard(src, dst)

    print(f"Conversion complete. Output: {dst}")


if __name__ == "__main__":
    main()

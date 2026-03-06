#!/usr/bin/env python
"""Create sample dataset for testing the COD pipeline."""

import numpy as np
from pathlib import Path

try:
    import cv2
except ImportError:
    print("opencv-python required. Run: pip install opencv-python")
    exit(1)


def create_sample_dataset(output_dir: str = "datasets/sample", num_images: int = 24):
    """Create synthetic images with circular 'camouflaged' objects and masks."""
    base = Path(output_dir)
    img_dir = base / "images" / "train"
    mask_dir = base / "masks" / "train"
    img_test = base / "images" / "test"
    mask_test = base / "masks" / "test"

    for d in [img_dir, mask_dir, img_test, mask_test]:
        d.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    size = 256

    for i in range(num_images):
        # Background with subtle texture (camouflage-like)
        bg = np.random.randint(80, 120, (size, size, 3), dtype=np.uint8)
        bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 15).astype(np.uint8)

        # Add circular "object" with similar color (camouflaged)
        mask = np.zeros((size, size), dtype=np.uint8)
        cx, cy = np.random.randint(60, size - 60, 2)
        r = np.random.randint(25, 50)
        cv2.circle(mask, (cx, cy), r, 255, -1)

        # Slight color variation for object
        obj_color = bg[cy, cx] + np.random.randint(-15, 15, 3)
        obj_color = np.clip(obj_color, 0, 255).astype(np.uint8)
        for c in range(3):
            bg[:, :, c] = np.where(mask > 127, obj_color[c], bg[:, :, c])

        split = "train" if i < num_images - 4 else "test"
        if split == "train":
            img_path = img_dir / f"sample_{i:03d}.png"
            msk_path = mask_dir / f"sample_{i:03d}.png"
        else:
            img_path = img_test / f"sample_{i:03d}.png"
            msk_path = mask_test / f"sample_{i:03d}.png"

        cv2.imwrite(str(img_path), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(msk_path), mask)

    print(f"Created {num_images} samples in {output_dir}")
    print(f"  Train: {img_dir} ({len(list(img_dir.glob('*.png')))} images)")
    print(f"  Test:  {img_test} ({len(list(img_test.glob('*.png')))} images)")


if __name__ == "__main__":
    create_sample_dataset()

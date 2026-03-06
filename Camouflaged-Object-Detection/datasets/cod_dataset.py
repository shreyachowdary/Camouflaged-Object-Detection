"""Dataset class for COD (Camouflaged Object Detection) datasets."""

import os
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset


class CODDataset(Dataset):
    """
    Dataset for Camouflaged Object Detection.
    Supports COD10K, CAMO, CHAMELEON and similar structures.
    """

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        input_size: tuple = (352, 352),
        augment: bool = False,
        image_extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp"),
    ):
        """
        Args:
            images_dir: Path to directory containing images.
            masks_dir: Path to directory containing ground truth masks.
            input_size: (H, W) for resizing.
            augment: Whether to apply data augmentation.
            image_extensions: Valid image file extensions.
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.input_size = input_size
        self.augment = augment
        self.image_extensions = image_extensions

        self.samples = self._collect_samples()

    def _collect_samples(self) -> list:
        """Collect (image_path, mask_path) pairs."""
        samples = []
        if not self.images_dir.exists():
            return samples

        for img_path in self.images_dir.iterdir():
            if img_path.suffix.lower() not in self.image_extensions:
                continue
            mask_name = img_path.stem + ".png"
            mask_path = self.masks_dir / mask_name
            if not mask_path.exists():
                mask_path = self.masks_dir / (img_path.stem + ".jpg")
            if mask_path.exists():
                samples.append((str(img_path), str(mask_path)))

        return sorted(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        img_path, mask_path = self.samples[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        mask = (mask > 127).astype(np.float32)

        image = cv2.resize(image, (self.input_size[1], self.input_size[0]))
        mask = cv2.resize(
            mask, (self.input_size[1], self.input_size[0]),
            interpolation=cv2.INTER_NEAREST
        )

        if self.augment:
            image, mask = self._augment(image, mask)

        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        image = image.transpose(2, 0, 1)

        mask = mask[np.newaxis, ...]

        return {
            "image": np.ascontiguousarray(image.astype(np.float32)),
            "mask": np.ascontiguousarray(mask.astype(np.float32)),
            "path": img_path,
        }

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> tuple:
        """Simple augmentation: horizontal flip."""
        import random
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()
        return image, mask

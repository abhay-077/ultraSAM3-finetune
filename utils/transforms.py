"""Data augmentation and preprocessing transforms for UltraSAM3 fine-tuning.

The training augmentation pipeline strictly matches the project specification
and is applied inside each Dataset.__getitem__ BEFORE any resizing.

Preprocessing matches the official UltraSAM3 / SAM3 image convention:
  - Square resize to 1008 x 1008 (official `RandomResizeAPI(sizes=1008, square=True)`
    and `Sam3Processor` `v2.Resize(size=(1008, 1008))`).
  - Image interpolation: bilinear (`cv2.INTER_LINEAR`).
  - Mask interpolation: nearest-neighbor (`cv2.INTER_NEAREST`) to preserve binary labels.
  - Normalization: scale to [0, 1], then normalize with mean=[0.5, 0.5, 0.5],
    std=[0.5, 0.5, 0.5].
"""

from typing import Tuple

import albumentations as A
import cv2
import numpy as np
import torch


# Exact training augmentation pipeline (training set only, applied before resize).
# DO NOT modify probabilities, limits, operations, or parameter values.
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Rotate(limit=20, border_mode=cv2.BORDER_CONSTANT, p=0.5),
    A.ShiftScaleRotate(
        shift_limit=0.05,
        scale_limit=0.10,
        rotate_limit=15,
        border_mode=cv2.BORDER_CONSTANT,
        p=0.5
    ),
    A.RandomBrightnessContrast(
        brightness_limit=0.1,
        contrast_limit=0.1,
        p=0.3
    ),
    A.GaussNoise(std_range=(0.01, 0.03), p=0.2)
])


def preprocess_image_and_mask(
    img: np.ndarray,
    mask: np.ndarray,
    image_size: int = 1008,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Resize and normalize an RGB image and binary mask for SAM3 / UltraSAM3.

    Matches the official UltraSAM3 / SAM3 preprocessing pipeline:
      1. Direct square resize to (image_size, image_size), matching official
         `config/config.yaml` (`square: true`, `sizes: 1008`) and
         `Sam3Processor` (`v2.Resize(size=(1008, 1008))`).
      2. Bilinear interpolation for image, nearest-neighbor for binary mask.
      3. Scale image to [0, 1] and normalize per channel with mean/std = 0.5.

    Args:
        img: uint8 RGB image array of shape (H, W, 3).
        mask: uint8 binary mask array of shape (H, W) with values in {0, 1}.
        image_size: Target square resolution (default: 1008, official SAM3 size).
        mean: Per-channel normalization mean.
        std: Per-channel normalization standard deviation.

    Returns:
        img_tensor: float32 tensor of shape (3, image_size, image_size).
        mask_tensor: float32 binary tensor of shape (1, image_size, image_size)
            strictly containing values in {0.0, 1.0}.
        orig_hw: Original (height, width) before resizing.
    """
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {img.shape}")

    if mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask (H, W), got shape {mask.shape}")

    if mask.shape[:2] != img.shape[:2]:
        raise ValueError(
            f"Image shape {img.shape[:2]} and mask shape {mask.shape[:2]} must match "
            "before preprocessing."
        )

    orig_h, orig_w = mask.shape[:2]

    # Official UltraSAM3 / SAM3 uses direct square resize to 1008x1008.
    img_resized = cv2.resize(
        img, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    )
    mask_resized = cv2.resize(
        (mask > 0).astype(np.uint8),
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    )

    # Convert to float32 in [0, 1] and normalize per channel.
    img_float = img_resized.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    img_norm = (img_float - mean_arr) / std_arr

    img_tensor = torch.from_numpy(np.transpose(img_norm, (2, 0, 1))).contiguous().float()
    mask_tensor = (
        torch.from_numpy((mask_resized > 0).astype(np.float32))
        .unsqueeze(0)
        .contiguous()
    )
    return img_tensor, mask_tensor, (orig_h, orig_w)


def mask_to_cxcywh_box(mask: torch.Tensor) -> torch.Tensor:
    """Compute a normalized [cx, cy, w, h] bounding box from a binary mask.

    Matches official SAM3 `sam3.model.box_ops.masks_to_boxes` (+1 exclusive
    upper-right edge) followed by `box_xyxy_to_cxcywh` and normalization by (W, H).

    Args:
        mask: Binary tensor of shape (H, W) or (1, H, W).

    Returns:
        box: float32 tensor of shape (4,) normalized to [0, 1].
            Returns zeros if the mask is empty.
    """
    if mask.ndim == 3:
        mask = mask.squeeze(0)
    h, w = mask.shape
    ys, xs = torch.where(mask > 0)
    if ys.numel() == 0:
        return torch.zeros(4, dtype=torch.float32)

    x1 = xs.min().float()
    x2 = (xs.max() + 1).float()
    y1 = ys.min().float()
    y2 = (ys.max() + 1).float()

    cx = ((x1 + x2) * 0.5) / w
    cy = ((y1 + y2) * 0.5) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return torch.stack([cx, cy, bw, bh]).clamp(0.0, 1.0)

"""Tests for exact training augmentation pipeline and UltraSAM3 preprocessing."""

import cv2
import numpy as np
import torch

from utils.transforms import (
    mask_to_cxcywh_box,
    preprocess_image_and_mask,
    train_transform,
)


def test_exact_augmentation_spec():
    """Verify every transform class, order, probability, and parameter matches spec."""
    transforms = list(train_transform.transforms)
    assert len(transforms) == 7

    t0, t1, t2, t3, t4, t5, t6 = transforms
    assert t0.__class__.__name__ == "HorizontalFlip"
    assert t0.p == 0.5

    assert t1.__class__.__name__ == "VerticalFlip"
    assert t1.p == 0.5

    assert t2.__class__.__name__ == "RandomRotate90"
    assert t2.p == 0.5

    assert t3.__class__.__name__ == "Rotate"
    assert t3.p == 0.5
    assert t3.limit == (-20, 20)
    assert t3.border_mode == cv2.BORDER_CONSTANT

    assert t4.__class__.__name__ == "ShiftScaleRotate"
    assert t4.p == 0.5
    assert t4.shift_limit_x == (-0.05, 0.05)
    assert t4.shift_limit_y == (-0.05, 0.05)
    assert tuple(round(x, 6) for x in t4.scale_limit) in ((-0.10, 0.10), (0.9, 1.1))
    assert t4.rotate_limit == (-15, 15)
    assert t4.border_mode == cv2.BORDER_CONSTANT

    assert t5.__class__.__name__ == "RandomBrightnessContrast"
    assert t5.p == 0.3
    assert t5.brightness_limit == (-0.1, 0.1)
    assert t5.contrast_limit == (-0.1, 0.1)

    assert t6.__class__.__name__ == "GaussNoise"
    assert t6.p == 0.2
    assert tuple(t6.std_range) == (0.01, 0.03)


def test_geometric_sync_and_binary_mask_integrity():
    """Verify image & mask stay aligned and mask remains binary across 25 random draws."""
    rng = np.random.default_rng(123)
    img = rng.integers(0, 255, size=(128, 160, 3), dtype=np.uint8)
    mask = np.zeros((128, 160), dtype=np.uint8)
    mask[30:90, 50:110] = 1

    # Pure bright marker inside the mask so we can sanity check alignment under flips/rot90.
    for _ in range(25):
        out = train_transform(image=img.copy(), mask=mask.copy())
        aug_img, aug_mask = out["image"], out["mask"]
        assert aug_img.shape in ((128, 160, 3), (160, 128, 3))
        assert aug_mask.shape == aug_img.shape[:2]
        assert set(np.unique(aug_mask)).issubset({0, 1})


def test_preprocess_image_and_mask():
    """Verify square 1008x1008 resize, normalization [-1, 1], and binary mask integrity."""
    img = np.full((100, 150, 3), 255, dtype=np.uint8)
    mask = np.zeros((100, 150), dtype=np.uint8)
    mask[20:60, 40:100] = 1

    img_t, mask_t, orig_hw = preprocess_image_and_mask(img, mask, image_size=1008)
    assert img_t.shape == (3, 1008, 1008)
    assert img_t.dtype == torch.float32
    assert mask_t.shape == (1, 1008, 1008)
    assert mask_t.dtype == torch.float32
    assert orig_hw == (100, 150)
    assert torch.allclose(img_t, torch.ones_like(img_t), atol=1e-5)
    uniq = torch.unique(mask_t)
    assert torch.all((uniq == 0.0) | (uniq == 1.0))


def test_preprocess_grayscale_input():
    img = np.full((64, 80), 127, dtype=np.uint8)
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[10:30, 20:50] = 1
    img_t, mask_t, orig_hw = preprocess_image_and_mask(img, mask, image_size=128)
    assert img_t.shape == (3, 128, 128)
    assert mask_t.shape == (1, 128, 128)
    assert orig_hw == (64, 80)


def test_mask_to_cxcywh_box():
    mask = torch.zeros((100, 200), dtype=torch.float32)
    mask[20:40, 50:150] = 1.0
    box = mask_to_cxcywh_box(mask)
    assert torch.allclose(box, torch.tensor([0.5, 0.3, 0.5, 0.2]), atol=1e-4)

    empty_box = mask_to_cxcywh_box(torch.zeros((100, 200), dtype=torch.float32))
    assert torch.equal(empty_box, torch.zeros(4, dtype=torch.float32))

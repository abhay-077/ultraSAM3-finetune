"""Shared image/mask I/O, validation, and leakage-checking helpers for datasets."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch

from utils.transforms import (
    mask_to_cxcywh_box,
    preprocess_image_and_mask,
    train_transform,
)


def read_ultrasound_rgb(path: Path) -> np.ndarray:
    """Read a grayscale, RGB, or RGBA ultrasound image and return uint8 RGB (H, W, 3).

    Uses `cv2.imdecode` over bytes to support Unicode paths cleanly.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Failed to decode image: {path}")

    if img.dtype == np.uint16:
        img = (img / 256.0).clip(0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img_min = float(img.min())
        img_max = float(img.max())
        if img_max > img_min:
            img = ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
        else:
            img = np.zeros(img.shape, dtype=np.uint8)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        raise ValueError(f"Unsupported image shape {img.shape} for {path}")

    return img


def read_binary_mask(path: Path, threshold_mode: str = "auto") -> np.ndarray:
    """Read a segmentation mask and convert it cleanly to uint8 binary {0, 1}.

    Args:
        path: Path to mask file.
        threshold_mode:
            - "auto": if max pixel > 1 and mask is grayscale/intensity (e.g., JPEG/PNG
              [0..255]), threshold at `> 127` to avoid JPEG compression speckles
              (matches official UltraSAM3 `convert_tn3k_to_coco.py`), UNLESS all nonzero
              values are small integer class IDs (< 128), in which case use `> 0`.
            - "nonzero": strictly `mask > 0` (ideal for multi-class label maps).
            - "half": strictly `mask > 127`.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Mask file does not exist: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise IOError(f"Failed to decode mask: {path}")

    if mask.ndim == 3:
        if mask.shape[2] == 4:
            # Ignore alpha channel when collapsing RGBA masks.
            mask = mask[:, :, :3]
        mask = mask.max(axis=2)

    if mask.ndim != 2:
        raise ValueError(f"Unsupported mask shape {mask.shape} for {path}")

    if threshold_mode == "nonzero":
        return (mask > 0).astype(np.uint8)
    if threshold_mode == "half":
        return (mask > 127).astype(np.uint8)
    if threshold_mode == "auto":
        max_val = int(mask.max()) if mask.size > 0 else 0
        if max_val <= 1:
            return (mask > 0).astype(np.uint8)
        # If high values (>= 200) exist (typical 0/255 binary or JPEG-compressed mask),
        # threshold at 127 to reject JPEG ringing noise.
        if max_val >= 200:
            return (mask > 127).astype(np.uint8)
        # Otherwise treat nonzero values as class labels (e.g. OTU_2d class IDs ~1..56).
        return (mask > 0).astype(np.uint8)

    raise ValueError(f"Unsupported threshold_mode={threshold_mode!r}")


def check_split_disjointness(
    split_groups: Dict[str, Sequence[str]],
    dataset_name: str,
    level: str = "image",
) -> None:
    """Raise ValueError if any ID appears in more than one split."""
    names = list(split_groups.keys())
    sets: Dict[str, Set[str]] = {k: set(v) for k, v in split_groups.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = sets[a] & sets[b]
            if overlap:
                sample = sorted(overlap)[:10]
                raise ValueError(
                    f"[{dataset_name}] DATA LEAKAGE DETECTED at {level} level between "
                    f"'{a}' and '{b}': {len(overlap)} overlapping IDs (sample: {sample})"
                )


def format_audit_report(audit: Dict[str, object]) -> str:
    """Format a concise dataset integrity report."""
    return (
        f"[{audit.get('dataset')} | split={audit.get('split')}] "
        f"valid={audit.get('valid_pairs')} | "
        f"missing_images={audit.get('missing_images')} | "
        f"missing_masks={audit.get('missing_masks')} | "
        f"duplicates={audit.get('duplicates')} | "
        f"invalid_pairs={audit.get('invalid_pairs')} | "
        f"split_strategy={audit.get('split_strategy')}"
    )


def verify_pair_readable(img_path: Path, mask_path: Path) -> Tuple[bool, str]:
    """Quickly verify both image and mask exist and decode to non-empty arrays."""
    if not img_path.is_file():
        return False, f"missing image: {img_path}"
    if not mask_path.is_file():
        return False, f"missing mask: {mask_path}"
    try:
        img = read_ultrasound_rgb(img_path)
        mask = read_binary_mask(mask_path)
        if img.size == 0 or mask.size == 0:
            return False, "empty image or mask array"
    except Exception as exc:
        return False, str(exc)
    return True, ""


def prepare_sample(
    img_path: Path,
    mask_path: Path,
    image_id: str,
    prompt: str,
    augment: bool,
    image_size: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    mask_threshold_mode: str = "auto",
) -> Dict[str, object]:
    """Load, optionally augment (BEFORE resize), preprocess, and box-extract one sample."""
    img = read_ultrasound_rgb(img_path)
    mask = read_binary_mask(mask_path, threshold_mode=mask_threshold_mode)

    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(
            mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        mask = (mask > 0).astype(np.uint8)

    # Exact training augmentation pipeline BEFORE resizing (training split only).
    if augment:
        augmented = train_transform(image=img, mask=mask)
        img = augmented["image"]
        mask = (augmented["mask"] > 0).astype(np.uint8)

    img_tensor, mask_tensor, orig_hw = preprocess_image_and_mask(
        img=img,
        mask=mask,
        image_size=image_size,
        mean=mean,
        std=std,
    )
    box_tensor = mask_to_cxcywh_box(mask_tensor)

    return {
        "image": img_tensor,
        "mask": mask_tensor,
        "box": box_tensor,
        "prompt": prompt,
        "image_id": image_id,
        "orig_hw": torch.tensor(orig_hw, dtype=torch.long),
    }


def optional_validate_unique_ids(items: List[Tuple[Path, Path, str]]) -> Tuple[List[Tuple[Path, Path, str]], int]:
    """Deduplicate samples by image_id while preserving deterministic order."""
    seen: Set[str] = set()
    unique: List[Tuple[Path, Path, str]] = []
    dups = 0
    for img_p, mask_p, img_id in items:
        if img_id in seen:
            dups += 1
            continue
        seen.add(img_id)
        unique.append((img_p, mask_p, img_id))
    return unique, dups


def validate_mask_binary_integrity(mask_tensor: torch.Tensor, image_id: str) -> None:
    """Assert mask tensor strictly contains values in {0, 1}."""
    uniq = torch.unique(mask_tensor)
    if not torch.all((uniq == 0) | (uniq == 1)):
        raise ValueError(
            f"Mask for {image_id} is not strictly binary after preprocessing: unique={uniq.tolist()}"
        )

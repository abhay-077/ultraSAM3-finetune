"""TN3K (Thyroid Nodule Ultrasound) dataset loader for UltraSAM3 fine-tuning.

Official prompt concept: "thyroid nodule" (matches UltraSAM3 `convert_tn3k_to_coco.py`).

Supported official directory layout (TN3K release):
    TN3K/
    ├── trainval-image/   # Official training + validation ultrasound images
    ├── trainval-mask/    # Corresponding ground-truth nodule masks
    ├── test-image/       # Official held-out test ultrasound images
    └── test-mask/        # Corresponding ground-truth test masks

Split notes:
  - Official UltraSAM3 `convert_tn3k_to_coco.py` merged `trainval-*` and `test-*`
    and applied a random 80/20 split.
  - To avoid touching the official held-out test set for training or model selection,
    this loader **preserves the official TN3K `test-image/` + `test-mask/` split**
    strictly as `test`, and deterministically splits `trainval-*` into `train` and `val`
    (`val_ratio=0.15`, `seed=42`). Zero image overlap is verified across all splits.
  - TN3K masks are grayscale [0..255] (often JPEG-encoded), so `threshold_mode="auto"`
    thresholds at `> 127` (matching official `convert_tn3k_to_coco.py`).
"""

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from torch.utils.data import Dataset

from datasets.common import (
    check_split_disjointness,
    format_audit_report,
    prepare_sample,
    verify_pair_readable,
)


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
PROMPT_CONCEPT = "thyroid nodule"


def _find_mask_path(mask_dir: Path, img_path: Path) -> Optional[Path]:
    stem = img_path.stem
    for ext in (img_path.suffix, ".jpg", ".JPG", ".png", ".PNG", ".bmp"):
        cand = mask_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _collect_pairs(
    img_dir: Path,
    mask_dir: Path,
    verify_files: bool = False,
) -> Tuple[List[Tuple[Path, Path, str]], int, int, int]:
    if not img_dir.is_dir():
        raise FileNotFoundError(f"TN3K image directory not found: {img_dir}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"TN3K mask directory not found: {mask_dir}")

    pairs: List[Tuple[Path, Path, str]] = []
    seen: Set[str] = set()
    missing_masks = 0
    duplicates = 0
    invalid_pairs = 0

    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        stem = img_path.stem
        if stem in seen:
            duplicates += 1
            continue
        mask_path = _find_mask_path(mask_dir, img_path)
        if mask_path is None:
            missing_masks += 1
            continue
        if verify_files:
            ok, _ = verify_pair_readable(img_path, mask_path)
            if not ok:
                invalid_pairs += 1
                continue
        seen.add(stem)
        pairs.append((img_path, mask_path, stem))
    return pairs, missing_masks, duplicates, invalid_pairs


class TN3KDataset(Dataset):
    """PyTorch Dataset for TN3K thyroid nodule segmentation."""

    prompt: str = PROMPT_CONCEPT

    def __init__(
        self,
        root: str,
        split: str = "train",
        augment: bool = False,
        image_size: int = 1008,
        mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        val_ratio: float = 0.15,
        seed: int = 42,
        verify_files: bool = False,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")

        self.root = Path(root)
        self.split = split
        # Augmentation is strictly restricted to the training split.
        self.augment = bool(augment) and (split == "train")
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self.verify_files = verify_files

        self.samples, self.audit = self._build_split(
            split=split, val_ratio=val_ratio, seed=seed
        )

        if verbose:
            print(format_audit_report(self.audit))

        if not self.samples:
            raise ValueError(f"No TN3K samples found for split='{split}' in {self.root}")

    def _build_split(
        self, split: str, val_ratio: float, seed: int
    ) -> Tuple[List[Tuple[Path, Path, str]], Dict[str, object]]:
        trainval_pairs, tv_mm, tv_dup, tv_inv = _collect_pairs(
            self.root / "trainval-image",
            self.root / "trainval-mask",
            verify_files=self.verify_files,
        )
        test_pairs, te_mm, te_dup, te_inv = _collect_pairs(
            self.root / "test-image",
            self.root / "test-mask",
            verify_files=self.verify_files,
        )
        if not trainval_pairs:
            raise FileNotFoundError(
                f"No image/mask pairs found in {self.root / 'trainval-image'}"
            )
        if not test_pairs:
            raise FileNotFoundError(
                f"No image/mask pairs found in {self.root / 'test-image'}"
            )

        # Deterministic split of official trainval into train and val; preserve official test.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(trainval_pairs))
        n_val = max(1, int(round(len(trainval_pairs) * val_ratio)))
        split_map = {
            "train": [trainval_pairs[i] for i in sorted(perm[n_val:].tolist())],
            "val": [trainval_pairs[i] for i in sorted(perm[:n_val].tolist())],
            "test": test_pairs,
        }
        check_split_disjointness(
            {k: [s[2] for s in v] for k, v in split_map.items()},
            "TN3K",
            level="image",
        )

        chosen = split_map[split]
        audit = {
            "dataset": "TN3K",
            "split": split,
            "valid_pairs": len(chosen),
            "missing_images": 0,
            "missing_masks": tv_mm + te_mm,
            "duplicates": tv_dup + te_dup,
            "invalid_pairs": tv_inv + te_inv,
            "split_strategy": f"official_test_preserved(trainval->train/val val_ratio={val_ratio:.2f}, seed={seed})",
            "leakage_check": "image-level passed (no patient IDs in TN3K)",
        }
        return chosen, audit

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        img_path, mask_path, image_id = self.samples[idx]
        return prepare_sample(
            img_path=img_path,
            mask_path=mask_path,
            image_id=image_id,
            prompt=self.prompt,
            augment=self.augment,
            image_size=self.image_size,
            mean=self.mean,
            std=self.std,
            mask_threshold_mode="auto",
        )

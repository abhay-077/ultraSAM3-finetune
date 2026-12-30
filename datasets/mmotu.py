"""MMOTU / OTU_2d (Ovarian Tumor Ultrasound) dataset loader for UltraSAM3 fine-tuning.

STRICTLY uses `OTU_2d` (NOT `OTU_3d`). Raises an error if pointed at `OTU_3d`.
Official prompt concept: "ovarian tumor" (matches UltraSAM3 `convert_otu_to_coco.py`).

Supported official directory layout (MMOTU OTU_2d):
    OTU_2d/
    ├── images/          # e.g., 1.JPG, 2.JPG, ...
    ├── annotations/     # e.g., 1.PNG (multi-class) and/or 1_binary.PNG (binary tumor mask)
    ├── train_cls.txt    # Official training list ("<filename> <class_id>")
    └── val_cls.txt      # Official validation list ("<filename> <class_id>")

Split notes:
  - MMOTU `OTU_2d` does not provide patient identifiers in its official release.
  - When `train_cls.txt` and `val_cls.txt` exist (official release):
      * `use_official_val_as_test=True` (default): `val_cls.txt` is held out strictly
        as `test` (never used for training or model selection). `train_cls.txt` is
        deterministically split into `train` and `val` (`val_ratio=0.15`).
      * `use_official_val_as_test=False`: `train_cls.txt` is `train`, and
        `val_cls.txt` is used for `val`/`test` (not recommended for unbiased test reporting).
  - Note: Official UltraSAM3 `convert_otu_to_coco.py` used an 80/20 random split across
    `OTU_2d/images`. Preserving the official `train_cls.txt` / `val_cls.txt` split avoids
    contaminating the official held-out evaluation list.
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
PROMPT_CONCEPT = "ovarian tumor"


def _resolve_otu2d_root(root: Path) -> Path:
    """Resolve strictly to OTU_2d and refuse OTU_3d."""
    if "otu_3d" in root.name.lower() or "otu_3d" in str(root).lower().split("/"):
        raise ValueError(
            f"MMOTU loader strictly requires OTU_2d, NOT OTU_3d. Got path: {root}"
        )

    if (root / "images").is_dir() and (root / "annotations").is_dir():
        return root
    otu2d = root / "OTU_2d"
    if (otu2d / "images").is_dir() and (otu2d / "annotations").is_dir():
        return otu2d
    raise FileNotFoundError(
        f"Expected OTU_2d directory with 'images/' and 'annotations/' under {root} "
        f"(or {otu2d}). Do not pass OTU_3d."
    )


def _find_image_path(img_dir: Path, token: str) -> Optional[Path]:
    direct = img_dir / token
    if direct.is_file():
        return direct
    stem = Path(token).stem
    for ext in IMAGE_EXTENSIONS + tuple(e.upper() for e in IMAGE_EXTENSIONS):
        cand = img_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _find_mask_path(ann_dir: Path, img_path: Path) -> Optional[Path]:
    """Resolve binary or semantic tumor annotation mask inside OTU_2d/annotations/.

    Checks explicit binary masks (`<stem>_binary.PNG/.png`) first, then falls back
    to standard OTU_2d semantic label maps (`<stem>.PNG/.png`).
    """
    stem = img_path.stem
    for name in (
        f"{stem}_binary.PNG",
        f"{stem}_binary.png",
        f"{stem}.PNG",
        f"{stem}.png",
        f"{stem}_mask.png",
        f"{stem}_mask.PNG",
        f"{stem}.jpg",
        f"{stem}.JPG",
    ):
        cand = ann_dir / name
        if cand.is_file():
            return cand
    return None


def _read_split_list(list_path: Path) -> List[str]:
    entries: List[str] = []
    with list_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(line.split()[0])
    return entries


class MMOTUDataset(Dataset):
    """PyTorch Dataset for MMOTU (OTU_2d) ovarian tumor segmentation."""

    prompt: str = PROMPT_CONCEPT

    def __init__(
        self,
        root: str,
        split: str = "train",
        augment: bool = False,
        image_size: int = 1008,
        mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        use_official_val_as_test: bool = True,
        val_ratio: float = 0.15,
        seed: int = 42,
        verify_files: bool = False,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")

        self.root = _resolve_otu2d_root(Path(root))
        self.split = split
        # Augmentation is strictly restricted to the training split.
        self.augment = bool(augment) and (split == "train")
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self.verify_files = verify_files

        self.img_dir = self.root / "images"
        self.ann_dir = self.root / "annotations"

        self.samples, self.audit = self._build_split(
            split=split,
            use_official_val_as_test=use_official_val_as_test,
            val_ratio=val_ratio,
            seed=seed,
        )

        if verbose:
            print(format_audit_report(self.audit))

        if not self.samples:
            raise ValueError(f"No MMOTU (OTU_2d) samples found for split='{split}' in {self.root}")

    def _find_list_file(self, candidates: Tuple[str, ...]) -> Optional[Path]:
        for name in candidates:
            path = self.root / name
            if path.is_file():
                return path
        return None

    def _resolve_tokens(
        self, tokens: List[str]
    ) -> Tuple[List[Tuple[Path, Path, str]], int, int, int, int]:
        samples: List[Tuple[Path, Path, str]] = []
        seen: Set[str] = set()
        missing_images = 0
        missing_masks = 0
        duplicates = 0
        invalid_pairs = 0

        for token in tokens:
            img_path = _find_image_path(self.img_dir, token)
            if img_path is None:
                missing_images += 1
                continue
            stem = img_path.stem
            if stem in seen:
                duplicates += 1
                continue
            mask_path = _find_mask_path(self.ann_dir, img_path)
            if mask_path is None:
                missing_masks += 1
                continue
            if self.verify_files:
                ok, _ = verify_pair_readable(img_path, mask_path)
                if not ok:
                    invalid_pairs += 1
                    continue
            seen.add(stem)
            samples.append((img_path, mask_path, stem))
        return samples, missing_images, missing_masks, duplicates, invalid_pairs

    def _build_split(
        self,
        split: str,
        use_official_val_as_test: bool,
        val_ratio: float,
        seed: int,
    ) -> Tuple[List[Tuple[Path, Path, str]], Dict[str, object]]:
        train_file = self._find_list_file(("train_cls.txt", "train.txt"))
        val_file = self._find_list_file(("val_cls.txt", "val.txt", "test.txt"))

        if train_file is not None and val_file is not None:
            train_tokens = _read_split_list(train_file)
            val_tokens = _read_split_list(val_file)

            train_samples, tr_mi, tr_mm, tr_dup, tr_inv = self._resolve_tokens(train_tokens)
            val_samples, va_mi, va_mm, va_dup, va_inv = self._resolve_tokens(val_tokens)

            check_split_disjointness(
                {
                    "official_train": [s[2] for s in train_samples],
                    "official_val": [s[2] for s in val_samples],
                },
                "MMOTU_OTU2d",
                level="image",
            )

            missing_images = tr_mi + va_mi
            missing_masks = tr_mm + va_mm
            duplicates = tr_dup + va_dup
            invalid_pairs = tr_inv + va_inv

            if not use_official_val_as_test:
                chosen = train_samples if split == "train" else val_samples
                strategy = f"official_list({train_file.name}/{val_file.name}, val_used_as_val_and_test)"
            else:
                # Hold out official val_cls.txt strictly as test; split train_cls.txt into train/val.
                rng = np.random.default_rng(seed)
                perm = rng.permutation(len(train_samples))
                n_val = max(1, int(round(len(train_samples) * val_ratio)))
                split_map = {
                    "train": [train_samples[i] for i in sorted(perm[n_val:].tolist())],
                    "val": [train_samples[i] for i in sorted(perm[:n_val].tolist())],
                    "test": val_samples,
                }
                check_split_disjointness(
                    {k: [s[2] for s in v] for k, v in split_map.items()},
                    "MMOTU_OTU2d",
                    level="image",
                )
                chosen = split_map[split]
                strategy = f"official_list({val_file.name}->test, {train_file.name}->train/val val_ratio={val_ratio:.2f}, seed={seed})"

            audit = {
                "dataset": "MMOTU_OTU2d",
                "split": split,
                "valid_pairs": len(chosen),
                "missing_images": missing_images,
                "missing_masks": missing_masks,
                "duplicates": duplicates,
                "invalid_pairs": invalid_pairs,
                "split_strategy": strategy,
                "leakage_check": "image-level passed (no patient IDs in OTU_2d)",
            }
            return chosen, audit

        # Fallback when split list files are absent: deterministic image-level 70/15/15 split.
        all_imgs = sorted(
            p for p in self.img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not all_imgs:
            raise FileNotFoundError(f"No images found in {self.img_dir}")

        all_samples, mi, mm, dup, inv = self._resolve_tokens([p.name for p in all_imgs])
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(all_samples))
        n_total = len(all_samples)
        n_train = int(round(n_total * 0.70))
        n_val = int(round(n_total * val_ratio))

        split_map = {
            "train": [all_samples[i] for i in sorted(perm[:n_train].tolist())],
            "val": [all_samples[i] for i in sorted(perm[n_train : n_train + n_val].tolist())],
            "test": [all_samples[i] for i in sorted(perm[n_train + n_val :].tolist())],
        }
        check_split_disjointness(
            {k: [s[2] for s in v] for k, v in split_map.items()},
            "MMOTU_OTU2d",
            level="image",
        )
        chosen = split_map[split]
        audit = {
            "dataset": "MMOTU_OTU2d",
            "split": split,
            "valid_pairs": len(chosen),
            "missing_images": mi,
            "missing_masks": mm,
            "duplicates": dup,
            "invalid_pairs": inv,
            "split_strategy": f"fallback_random_split(0.70/{val_ratio:.2f}/{0.30-val_ratio:.2f}, seed={seed})",
            "leakage_check": "image-level passed (no patient IDs in OTU_2d)",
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

"""BUS-BRA (Breast Ultrasound) dataset loader for UltraSAM3 fine-tuning.

Official prompt concept: "breast lesion" (matches UltraSAM3 `convert_bus_bra_to_coco.py`).

Supported official directory layout (Zenodo BUS-BRA release):
    BUS-BRA/
    ├── Images/          # e.g., bus_0001-l.png
    ├── Masks/           # e.g., mask_0001-l.png (or matching image filename)
    ├── bus_data.csv     # Official metadata CSV with ID and Case (patient ID)
    ├── 5-fold-cv.csv    # Optional official 5-fold CV split
    └── 10-fold-cv.csv   # Optional official 10-fold CV split

Leakage prevention:
  - Note: Official UltraSAM3 `convert_bus_bra_to_coco.py` used an image-level
    80/20 split, which can place left/right views of the same patient (`Case`)
    in both train and test.
  - This loader uses **patient-level grouping by `Case` from `bus_data.csv`**
    (or by `bus_XXXX` prefix if `bus_data.csv` is absent) and explicitly verifies
    zero patient and image overlap across train / val / test.
"""

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from datasets.common import (
    check_split_disjointness,
    format_audit_report,
    prepare_sample,
    verify_pair_readable,
)


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
PROMPT_CONCEPT = "breast lesion"


def _find_subdir(root: Path, candidates: Tuple[str, ...]) -> Path:
    for name in candidates:
        path = root / name
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Could not find any of {candidates} inside BUS-BRA root: {root}"
    )


def _find_mask_path(mask_dir: Path, img_path: Path) -> Optional[Path]:
    """Resolve mask file corresponding to a BUS-BRA image."""
    stem = img_path.stem
    candidate_stems = [stem]
    if stem.startswith("bus_"):
        candidate_stems.insert(0, "mask_" + stem[len("bus_"):])

    for cand in candidate_stems:
        for ext in (img_path.suffix, ".png", ".PNG", ".jpg", ".JPG", ".bmp"):
            path = mask_dir / f"{cand}{ext}"
            if path.is_file():
                return path
    return None


def _extract_case_id(image_id: str) -> str:
    """Infer patient/case ID from BUS-BRA naming (e.g., bus_0001-l -> bus_0001)."""
    return image_id.rsplit("-", 1)[0] if "-" in image_id else image_id


class BUSBRADataset(Dataset):
    """PyTorch Dataset for BUS-BRA breast lesion segmentation."""

    prompt: str = PROMPT_CONCEPT

    def __init__(
        self,
        root: str,
        split: str = "train",
        augment: bool = False,
        image_size: int = 1008,
        mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        split_csv: Optional[str] = None,
        train_ratio: float = 0.70,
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

        self.img_dir = _find_subdir(self.root, ("Images", "images", "imgs"))
        self.mask_dir = _find_subdir(self.root, ("Masks", "masks", "gts"))

        self.samples, self.audit = self._build_split(
            split=split,
            split_csv=split_csv,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

        if verbose:
            print(format_audit_report(self.audit))

        if not self.samples:
            raise ValueError(
                f"No BUS-BRA samples found for split='{split}' in {self.root}"
            )

    def _collect_all_pairs(
        self,
    ) -> Tuple[Dict[str, Tuple[Path, Path]], int, int, int]:
        pairs: Dict[str, Tuple[Path, Path]] = {}
        missing_masks = 0
        duplicates = 0
        invalid_pairs = 0

        for img_path in sorted(self.img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            stem = img_path.stem
            if stem in pairs:
                duplicates += 1
                continue
            mask_path = _find_mask_path(self.mask_dir, img_path)
            if mask_path is None:
                missing_masks += 1
                continue
            if self.verify_files:
                ok, _ = verify_pair_readable(img_path, mask_path)
                if not ok:
                    invalid_pairs += 1
                    continue
            pairs[stem] = (img_path, mask_path)
        return pairs, missing_masks, duplicates, invalid_pairs

    def _load_case_mapping(self) -> Tuple[Dict[str, str], str]:
        meta_csv = self.root / "bus_data.csv"
        id_to_case: Dict[str, str] = {}
        if meta_csv.is_file():
            df = pd.read_csv(meta_csv)
            id_col = "ID" if "ID" in df.columns else None
            case_col = "Case" if "Case" in df.columns else None
            if id_col and case_col:
                for _, row in df[[id_col, case_col]].dropna().iterrows():
                    id_to_case[Path(str(row[id_col])).stem] = str(row[case_col]).strip()
                return id_to_case, "bus_data.csv:Case"
        return id_to_case, "filename_prefix_fallback"

    def _build_split(
        self,
        split: str,
        split_csv: Optional[str],
        train_ratio: float,
        val_ratio: float,
        seed: int,
    ) -> Tuple[List[Tuple[Path, Path, str]], Dict[str, object]]:
        all_pairs, missing_masks, duplicates, invalid_pairs = self._collect_all_pairs()
        if not all_pairs:
            raise FileNotFoundError(f"No valid image-mask pairs found in {self.img_dir}")

        id_to_case, case_source = self._load_case_mapping()
        missing_images = 0

        # 1. Explicit split CSV (columns: ID/image, split in {train,val,test}).
        if split_csv is not None:
            df = pd.read_csv(split_csv)
            id_col = "ID" if "ID" in df.columns else df.columns[0]
            split_col = next((c for c in df.columns if c.lower() == "split"), None)
            if split_col is None:
                raise ValueError(
                    f"Split CSV {split_csv} must contain a 'split' or 'Split' column."
                )

            split_ids: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
            split_cases: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
            seen_ids: Set[str] = set()
            for _, row in df.iterrows():
                s_name = str(row[split_col]).strip().lower()
                if s_name not in split_ids:
                    continue
                stem = Path(str(row[id_col])).stem
                if stem in seen_ids:
                    duplicates += 1
                    continue
                seen_ids.add(stem)
                if stem not in all_pairs:
                    missing_images += 1
                    continue
                split_ids[s_name].append(stem)
                split_cases[s_name].add(id_to_case.get(stem, _extract_case_id(stem)))

            check_split_disjointness(split_ids, "BUS-BRA", level="image")
            check_split_disjointness(
                {k: list(v) for k, v in split_cases.items()}, "BUS-BRA", level="patient"
            )
            samples = [(all_pairs[s][0], all_pairs[s][1], s) for s in split_ids[split]]
            strategy = f"split_csv:{Path(split_csv).name}"
            audit = {
                "dataset": "BUS-BRA",
                "split": split,
                "valid_pairs": len(samples),
                "total_pairs": len(all_pairs),
                "missing_images": missing_images,
                "missing_masks": missing_masks,
                "duplicates": duplicates,
                "invalid_pairs": invalid_pairs,
                "patient_count": len(split_cases[split]),
                "split_strategy": strategy,
                "leakage_check": "passed",
            }
            return samples, audit

        # 2. Deterministic patient-grouped split to prevent data leakage.
        case_to_ids: Dict[str, List[str]] = {}
        for stem in sorted(all_pairs.keys()):
            case_id = id_to_case.get(stem, _extract_case_id(stem))
            case_to_ids.setdefault(case_id, []).append(stem)

        cases = sorted(case_to_ids.keys())
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(cases))
        n_total = len(cases)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))

        split_case_map = {
            "train": [cases[i] for i in sorted(perm[:n_train].tolist())],
            "val": [cases[i] for i in sorted(perm[n_train : n_train + n_val].tolist())],
            "test": [cases[i] for i in sorted(perm[n_train + n_val :].tolist())],
        }
        check_split_disjointness(split_case_map, "BUS-BRA", level="patient")

        split_img_map = {
            s: [stem for cid in cids for stem in case_to_ids[cid]]
            for s, cids in split_case_map.items()
        }
        check_split_disjointness(split_img_map, "BUS-BRA", level="image")

        chosen_ids = split_img_map[split]
        samples = [(all_pairs[s][0], all_pairs[s][1], s) for s in chosen_ids]
        audit = {
            "dataset": "BUS-BRA",
            "split": split,
            "valid_pairs": len(samples),
            "total_pairs": len(all_pairs),
            "missing_images": missing_images,
            "missing_masks": missing_masks,
            "duplicates": duplicates,
            "invalid_pairs": invalid_pairs,
            "patient_count": len(split_case_map[split]),
            "split_strategy": f"patient_grouped({case_source}, {train_ratio:.2f}/{val_ratio:.2f}/{1-train_ratio-val_ratio:.2f}, seed={seed})",
            "leakage_check": "passed",
        }
        return samples, audit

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

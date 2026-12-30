"""Tests for BUS-BRA, MMOTU (OTU_2d), and TN3K dataset loaders."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from datasets.bus_bra import BUSBRADataset
from datasets.common import read_binary_mask
from datasets.mmotu import MMOTUDataset
from datasets.tn3k import TN3KDataset


def _write_gray(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


def _make_busbra_fixture(root: Path) -> None:
    rows = []
    for case_idx in range(1, 11):
        for side in ("l", "r"):
            img_id = f"bus_{case_idx:04d}-{side}"
            img = np.full((64, 80), case_idx * 20, dtype=np.uint8)
            mask = np.zeros((64, 80), dtype=np.uint8)
            mask[16:48, 20:60] = 255
            _write_gray(root / "Images" / f"{img_id}.png", img)
            _write_gray(root / "Masks" / f"mask_{case_idx:04d}-{side}.png", mask)
            rows.append({"ID": img_id, "Case": case_idx})
    # Add one image with missing mask to verify reporting.
    _write_gray(root / "Images" / "bus_9999-l.png", np.zeros((64, 80), dtype=np.uint8))
    pd.DataFrame(rows).to_csv(root / "bus_data.csv", index=False)


def _make_mmotu_fixture(root: Path) -> None:
    otu = root / "OTU_2d"
    train_lines, val_lines = [], []
    for i in range(1, 13):
        img = np.full((64, 64), i * 15, dtype=np.uint8)
        # Multi-class label mask (value 56 like real OTU_2d .PNG)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[12:40, 12:40] = 56
        _write_gray(otu / "images" / f"{i}.JPG", img)
        _write_gray(otu / "annotations" / f"{i}.PNG", mask)
        if i <= 9:
            train_lines.append(f"{i}.JPG 1\n")
        else:
            val_lines.append(f"{i}.JPG 1\n")
    # Duplicate token to verify deduplication & reporting
    train_lines.append("1.JPG 1\n")
    (otu / "train_cls.txt").write_text("".join(train_lines), encoding="utf-8")
    (otu / "val_cls.txt").write_text("".join(val_lines), encoding="utf-8")


def _make_tn3k_fixture(root: Path) -> None:
    for i in range(1, 11):
        img = np.full((64, 64), i * 20, dtype=np.uint8)
        # Simulate JPEG ringing noise (small nonzero background speckles)
        mask = np.full((64, 64), 2, dtype=np.uint8)
        mask[20:50, 15:45] = 252
        _write_gray(root / "trainval-image" / f"{i:04d}.jpg", img)
        _write_gray(root / "trainval-mask" / f"{i:04d}.jpg", mask)
    for i in range(101, 105):
        img = np.full((64, 64), 100, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:30, 10:30] = 255
        _write_gray(root / "test-image" / f"{i:04d}.jpg", img)
        _write_gray(root / "test-mask" / f"{i:04d}.jpg", mask)


def test_busbra_patient_grouped_no_leakage(tmp_path: Path):
    _make_busbra_fixture(tmp_path)
    ds_tr = BUSBRADataset(str(tmp_path), split="train", augment=True, image_size=64, verbose=False)
    ds_va = BUSBRADataset(str(tmp_path), split="val", augment=True, image_size=64, verbose=False)
    ds_te = BUSBRADataset(str(tmp_path), split="test", augment=True, image_size=64, verbose=False)

    # Augmentation strictly restricted to train
    assert ds_tr.augment is True
    assert ds_va.augment is False
    assert ds_te.augment is False
    # Missing mask counted
    assert ds_tr.audit["missing_masks"] == 1
    assert ds_tr.audit["leakage_check"] == "passed"

    # Zero patient leakage
    tr_cases = {s[2].split("-")[0] for s in ds_tr.samples}
    va_cases = {s[2].split("-")[0] for s in ds_va.samples}
    te_cases = {s[2].split("-")[0] for s in ds_te.samples}
    assert tr_cases.isdisjoint(va_cases)
    assert tr_cases.isdisjoint(te_cases)
    assert va_cases.isdisjoint(te_cases)

    item = ds_tr[0]
    assert item["image"].shape == (3, 64, 64)
    assert item["mask"].shape == (1, 64, 64)
    assert set(torch.unique(item["mask"]).tolist()).issubset({0.0, 1.0})
    assert item["prompt"] == "breast lesion"


def test_mmotu_otu2d_only_and_dedup(tmp_path: Path):
    _make_mmotu_fixture(tmp_path)
    with pytest.raises(ValueError, match="OTU_3d"):
        MMOTUDataset(str(tmp_path / "OTU_3d"), split="train", verbose=False)

    ds_tr = MMOTUDataset(str(tmp_path), split="train", augment=False, image_size=64, verbose=False)
    ds_va = MMOTUDataset(str(tmp_path), split="val", augment=True, image_size=64, verbose=False)
    ds_te = MMOTUDataset(str(tmp_path), split="test", augment=True, image_size=64, verbose=False)

    assert ds_va.augment is False
    assert ds_te.augment is False
    assert ds_tr.audit["duplicates"] == 1
    assert len(ds_te) == 3

    item = ds_tr[0]
    assert item["prompt"] == "ovarian tumor"
    assert set(torch.unique(item["mask"]).tolist()).issubset({0.0, 1.0})
    assert item["mask"].sum().item() > 0


def test_tn3k_preserves_official_test_and_thresholds_jpeg_noise(tmp_path: Path):
    _make_tn3k_fixture(tmp_path)
    ds_tr = TN3KDataset(str(tmp_path), split="train", augment=False, image_size=64, verbose=False)
    ds_va = TN3KDataset(str(tmp_path), split="val", augment=False, image_size=64, verbose=False)
    ds_te = TN3KDataset(str(tmp_path), split="test", augment=True, image_size=64, verbose=False)

    assert ds_te.augment is False
    assert len(ds_te) == 4
    assert {s[2] for s in ds_te.samples} == {"0101", "0102", "0103", "0104"}
    assert len(ds_tr) + len(ds_va) == 10

    # Verify auto-threshold strips JPEG ringing speckles (background stays 0)
    raw_mask = read_binary_mask(tmp_path / "trainval-mask" / "0001.jpg", threshold_mode="auto")
    assert raw_mask[0, 0] == 0
    assert raw_mask[30, 30] == 1

    item = ds_tr[0]
    assert item["prompt"] == "thyroid nodule"
    assert set(torch.unique(item["mask"]).tolist()).issubset({0.0, 1.0})


def test_local_busbra_if_present():
    local_root = Path("/home/abhayverma/medsam_busbra_part1/data/BUSBRA")
    if not local_root.is_dir():
        pytest.skip("Local BUS-BRA dataset not present")
    ds_tr = BUSBRADataset(str(local_root), split="train", augment=False, image_size=128, verbose=False)
    ds_va = BUSBRADataset(str(local_root), split="val", augment=False, image_size=128, verbose=False)
    ds_te = BUSBRADataset(str(local_root), split="test", augment=False, image_size=128, verbose=False)
    assert len(ds_tr) + len(ds_va) + len(ds_te) == 1875
    assert ds_tr.audit["missing_masks"] == 0
    item = ds_tr[0]
    assert item["image"].shape == (3, 128, 128)
    assert item["mask"].shape == (1, 128, 128)
    assert set(torch.unique(item["mask"]).tolist()).issubset({0.0, 1.0})

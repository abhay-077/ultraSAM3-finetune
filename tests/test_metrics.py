"""Tests for Dice, IoU, Sensitivity, Specificity, HD95, and reporting utilities."""

from pathlib import Path

import numpy as np
import torch

from utils.metrics import (
    compute_all_metrics_batch,
    compute_all_metrics_single,
    compute_dice_iou,
    format_comparison_table,
    summarize_metrics,
    update_results_file,
)


def test_perfect_match():
    gt = np.zeros((32, 32), dtype=np.uint8)
    gt[8:24, 8:24] = 1
    m = compute_all_metrics_single(gt, gt)
    assert np.isclose(m["dice"], 1.0)
    assert np.isclose(m["iou"], 1.0)
    assert np.isclose(m["sensitivity"], 1.0)
    assert np.isclose(m["specificity"], 1.0)
    assert np.isclose(m["hd95"], 0.0)


def test_disjoint_masks():
    pred = np.zeros((32, 32), dtype=np.uint8)
    gt = np.zeros((32, 32), dtype=np.uint8)
    pred[0:10, 0:10] = 1
    gt[20:30, 20:30] = 1
    m = compute_all_metrics_single(pred, gt)
    assert np.isclose(m["dice"], 0.0)
    assert np.isclose(m["iou"], 0.0)
    assert np.isclose(m["sensitivity"], 0.0)
    assert m["specificity"] < 1.0
    assert m["hd95"] > 10.0


def test_empty_mask_edge_cases():
    empty = np.zeros((20, 20), dtype=np.uint8)
    nonempty = np.zeros((20, 20), dtype=np.uint8)
    nonempty[5:10, 5:10] = 1

    both_empty = compute_all_metrics_single(empty, empty)
    assert both_empty["dice"] == 1.0
    assert both_empty["iou"] == 1.0
    assert both_empty["sensitivity"] == 1.0
    assert both_empty["specificity"] == 1.0
    assert both_empty["hd95"] == 0.0

    pred_empty = compute_all_metrics_single(empty, nonempty)
    assert pred_empty["dice"] == 0.0
    assert pred_empty["iou"] == 0.0
    assert pred_empty["sensitivity"] == 0.0
    assert pred_empty["specificity"] == 1.0
    assert np.isnan(pred_empty["hd95"])

    pred_empty_diag = compute_all_metrics_single(empty, nonempty, empty_hd95_mode="diagonal")
    assert np.isclose(pred_empty_diag["hd95"], np.sqrt(20**2 + 20**2))

    gt_empty = compute_all_metrics_single(nonempty, empty)
    assert gt_empty["dice"] == 0.0
    assert gt_empty["iou"] == 0.0
    assert np.isnan(gt_empty["sensitivity"])
    assert np.isnan(gt_empty["hd95"])


def test_batch_and_persistence(tmp_path: Path):
    gt = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    gt[0, 0, 4:12, 4:12] = 1.0
    gt[1, 0, 2:6, 2:6] = 1.0
    logits = torch.where(gt > 0, torch.tensor(5.0), torch.tensor(-5.0))

    dice, iou = compute_dice_iou(logits, gt, threshold=0.5, from_logits=True)
    assert torch.allclose(dice, torch.ones(2), atol=1e-5)
    assert torch.allclose(iou, torch.ones(2), atol=1e-5)

    recs = compute_all_metrics_batch(logits, gt, threshold=0.5, from_logits=True)
    summary = summarize_metrics(recs)
    assert np.isclose(summary["dice"], 1.0)
    assert np.isclose(summary["hd95"], 0.0)
    assert summary["hd95_nan"] == 0

    rp = tmp_path / "results.json"
    data = update_results_file(rp, "BUS-BRA", "no-aug", summary, split="test", checkpoint="best.pt")
    table = format_comparison_table(data)
    assert "BUS-BRA" in table
    assert "1.0000" in table
    assert "TN3K" in table


def test_evaluate_test_full_native_vs_resized(tmp_path: Path):
    """Verify evaluate_test_full computes metrics & HD95 at native resolution when enabled."""
    import cv2
    from torch.utils.data import DataLoader
    from datasets.tn3k import TN3KDataset
    from train import evaluate_test_full

    # Create a tiny TN3K fixture with non-square native images (60x120)
    for idx, sub in [(1, "trainval"), (2, "trainval"), (101, "test")]:
        img = np.full((60, 120), 128, dtype=np.uint8)
        mask = np.zeros((60, 120), dtype=np.uint8)
        mask[15:45, 30:90] = 255
        img_p = tmp_path / f"{sub}-image" / f"{idx:04d}.png"
        msk_p = tmp_path / f"{sub}-mask" / f"{idx:04d}.png"
        img_p.parent.mkdir(parents=True, exist_ok=True)
        msk_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_p), img)
        cv2.imwrite(str(msk_p), mask)

    ds = TN3KDataset(str(tmp_path), split="test", augment=False, image_size=64, verbose=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    class _DummyModel:
        def eval(self):
            return self

    class _DummyWrapper:
        model = _DummyModel()

        def forward_predict(self, images, prompts, target_hw=None, orig_hws=None, mask_source=None):
            h, w = target_hw or images.shape[-2:]
            out = torch.full((images.shape[0], 1, h, w), -5.0, dtype=torch.float32)
            # Match the 64x64 resized box corresponding to [15:45, 30:90] on (60, 120)
            out[:, :, 16:48, 16:48] = 5.0
            return out

    wrapper = _DummyWrapper()
    summary_orig, recs_orig = evaluate_test_full(
        wrapper=wrapper,
        loader=loader,
        device=torch.device("cpu"),
        mask_threshold=0.5,
        use_amp=False,
        amp_dtype="float32",
        eval_at_original_res=True,
    )
    assert recs_orig[0]["eval_h"] == 60
    assert recs_orig[0]["eval_w"] == 120
    assert summary_orig["dice"] > 0.95

    summary_res, recs_res = evaluate_test_full(
        wrapper=wrapper,
        loader=loader,
        device=torch.device("cpu"),
        mask_threshold=0.5,
        use_amp=False,
        amp_dtype="float32",
        eval_at_original_res=False,
    )
    assert recs_res[0]["eval_h"] == 64
    assert recs_res[0]["eval_w"] == 64
    assert summary_res["dice"] > 0.95

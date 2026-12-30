"""Segmentation metrics (Dice, IoU, Sensitivity, Specificity, HD95) and reporting.

Evaluates binary ultrasound segmentation predictions with clean handling of
empty-mask edge cases:
  - Dice & IoU:
      * Both GT and pred empty -> 1.0
      * Only one empty -> 0.0 (via eps smoothing)
  - Sensitivity (TPR / Recall):
      * GT empty and pred empty -> 1.0
      * GT empty and pred non-empty -> NaN (undefined recall, excluded from mean)
  - Specificity (TNR):
      * No true negatives in GT (GT covers entire image) and pred covers all -> 1.0
      * No true negatives in GT and pred misses some -> NaN (excluded from mean)
  - HD95 (95th percentile symmetric Hausdorff distance):
      * Computed in **native original image pixels** by default
        (`eval_at_original_res=True`) to avoid anisotropic aspect-ratio distortion
        introduced by the official 1008x1008 square resize.
      * Reported in pixels (`px`), NOT millimeters, because public BUS-BRA,
        MMOTU (OTU_2d), and TN3K releases do not provide physical spacing metadata.
        Optional `spacing=(sy, sx)` is supported if calibrated spacing is available.
      * Both GT and pred empty -> 0.0
      * Only one empty -> NaN by default (excluded from mean, count reported),
        or image diagonal (in physical/pixel units matching `spacing`) if
        `empty_hd95_mode="diagonal"`.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


DATASET_ORDER = ("BUS-BRA", "MMOTU", "TN3K")
MODE_ORDER = ("no-aug", "with-aug")
METRIC_NAMES = ("dice", "iou", "sensitivity", "specificity", "hd95")


class AverageMeter:
    """Tracks the running average of a scalar metric (ignoring NaNs)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum: float = 0.0
        self.count: int = 0
        self.nan_count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        if np.isnan(value):
            self.nan_count += n
            return
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        if self.count == 0:
            return float("nan")
        return self.sum / self.count


def _extract_surface_mask(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel boundary (surface) mask using binary erosion."""
    if not mask.any():
        return mask
    struct = generate_binary_structure(2, 1)  # 4-connectivity
    eroded = binary_erosion(mask, structure=struct, border_value=0)
    surface = mask & (~eroded)
    if not surface.any():
        # Single-pixel or edge-touching fallback
        return mask
    return surface


def compute_hd95_single(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    empty_mode: str = "nan",
    spacing: Optional[Tuple[float, float]] = None,
) -> float:
    """Compute symmetric 95th-percentile Hausdorff Distance for one 2D binary mask pair.

    Args:
        pred_bin: 2D boolean/binary array (H, W).
        gt_bin: 2D boolean/binary array (H, W).
        empty_mode: How to handle when exactly one mask is empty:
            - "nan": return float("nan") (standard; reported separately).
            - "diagonal": return sqrt((H*sy)^2 + (W*sx)^2) penalty.
        spacing: Optional (sy, sx) pixel spacing. Defaults to None (isotropic 1 px).

    Returns:
        HD95 distance in pixels (when spacing is None) or physical units.
    """
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError(
            f"Expected matching 2D masks, got pred={pred.shape}, gt={gt.shape}"
        )

    pred_has = bool(pred.any())
    gt_has = bool(gt.any())

    if not pred_has and not gt_has:
        return 0.0
    if pred_has != gt_has:
        if empty_mode == "diagonal":
            h, w = gt.shape
            sy, sx = (1.0, 1.0) if spacing is None else (float(spacing[0]), float(spacing[1]))
            return float(np.sqrt((h * sy) ** 2 + (w * sx) ** 2))
        if empty_mode == "nan":
            return float("nan")
        raise ValueError(f"Unsupported empty_mode={empty_mode!r}; use 'nan' or 'diagonal'.")

    pred_surf = _extract_surface_mask(pred)
    gt_surf = _extract_surface_mask(gt)

    # Distance from every pixel to the nearest foreground surface pixel.
    dt_gt = distance_transform_edt(~gt_surf, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_surf, sampling=spacing)

    d_pred_to_gt = dt_gt[pred_surf]
    d_gt_to_pred = dt_pred[gt_surf]
    all_distances = np.concatenate([d_pred_to_gt, d_gt_to_pred], axis=0)
    return float(np.percentile(all_distances, 95))


def compute_dice_iou(
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    threshold: Optional[float] = 0.5,
    from_logits: bool = False,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample Dice coefficient and IoU (Jaccard index).

    If both prediction and ground truth are empty, Dice = 1.0 and IoU = 1.0.
    If only one is empty, Dice = 0.0 and IoU = 0.0 (up to eps).
    """
    if pred_masks.ndim == 4:
        pred_masks = pred_masks.squeeze(1)
    if gt_masks.ndim == 4:
        gt_masks = gt_masks.squeeze(1)

    pred = pred_masks.float()
    if from_logits:
        pred = torch.sigmoid(pred)
    if threshold is not None:
        pred = (pred >= threshold).float()
    else:
        pred = (pred > 0).float()

    target = (gt_masks.float() > 0).float()

    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    pred_sum = pred_flat.sum(dim=1)
    target_sum = target_flat.sum(dim=1)
    union = pred_sum + target_sum - intersection

    both_empty = (pred_sum == 0) & (target_sum == 0)
    one_empty = (pred_sum == 0) ^ (target_sum == 0)

    dice = torch.where(
        both_empty,
        torch.ones_like(intersection),
        torch.where(
            one_empty,
            torch.zeros_like(intersection),
            (2.0 * intersection + eps) / (pred_sum + target_sum + eps),
        ),
    )
    iou = torch.where(
        both_empty,
        torch.ones_like(intersection),
        torch.where(
            one_empty,
            torch.zeros_like(intersection),
            (intersection + eps) / (union + eps),
        ),
    )
    return dice, iou


def compute_all_metrics_single(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    empty_hd95_mode: str = "nan",
    spacing: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """Compute Dice, IoU, Sensitivity, Specificity, and HD95 for one 2D binary mask pair."""
    pred = np.asarray(pred_bin, dtype=bool)
    gt = np.asarray(gt_bin, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError(
            f"Expected matching 2D masks, got pred={pred.shape}, gt={gt.shape}"
        )

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    pred_sum = tp + fp
    gt_sum = tp + fn
    union = tp + fp + fn

    if pred_sum == 0 and gt_sum == 0:
        dice = 1.0
        iou = 1.0
        sensitivity = 1.0
    elif pred_sum == 0 or gt_sum == 0:
        dice = 0.0
        iou = 0.0
        sensitivity = float("nan") if gt_sum == 0 else 0.0
    else:
        dice = (2.0 * tp) / (pred_sum + gt_sum)
        iou = tp / union
        sensitivity = tp / (tp + fn)

    tn_fp = tn + fp
    if tn_fp == 0:
        specificity = 1.0 if fp == 0 else float("nan")
    else:
        specificity = tn / tn_fp

    hd95 = compute_hd95_single(pred, gt, empty_mode=empty_hd95_mode, spacing=spacing)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "hd95": float(hd95),
    }


def compute_all_metrics_batch(
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    threshold: Optional[float] = 0.5,
    from_logits: bool = True,
    empty_hd95_mode: str = "nan",
) -> List[Dict[str, float]]:
    """Compute all 5 metrics per sample for a batch of predicted and GT masks."""
    if pred_masks.ndim == 4:
        pred_masks = pred_masks.squeeze(1)
    if gt_masks.ndim == 4:
        gt_masks = gt_masks.squeeze(1)

    pred = pred_masks.detach().float().cpu()
    if from_logits:
        pred = torch.sigmoid(pred)
    if threshold is not None:
        pred_bin = (pred >= threshold).numpy().astype(bool)
    else:
        pred_bin = (pred > 0).numpy().astype(bool)

    gt_bin = (gt_masks.detach().cpu().numpy() > 0).astype(bool)

    results: List[Dict[str, float]] = []
    for i in range(pred_bin.shape[0]):
        results.append(
            compute_all_metrics_single(
                pred_bin[i], gt_bin[i], empty_hd95_mode=empty_hd95_mode
            )
        )
    return results


def summarize_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean, std, valid_count, and nan_count across per-sample metric records."""
    summary: Dict[str, Any] = {"num_samples": len(records)}
    for name in METRIC_NAMES:
        vals = np.array(
            [float(r[name]) for r in records if name in r],
            dtype=np.float64,
        )
        valid = vals[np.isfinite(vals)]
        summary[name] = float(valid.mean()) if valid.size > 0 else float("nan")
        summary[f"{name}_std"] = float(valid.std(ddof=0)) if valid.size > 0 else float("nan")
        summary[f"{name}_valid"] = int(valid.size)
        summary[f"{name}_nan"] = int(vals.size - valid.size)
    return summary


def save_per_image_metrics_csv(
    records: Sequence[Dict[str, Any]],
    csv_path: Path,
) -> None:
    """Save per-image evaluation metrics to CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "eval_h",
        "eval_w",
        "dice",
        "iou",
        "sensitivity",
        "specificity",
        "hd95",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {}
            for k in fieldnames:
                v = rec.get(k, "")
                if isinstance(v, float):
                    row[k] = "" if np.isnan(v) else f"{v:.6f}"
                else:
                    row[k] = v
            writer.writerow(row)


def update_results_file(
    results_path: Path,
    dataset: str,
    mode: str,
    metrics: Dict[str, Any],
    split: str = "test",
    checkpoint: Optional[str] = None,
    resolution_mode: str = "original",
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Persist evaluation metrics for a (dataset, mode) run into results.json."""
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    if results_path.exists():
        with results_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}

    entry: Dict[str, Any] = {
        "split": split,
        "resolution_mode": resolution_mode,
        "hd95_unit": "pixels",
        "checkpoint": str(checkpoint) if checkpoint is not None else "",
    }
    for key in (
        "num_samples",
        "dice",
        "dice_std",
        "iou",
        "iou_std",
        "sensitivity",
        "sensitivity_std",
        "specificity",
        "specificity_std",
        "hd95",
        "hd95_std",
        "hd95_nan",
    ):
        if key in metrics:
            val = metrics[key]
            if isinstance(val, float) and np.isnan(val):
                entry[key] = None
            elif isinstance(val, float):
                entry[key] = round(val, 6)
            else:
                entry[key] = val

    data.setdefault(dataset, {})
    data[dataset][mode] = entry

    with results_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    save_aggregate_results_csv(data, results_path.with_suffix(".csv"))
    return data


def save_aggregate_results_csv(
    results: Dict[str, Dict[str, Dict[str, Any]]],
    csv_path: Path,
) -> None:
    """Save the 6-experiment aggregate summary metrics to CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "mode",
        "split",
        "resolution_mode",
        "hd95_unit",
        "num_samples",
        "dice",
        "dice_std",
        "iou",
        "iou_std",
        "sensitivity",
        "sensitivity_std",
        "specificity",
        "specificity_std",
        "hd95",
        "hd95_std",
        "hd95_nan",
        "checkpoint",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dataset in DATASET_ORDER:
            ds_entry = results.get(dataset, {})
            for mode in MODE_ORDER:
                entry = ds_entry.get(mode)
                if not entry:
                    continue
                row: Dict[str, Any] = {"dataset": dataset, "mode": mode}
                for k in fieldnames[2:]:
                    v = entry.get(k, "")
                    row[k] = "" if v is None else v
                writer.writerow(row)


def _fmt(val: Any, precision: int = 4) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "-"
    return f"{float(val):.{precision}f}"


def format_comparison_table(
    results: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> str:
    """Format the 6-row comparison table (with-aug vs no-aug across all 3 datasets).

    Never fabricates or estimates missing results: unrecorded runs show '-'.
    """
    results = results or {}
    header = (
        f"{'Dataset':<8} | {'Mode':<8} | {'Dice':>7} | {'IoU':>7} | "
        f"{'Sens':>7} | {'Spec':>7} | {'HD95(px)':>8}"
    )
    sep = (
        f"{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*7}-+-"
        f"{'-'*7}-+-{'-'*7}-+-{'-'*8}"
    )
    lines = [header, sep]
    for dataset in DATASET_ORDER:
        ds_entry = results.get(dataset, {})
        for mode in MODE_ORDER:
            entry = ds_entry.get(mode) or {}
            lines.append(
                f"{dataset:<8} | {mode:<8} | "
                f"{_fmt(entry.get('dice')):>7} | "
                f"{_fmt(entry.get('iou')):>7} | "
                f"{_fmt(entry.get('sensitivity')):>7} | "
                f"{_fmt(entry.get('specificity')):>7} | "
                f"{_fmt(entry.get('hd95'), precision=2):>8}"
            )
    return "\n".join(lines)


def load_results_file(
    results_path: Path,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load results.json if it exists, otherwise return an empty dict."""
    results_path = Path(results_path)
    if not results_path.exists():
        return {}
    with results_path.open("r", encoding="utf-8") as f:
        return json.load(f)

"""Fine-tuning script for official UltraSAM3 on BUS-BRA, MMOTU (OTU_2d), and TN3K.

Examples:
    # Using one of the 6 independent experiment configs (recommended):
    python train.py --config configs/bus_bra_no_aug.yaml
    python train.py --config configs/bus_bra_with_aug.yaml
    python train.py --config configs/mmotu_no_aug.yaml
    python train.py --config configs/mmotu_with_aug.yaml
    python train.py --config configs/tn3k_no_aug.yaml
    python train.py --config configs/tn3k_with_aug.yaml

    # Using CLI overrides:
    python train.py --dataset BUS-BRA --augment True --epochs 35 --batch-size 2

    # One-batch 8-point preflight verification only:
    python train.py --config configs/bus_bra_no_aug.yaml --smoke-test

    # Resume from last checkpoint:
    python train.py --config configs/bus_bra_no_aug.yaml --resume outputs/BUS-BRA/no-aug/checkpoints/last.pt
"""

import argparse
import copy
import csv
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.bus_bra import BUSBRADataset
from datasets.common import read_binary_mask
from datasets.mmotu import MMOTUDataset
from datasets.tn3k import TN3KDataset
from models.ultrasam3_wrapper import (
    UltraSAM3Wrapper,
    build_official_find_target,
)
from utils.metrics import (
    AverageMeter,
    compute_all_metrics_batch,
    compute_dice_iou,
    format_comparison_table,
    save_per_image_metrics_csv,
    summarize_metrics,
    update_results_file,
)


def str2bool(value: Any) -> bool:
    """Parse boolean CLI flags accurately (so '--augment False' evaluates to False)."""
    if isinstance(value, bool):
        return value
    lower = str(value).strip().lower()
    if lower in ("true", "1", "yes", "y", "t"):
        return True
    if lower in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (True/False), got {value!r}")


def normalize_dataset_name(name: str) -> str:
    lookup = {
        "bus-bra": "BUS-BRA",
        "busbra": "BUS-BRA",
        "mmotu": "MMOTU",
        "otu_2d": "MMOTU",
        "otu2d": "MMOTU",
        "tn3k": "TN3K",
    }
    key = name.strip().lower()
    if key == "otu_3d" or key == "otu3d":
        raise ValueError("OTU_3d is NOT allowed. Use MMOTU (OTU_2d only).")
    if key not in lookup:
        raise ValueError(
            f"Unsupported dataset {name!r}. Choose one of: BUS-BRA, MMOTU, TN3K."
        )
    return lookup[key]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_states() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_states(state: Dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ultrasam3_finetune")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(str(log_path), encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _get_git_commit(repo_dir: Optional[str]) -> str:
    if not repo_dir:
        return "unknown"
    p = Path(repo_dir).expanduser().resolve()
    candidates = [p, p.parent]
    for c in candidates:
        if (c / ".git").exists():
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(c), "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                return out
            except Exception:
                return "unknown"
    return "unknown"


def collect_environment_metadata(sam3_code_dir: Optional[str]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "ultrasam3_git_commit": _get_git_commit(sam3_code_dir),
    }
    if torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        meta["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        meta["gpu_bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    for pkg in ("torchvision", "albumentations", "cv2", "numpy", "pandas", "scipy", "timm", "triton", "hydra"):
        try:
            mod = __import__(pkg)
            meta[f"pkg_{pkg}"] = getattr(mod, "__version__", "installed")
        except Exception:
            meta[f"pkg_{pkg}"] = "not_installed"
    return meta


def resolve_amp_settings(
    device: torch.device, use_amp: bool, amp_dtype: str, logger: logging.Logger
) -> Tuple[bool, str, bool]:
    """Validate AMP compatibility with hardware; return (effective_amp, effective_dtype, use_scaler)."""
    if not use_amp or device.type != "cuda":
        return False, "float32", False
    dt = amp_dtype.lower()
    if dt == "bfloat16":
        if torch.cuda.is_bf16_supported():
            return True, "bfloat16", False
        logger.warning("GPU does not support bfloat16; falling back to float16 with GradScaler.")
        return True, "float16", True
    if dt == "float16":
        return True, "float16", True
    logger.warning(f"Unknown amp_dtype={amp_dtype!r}; disabling AMP.")
    return False, "float32", False


def build_dataset(
    dataset_name: str,
    cfg: Dict[str, Any],
    split: str,
    augment: bool,
    data_root_override: str = "",
):
    ds_cfg = cfg["datasets"][dataset_name]
    model_cfg = cfg["model"]

    root = data_root_override or ds_cfg["root"]
    image_size = int(model_cfg.get("image_size", 1008))
    mean = tuple(model_cfg.get("normalize_mean", [0.5, 0.5, 0.5]))
    std = tuple(model_cfg.get("normalize_std", [0.5, 0.5, 0.5]))
    verify_files = bool(ds_cfg.get("verify_files", False))
    # Enforce augmentation strictly on training split.
    use_aug = bool(augment) and (split == "train")

    if dataset_name == "BUS-BRA":
        return BUSBRADataset(
            root=root,
            split=split,
            augment=use_aug,
            image_size=image_size,
            mean=mean,
            std=std,
            split_csv=ds_cfg.get("split_csv"),
            train_ratio=float(ds_cfg.get("train_ratio", 0.70)),
            val_ratio=float(ds_cfg.get("val_ratio", 0.15)),
            seed=int(ds_cfg.get("seed", 42)),
            verify_files=verify_files,
        )
    if dataset_name == "MMOTU":
        return MMOTUDataset(
            root=root,
            split=split,
            augment=use_aug,
            image_size=image_size,
            mean=mean,
            std=std,
            use_official_val_as_test=bool(ds_cfg.get("use_official_val_as_test", True)),
            val_ratio=float(ds_cfg.get("val_ratio", 0.15)),
            seed=int(ds_cfg.get("seed", 42)),
            verify_files=verify_files,
        )
    if dataset_name == "TN3K":
        return TN3KDataset(
            root=root,
            split=split,
            augment=use_aug,
            image_size=image_size,
            mean=mean,
            std=std,
            val_ratio=float(ds_cfg.get("val_ratio", 0.15)),
            seed=int(ds_cfg.get("seed", 42)),
            verify_files=verify_files,
        )
    raise ValueError(f"Unknown dataset: {dataset_name}")


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    base_lr = max(pg["lr"] for pg in optimizer.param_groups)
    min_factor = min_lr / max(base_lr, 1e-12)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_amp_context(device: torch.device, use_amp: bool, amp_dtype: str):
    if not use_amp or device.type != "cuda":
        return torch.amp.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if amp_dtype.lower() == "bfloat16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True)


def run_one_batch_preflight(
    wrapper: UltraSAM3Wrapper,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    use_scaler: bool,
    max_grad_norm: float,
    logger: logging.Logger,
    restore_weights_after: bool = True,
) -> Dict[str, Any]:
    """Execute mandatory 8-point one-batch verification before full training:

      1. Dataset loading works.
      2. Image and mask shapes & binary integrity are correct.
      3. Model forward pass succeeds.
      4. Target construction succeeds.
      5. Loss is finite.
      6. Backpropagation succeeds.
      7. At least one intended trainable parameter receives a finite non-zero gradient.
      8. Optimizer step succeeds (and weights are restored if restore_weights_after=True).
    """
    logger.info("=== Running 1-Batch Preflight Verification ===")

    # 1. Dataset loading
    batch = next(iter(loader))
    images = batch["image"].to(device, non_blocking=True)
    masks = batch["mask"].to(device, non_blocking=True)
    boxes = batch["box"].to(device, non_blocking=True)
    prompts = list(batch["prompt"])
    orig_hws = batch.get("orig_hw")
    if orig_hws is not None:
        orig_hws = orig_hws.to(device, non_blocking=True)

    # 2. Image & mask shapes & binary values
    assert images.ndim == 4 and images.shape[1] == 3, f"Bad image shape: {images.shape}"
    assert masks.ndim == 4 and masks.shape[1] == 1, f"Bad mask shape: {masks.shape}"
    assert images.shape[-2:] == masks.shape[-2:], f"Spatial mismatch: {images.shape} vs {masks.shape}"
    uniq = torch.unique(masks)
    assert torch.all((uniq == 0) | (uniq == 1)), f"Non-binary mask values: {uniq.tolist()}"
    logger.info(
        f"  [PASS] 1-2. Batch loaded: images={tuple(images.shape)}, masks={tuple(masks.shape)}, "
        f"mask_values={uniq.tolist()}, prompt={prompts[0]!r}"
    )

    # 4. Target construction invariants
    find_target = build_official_find_target(
        masks, boxes, device=device, BatchedFindTargetCls=wrapper._BatchedFindTarget
    )
    target_dict = wrapper.model.back_convert(find_target)
    fg_count = int(find_target.num_boxes.sum().item())
    if fg_count > 0:
        valid_obj_ids = find_target.object_ids_padded[find_target.object_ids_padded >= 0]
        assert valid_obj_ids.numel() == fg_count, (
            f"Expected {fg_count} valid object_ids_padded >= 0, got {valid_obj_ids.numel()}"
        )
    assert find_target.semantic_segments.dtype == torch.bool, "semantic_segments must be bool"
    logger.info(
        f"  [PASS] 4. Target construction: num_boxes={find_target.num_boxes.tolist()}, "
        f"semantic_dtype={find_target.semantic_segments.dtype}, keys={sorted(target_dict.keys())}"
    )

    # Snapshot a trainable param to verify optimizer updates & optionally restore.
    probe_name, probe_param = next(
        ((n, p) for n, p in wrapper.model.named_parameters() if p.requires_grad),
        (None, None),
    )
    if probe_param is None:
        raise RuntimeError("No trainable parameters found in UltraSAM3 model!")

    # Use a temporary SGD optimizer on CPU-cloned snapshot restore to avoid mutating real AdamW state.
    saved_state = None
    if restore_weights_after:
        saved_state = {
            k: v.detach().clone().cpu()
            for k, v in wrapper.model.state_dict().items()
            if k in {n for n, p in wrapper.model.named_parameters() if p.requires_grad}
        }
    probe_before = probe_param.detach().clone()

    temp_opt = torch.optim.SGD(
        [p for p in wrapper.model.parameters() if p.requires_grad], lr=1e-4
    )
    temp_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # 3 & 5. Forward pass + finite loss
    wrapper.model.train()
    temp_opt.zero_grad(set_to_none=True)
    with get_amp_context(device, use_amp, amp_dtype):
        loss, loss_items, pred_logits = wrapper.forward_train(
            images=images,
            masks=masks,
            boxes=boxes,
            prompts=prompts,
            orig_hws=orig_hws,
        )
    if not torch.isfinite(loss):
        raise RuntimeError(f"Preflight FAILED: non-finite loss {loss.item()} | items={loss_items}")
    logger.info(
        f"  [PASS] 3. Forward pass: pred_logits={tuple(pred_logits.shape)} | "
        f"5. Loss finite: core_loss={float(loss.detach().item()):.4f}"
    )

    # 6. Backward pass
    if temp_scaler.is_enabled():
        temp_scaler.scale(loss).backward()
    else:
        loss.backward()
    logger.info("  [PASS] 6. Backpropagation succeeded.")

    # 7. At least one trainable parameter receives finite non-zero gradient
    nonzero_grad_params = 0
    total_trainable_params = 0
    for name, param in wrapper.model.named_parameters():
        if not param.requires_grad:
            continue
        total_trainable_params += 1
        if param.grad is not None:
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Preflight FAILED: non-finite gradient on {name}")
            if param.grad.abs().sum().item() > 0:
                nonzero_grad_params += 1
    if nonzero_grad_params == 0:
        raise RuntimeError("Preflight FAILED: NO trainable parameter received a non-zero gradient!")
    logger.info(
        f"  [PASS] 7. Gradients verified: {nonzero_grad_params}/{total_trainable_params} "
        "trainable tensors have finite non-zero gradients."
    )

    # 8. Optimizer step
    if max_grad_norm > 0:
        if temp_scaler.is_enabled():
            temp_scaler.unscale_(temp_opt)
        torch.nn.utils.clip_grad_norm_(
            [p for p in wrapper.model.parameters() if p.requires_grad],
            max_grad_norm,
        )
    if temp_scaler.is_enabled():
        temp_scaler.step(temp_opt)
        temp_scaler.update()
    else:
        temp_opt.step()

    any_updated = False
    for name, param in wrapper.model.named_parameters():
        if not param.requires_grad:
            continue
        if saved_state is not None:
            diff = (param.detach().cpu() - saved_state[name]).abs().max().item()
            if diff > 0:
                any_updated = True
                break
        elif name == probe_name:
            if (param.detach() - probe_before).abs().max().item() > 0:
                any_updated = True
                break

    if not any_updated:
        raise RuntimeError("Preflight FAILED: Optimizer step did not update any parameter!")
    logger.info("  [PASS] 8. Optimizer step updated trainable parameters.")

    # Restore exact pretrained weights so actual training starts clean.
    temp_opt.zero_grad(set_to_none=True)
    if saved_state is not None:
        with torch.no_grad():
            for name, param in wrapper.model.named_parameters():
                if name in saved_state:
                    param.copy_(saved_state[name].to(param.device, dtype=param.dtype))
        del saved_state
    del temp_opt, temp_scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    logger.info("=== 1-Batch Preflight Verification PASSED ===\n")
    return {
        "status": "PASS",
        "loss": float(loss.detach().item()),
        "loss_items": loss_items,
        "nonzero_grad_tensors": nonzero_grad_params,
        "total_trainable_tensors": total_trainable_params,
    }


def save_checkpoint(
    path: Path,
    epoch: int,
    dataset_name: str,
    mode: str,
    augment: bool,
    val_loss: float,
    val_dice: float,
    val_iou: float,
    best_val_dice: float,
    wrapper: UltraSAM3Wrapper,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    include_resume_state: bool = False,
) -> None:
    """Save a checkpoint atomically (via temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "dataset": dataset_name,
        "mode": mode,
        "augment": bool(augment),
        "val_loss": float(val_loss),
        "val_dice": float(val_dice),
        "val_iou": float(val_iou),
        "best_val_dice": float(best_val_dice),
        "model_state_dict": wrapper.model.state_dict(),
    }
    if include_resume_state:
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            payload["scaler_state_dict"] = scaler.state_dict()
        payload["rng_states"] = get_rng_states()

    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(path))


@torch.no_grad()
def evaluate_validation(
    wrapper: UltraSAM3Wrapper,
    loader: DataLoader,
    device: torch.device,
    mask_threshold: float,
    use_amp: bool,
    amp_dtype: str,
    desc: str = "Val",
) -> Tuple[float, float, float]:
    """Compute validation loss (official Sam3LossWrapper), Dice, and IoU."""
    wrapper.model.eval()
    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()

    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        boxes = batch["box"].to(device, non_blocking=True)
        prompts = list(batch["prompt"])
        orig_hws = batch.get("orig_hw")
        if orig_hws is not None:
            orig_hws = orig_hws.to(device, non_blocking=True)

        with get_amp_context(device, use_amp, amp_dtype):
            loss, _, pred_logits = wrapper.forward_val(
                images=images,
                masks=masks,
                boxes=boxes,
                prompts=prompts,
                orig_hws=orig_hws,
            )

        dice, iou = compute_dice_iou(
            pred_masks=pred_logits,
            gt_masks=masks,
            threshold=mask_threshold,
            from_logits=True,
        )
        bsz = images.shape[0]
        loss_meter.update(float(loss.detach().item()), n=bsz)
        dice_meter.update(float(dice.mean().item()), n=bsz)
        iou_meter.update(float(iou.mean().item()), n=bsz)
        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            dice=f"{dice_meter.avg:.4f}",
            iou=f"{iou_meter.avg:.4f}",
        )

    return loss_meter.avg, dice_meter.avg, iou_meter.avg


def _save_prediction(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    image_id: str,
    save_dir: Path,
) -> None:
    """Save predicted binary mask and color-coded error map (TP=green, FP=red, FN=blue)."""
    mask_dir = save_dir / "masks"
    vis_dir = save_dir / "error_maps"
    mask_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(mask_dir / f"{image_id}.png"), (pred_bin * 255).astype(np.uint8))

    err_map = np.zeros((pred_bin.shape[0], pred_bin.shape[1], 3), dtype=np.uint8)
    tp = (pred_bin == 1) & (gt_bin == 1)
    fp = (pred_bin == 1) & (gt_bin == 0)
    fn = (pred_bin == 0) & (gt_bin == 1)
    err_map[tp] = (0, 255, 0)     # Green (BGR)
    err_map[fp] = (0, 0, 255)     # Red   (BGR)
    err_map[fn] = (255, 0, 0)     # Blue  (BGR)
    cv2.imwrite(str(vis_dir / f"{image_id}.png"), err_map)


@torch.no_grad()
def evaluate_test_full(
    wrapper: UltraSAM3Wrapper,
    loader: DataLoader,
    device: torch.device,
    mask_threshold: float,
    use_amp: bool,
    amp_dtype: str,
    empty_hd95_mode: str = "nan",
    eval_at_original_res: bool = True,
    mask_source: Optional[str] = None,
    save_preds_dir: Optional[Path] = None,
    desc: str = "Test",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate best checkpoint on the held-out test set with all 5 required metrics.

    When `eval_at_original_res=True` (default), predictions are bilinearly resized back
    to each image's native resolution `(orig_h, orig_w)` and compared against the
    native-resolution ground-truth binary mask so HD95 (px) is not distorted by the
    1008x1008 square resize.
    """
    wrapper.model.eval()
    records: List[Dict[str, Any]] = []

    mask_path_map: Dict[str, Path] = {}
    if hasattr(loader.dataset, "samples"):
        for item in loader.dataset.samples:
            if len(item) >= 3:
                mask_path_map[str(item[2])] = Path(item[1])

    use_orig = bool(eval_at_original_res) and bool(mask_path_map)
    if eval_at_original_res and not mask_path_map:
        logging.getLogger("ultrasam3_finetune").warning(
            "Dataset does not expose .samples; falling back to resized model-input resolution."
        )

    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        prompts = list(batch["prompt"])
        image_ids = list(batch["image_id"])
        orig_hws = batch.get("orig_hw")
        if orig_hws is not None:
            orig_hws_dev = orig_hws.to(device, non_blocking=True)
        else:
            orig_hws_dev = None

        with get_amp_context(device, use_amp, amp_dtype):
            pred_logits = wrapper.forward_predict(
                images=images,
                prompts=prompts,
                target_hw=masks.shape[-2:],
                orig_hws=orig_hws_dev,
                mask_source=mask_source,
            )

        if use_orig:
            for i, img_id in enumerate(image_ids):
                gt_bin = read_binary_mask(mask_path_map[img_id], threshold_mode="auto")
                if orig_hws is not None:
                    orig_h, orig_w = int(orig_hws[i, 0].item()), int(orig_hws[i, 1].item())
                else:
                    orig_h, orig_w = gt_bin.shape[:2]
                if gt_bin.shape[:2] != (orig_h, orig_w):
                    gt_bin = cv2.resize(
                        gt_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                    )
                    gt_bin = (gt_bin > 0).astype(np.uint8)

                pred_logit_i = F.interpolate(
                    pred_logits[i : i + 1].float(),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                )
                pred_prob_i = torch.sigmoid(pred_logit_i).squeeze(0).squeeze(0).cpu().numpy()
                pred_bin_i = (pred_prob_i >= mask_threshold).astype(np.uint8)

                m = compute_all_metrics_batch(
                    pred_masks=torch.from_numpy(pred_bin_i).unsqueeze(0).unsqueeze(0).float(),
                    gt_masks=torch.from_numpy(gt_bin).unsqueeze(0).unsqueeze(0).float(),
                    threshold=0.5,
                    from_logits=False,
                    empty_hd95_mode=empty_hd95_mode,
                )[0]
                rec: Dict[str, Any] = {
                    "image_id": img_id,
                    "eval_h": orig_h,
                    "eval_w": orig_w,
                }
                rec.update(m)
                records.append(rec)

                if save_preds_dir is not None:
                    _save_prediction(pred_bin_i, gt_bin, img_id, save_preds_dir)
        else:
            eval_h, eval_w = int(masks.shape[-2]), int(masks.shape[-1])
            batch_metrics = compute_all_metrics_batch(
                pred_masks=pred_logits,
                gt_masks=masks,
                threshold=mask_threshold,
                from_logits=True,
                empty_hd95_mode=empty_hd95_mode,
            )
            for img_id, m in zip(image_ids, batch_metrics):
                rec = {"image_id": img_id, "eval_h": eval_h, "eval_w": eval_w}
                rec.update(m)
                records.append(rec)

            if save_preds_dir is not None:
                probs = torch.sigmoid(pred_logits.float()).squeeze(1).cpu().numpy()
                gts = (masks.squeeze(1).cpu().numpy() > 0).astype(np.uint8)
                for i, img_id in enumerate(image_ids):
                    pred_bin = (probs[i] >= mask_threshold).astype(np.uint8)
                    _save_prediction(pred_bin, gts[i], img_id, save_preds_dir)

    summary = summarize_metrics(records)
    return summary, records


def train_one_epoch(
    wrapper: UltraSAM3Wrapper,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    grad_accum_steps: int,
    max_grad_norm: float,
    mask_threshold: float,
    use_amp: bool,
    amp_dtype: str,
) -> Tuple[float, float, float]:
    wrapper.model.train()
    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()

    optimizer.zero_grad(set_to_none=True)
    num_steps = len(loader)
    pbar = tqdm(loader, desc=f"Epoch [{epoch:02d}/{total_epochs:02d}]", leave=False)

    for step, batch in enumerate(pbar, start=1):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        boxes = batch["box"].to(device, non_blocking=True)
        prompts = list(batch["prompt"])
        orig_hws = batch.get("orig_hw")
        if orig_hws is not None:
            orig_hws = orig_hws.to(device, non_blocking=True)

        with get_amp_context(device, use_amp, amp_dtype):
            loss, _, pred_logits = wrapper.forward_train(
                images=images,
                masks=masks,
                boxes=boxes,
                prompts=prompts,
                orig_hws=orig_hws,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss encountered at epoch {epoch}, step {step}: {loss.item()}"
                )
            scaled_loss = loss / grad_accum_steps

        if scaler.is_enabled():
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        should_step = (step % grad_accum_steps == 0) or (step == num_steps)
        if should_step:
            if max_grad_norm > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in wrapper.model.parameters() if p.requires_grad],
                    max_grad_norm,
                )
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        bsz = images.shape[0]
        loss_meter.update(float(loss.detach().item()), n=bsz)
        dice, iou = compute_dice_iou(
            pred_masks=pred_logits.detach(),
            gt_masks=masks,
            threshold=mask_threshold,
            from_logits=True,
        )
        dice_meter.update(float(dice.mean().item()), n=bsz)
        iou_meter.update(float(iou.mean().item()), n=bsz)
        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            dice=f"{dice_meter.avg:.4f}",
            iou=f"{iou_meter.avg:.4f}",
        )

    return loss_meter.avg, dice_meter.avg, iou_meter.avg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune official UltraSAM3 on BUS-BRA, MMOTU (OTU_2d), or TN3K."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to experiment or base YAML config.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="",
        help="Override dataset: BUS-BRA, MMOTU (OTU_2d only), or TN3K.",
    )
    parser.add_argument(
        "--augment",
        type=str2bool,
        default=None,
        help="Override exact training augmentation flag (True or False).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Override number of training epochs (default from config: 35).",
    )
    parser.add_argument("--data-root", type=str, default="", help="Override dataset root path.")
    parser.add_argument("--checkpoint", type=str, default="", help="Override pretrained UltraSAM3.pt path.")
    parser.add_argument("--sam3-code-dir", type=str, default="", help="Override UltraSAM3/code path.")
    parser.add_argument("--sam3-config", type=str, default="", help="Override UltraSAM3/config/config.yaml path.")
    parser.add_argument("--bpe-path", type=str, default="", help="Override BPE vocab path.")
    parser.add_argument("--output-dir", type=str, default="", help="Override output root directory.")
    parser.add_argument("--batch-size", type=int, default=0, help="Override training batch size.")
    parser.add_argument("--grad-accum-steps", type=int, default=0, help="Override gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=0.0, help="Override base learning rate.")
    parser.add_argument("--backbone-lr", type=float, default=0.0, help="Override vision backbone LR.")
    parser.add_argument("--text-lr", type=float, default=0.0, help="Override text backbone LR.")
    parser.add_argument("--num-workers", type=int, default=-1, help="Override DataLoader num_workers.")
    parser.add_argument("--seed", type=int, default=-1, help="Override random seed.")
    parser.add_argument("--amp", type=str2bool, default=None, help="Override AMP enabled flag.")
    parser.add_argument("--amp-dtype", type=str, default="", help="Override AMP dtype: bfloat16 or float16.")
    parser.add_argument("--mask-source", type=str, default="", help="Override mask extraction: semantic, top1, or threshold.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=str, default="", help="Resume training from a last.pt checkpoint.")
    parser.add_argument("--smoke-test", action="store_true", help="Run the 1-batch 8-point verification test and exit.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip the automatic 1-batch preflight check.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = copy.deepcopy(load_config(args.config))

    exp_cfg = cfg.get("experiment", {})
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    paths_cfg = cfg["paths"]

    dataset_name = normalize_dataset_name(args.dataset or exp_cfg.get("dataset", "BUS-BRA"))
    augment = bool(args.augment) if args.augment is not None else bool(exp_cfg.get("augment", False))
    mode = "with-aug" if augment else "no-aug"
    epochs = int(args.epochs) if args.epochs > 0 else int(train_cfg.get("epochs", 35))

    seed = args.seed if args.seed >= 0 else int(train_cfg.get("seed", 42))
    set_seed(seed)

    batch_size = args.batch_size if args.batch_size > 0 else int(train_cfg.get("batch_size", 2))
    grad_accum = args.grad_accum_steps if args.grad_accum_steps > 0 else int(train_cfg.get("grad_accum_steps", 4))
    num_workers = args.num_workers if args.num_workers >= 0 else int(train_cfg.get("num_workers", 4))
    lr = args.lr if args.lr > 0 else float(train_cfg.get("lr", 1e-5))
    backbone_lr = args.backbone_lr if args.backbone_lr > 0 else float(train_cfg.get("backbone_lr", 2e-6))
    text_lr = args.text_lr if args.text_lr > 0 else float(train_cfg.get("text_lr", 1e-6))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    min_lr = float(train_cfg.get("min_lr", 1e-7))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 0.1))
    req_amp = bool(args.amp) if args.amp is not None else bool(train_cfg.get("amp", True))
    req_amp_dtype = args.amp_dtype or str(train_cfg.get("amp_dtype", "bfloat16"))
    save_every = int(train_cfg.get("save_every", 5))
    mask_threshold = float(model_cfg.get("mask_threshold", 0.5))
    mask_source = args.mask_source or str(model_cfg.get("mask_source", "semantic"))
    eval_at_original_res = bool(model_cfg.get("eval_at_original_res", True))
    empty_hd95_mode = str(model_cfg.get("empty_hd95_mode", "nan"))

    sam3_code_dir = args.sam3_code_dir or paths_cfg.get("sam3_code_dir")
    sam3_config = args.sam3_config or paths_cfg.get("sam3_config")
    bpe_path = args.bpe_path or paths_cfg.get("bpe_path")
    checkpoint_path = args.checkpoint or paths_cfg.get("checkpoint_path")
    output_root = Path(args.output_dir or paths_cfg.get("output_dir", "./outputs"))

    run_dir = output_root / dataset_name / mode
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / "training.log")

    device = torch.device(args.device)
    use_amp, amp_dtype, use_scaler = resolve_amp_settings(device, req_amp, req_amp_dtype, logger)

    logger.info("=== UltraSAM3 Fine-Tuning ===")
    logger.info(f"Config  : {args.config}")
    logger.info(f"Dataset : {dataset_name} (prompt: {cfg['datasets'][dataset_name]['prompt']!r})")
    logger.info(f"Mode    : {mode} (augment={augment})")
    logger.info(f"Epochs  : {epochs} | batch_size={batch_size} | grad_accum={grad_accum} (eff={batch_size * grad_accum})")
    logger.info(f"AMP     : enabled={use_amp}, dtype={amp_dtype}, grad_scaler={use_scaler}")
    logger.info(f"MaskSrc : {mask_source} | Seed: {seed}")
    logger.info(f"Device  : {device}")
    logger.info(f"Output  : {run_dir}")

    # Build datasets (augmentation strictly enabled ONLY on train split when augment=True).
    train_ds = build_dataset(dataset_name, cfg, split="train", augment=augment, data_root_override=args.data_root)
    val_ds = build_dataset(dataset_name, cfg, split="val", augment=False, data_root_override=args.data_root)
    test_ds = build_dataset(dataset_name, cfg, split="test", augment=False, data_root_override=args.data_root)
    logger.info(f"Splits  : train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    # Instantiate official UltraSAM3 model + official Sam3LossWrapper.
    wrapper = UltraSAM3Wrapper(
        sam3_code_dir=sam3_code_dir,
        sam3_config=sam3_config,
        bpe_path=bpe_path,
        checkpoint_path=checkpoint_path,
        use_hydra_config=bool(model_cfg.get("use_hydra_config", False)),
        enable_segmentation=bool(model_cfg.get("enable_segmentation", True)),
        use_semantic_seg=bool(model_cfg.get("use_semantic_seg", True)),
        mask_source=mask_source,
        score_threshold=float(model_cfg.get("score_threshold", 0.5)),
        freeze_vision_backbone=bool(model_cfg.get("freeze_vision_backbone", False)),
        freeze_text_backbone=bool(model_cfg.get("freeze_text_backbone", True)),
        strict_checkpoint=bool(model_cfg.get("strict_checkpoint", True)),
        require_checkpoint=True,
        loss_cfg=cfg.get("loss", {}),
        device=str(device),
    )

    param_stats = wrapper.get_trainable_param_stats()
    logger.info(
        f"Params  : total={param_stats['total_params']:,}, "
        f"trainable={param_stats['trainable_params']:,}, "
        f"frozen={param_stats['frozen_params']:,}"
    )

    # Optional standalone smoke test OR automatic 1-batch preflight verification.
    preflight_report: Optional[Dict[str, Any]] = None
    if args.smoke_test or (bool(train_cfg.get("run_preflight_check", True)) and not args.skip_preflight and not args.resume):
        preflight_report = run_one_batch_preflight(
            wrapper=wrapper,
            loader=train_loader,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            use_scaler=use_scaler,
            max_grad_norm=max_grad_norm,
            logger=logger,
            restore_weights_after=True,
        )
        if args.smoke_test:
            return

    # Save resolved config & experiment metadata.
    with (run_dir / "config_used.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "dataset": dataset_name,
                "mode": mode,
                "augment": augment,
                "epochs": epochs,
                "seed": seed,
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum,
                "lr": lr,
                "backbone_lr": backbone_lr,
                "text_lr": text_lr,
                "amp": use_amp,
                "amp_dtype": amp_dtype,
                "mask_source": mask_source,
                "config": cfg,
            },
            f,
            sort_keys=False,
        )

    metadata = {
        "experiment": f"{dataset_name}_{mode}",
        "dataset": dataset_name,
        "mode": mode,
        "augment": augment,
        "epochs": epochs,
        "seed": seed,
        "cli_args": vars(args),
        "environment": collect_environment_metadata(sam3_code_dir),
        "param_stats": param_stats,
        "checkpoint_report": wrapper.checkpoint_report,
        "preflight_report": preflight_report,
        "dataset_audit": {
            "train": train_ds.audit,
            "val": val_ds.audit,
            "test": test_ds.audit,
        },
    }
    with (run_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    param_groups = wrapper.get_param_groups(
        lr=lr,
        backbone_lr=backbone_lr,
        text_lr=text_lr,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_epochs=epochs,
        warmup_epochs=warmup_epochs,
        min_lr=min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_val_dice = -1.0
    history_path = run_dir / "history.csv"
    best_ckpt_path = ckpt_dir / "best.pt"
    last_ckpt_path = ckpt_dir / "last.pt"

    if args.resume:
        resume_path = Path(args.resume).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        wrapper.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "rng_states" in ckpt:
            restore_rng_states(ckpt["rng_states"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt.get("best_val_dice", -1.0))
        logger.info(
            f"Resumed from {resume_path} (last epoch={ckpt['epoch']}, "
            f"next epoch={start_epoch}, best_val_dice={best_val_dice:.4f})"
        )
    else:
        with history_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "lr",
                    "train_loss",
                    "train_dice",
                    "train_iou",
                    "val_loss",
                    "val_dice",
                    "val_iou",
                    "epoch_time_s",
                ]
            )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_dice, train_iou = train_one_epoch(
            wrapper=wrapper,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            total_epochs=epochs,
            grad_accum_steps=grad_accum,
            max_grad_norm=max_grad_norm,
            mask_threshold=mask_threshold,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        val_loss, val_dice, val_iou = evaluate_validation(
            wrapper=wrapper,
            loader=val_loader,
            device=device,
            mask_threshold=mask_threshold,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            desc=f"Val   [{epoch:02d}/{epochs:02d}]",
        )
        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} train_dice={train_dice:.4f} train_iou={train_iou:.4f} | "
            f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f}"
        )

        with history_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    f"{current_lr:.8e}",
                    f"{train_loss:.6f}",
                    f"{train_dice:.6f}",
                    f"{train_iou:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_dice:.6f}",
                    f"{val_iou:.6f}",
                    f"{elapsed:.2f}",
                ]
            )

        # Model selection strictly on validation Dice (never test).
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            save_checkpoint(
                path=best_ckpt_path,
                epoch=epoch,
                dataset_name=dataset_name,
                mode=mode,
                augment=augment,
                val_loss=val_loss,
                val_dice=val_dice,
                val_iou=val_iou,
                best_val_dice=best_val_dice,
                wrapper=wrapper,
                include_resume_state=False,
            )
            logger.info(f"  -> Saved new best checkpoint: {best_ckpt_path} (val_dice={val_dice:.4f})")

        # Save latest checkpoint every epoch for lossless resuming.
        save_checkpoint(
            path=last_ckpt_path,
            epoch=epoch,
            dataset_name=dataset_name,
            mode=mode,
            augment=augment,
            val_loss=val_loss,
            val_dice=val_dice,
            val_iou=val_iou,
            best_val_dice=best_val_dice,
            wrapper=wrapper,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            include_resume_state=True,
        )

        if epoch % save_every == 0:
            periodic_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(
                path=periodic_path,
                epoch=epoch,
                dataset_name=dataset_name,
                mode=mode,
                augment=augment,
                val_loss=val_loss,
                val_dice=val_dice,
                val_iou=val_iou,
                best_val_dice=best_val_dice,
                wrapper=wrapper,
                include_resume_state=False,
            )
            logger.info(f"  -> Saved periodic checkpoint: {periodic_path}")

    # Evaluate best checkpoint on held-out test split ONLY after training completes.
    if bool(train_cfg.get("eval_test_after_train", True)) and best_ckpt_path.is_file():
        logger.info(f"\nLoading best validation checkpoint for final test evaluation: {best_ckpt_path}")
        wrapper.load_checkpoint(str(best_ckpt_path), strict=True)
        test_summary, test_records = evaluate_test_full(
            wrapper=wrapper,
            loader=test_loader,
            device=device,
            mask_threshold=mask_threshold,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            empty_hd95_mode=empty_hd95_mode,
            eval_at_original_res=eval_at_original_res,
            mask_source=mask_source,
            desc="Test",
        )
        save_per_image_metrics_csv(test_records, run_dir / "per_image_metrics_test.csv")
        logger.info(
            f"Final Test ({dataset_name} | {mode}): "
            f"Dice={test_summary['dice']:.4f} | "
            f"IoU={test_summary['iou']:.4f} | "
            f"Sens={test_summary['sensitivity']:.4f} | "
            f"Spec={test_summary['specificity']:.4f} | "
            f"HD95={test_summary['hd95']:.2f}px (nan={test_summary['hd95_nan']})"
        )

        results_path = output_root / "results.json"
        all_results = update_results_file(
            results_path=results_path,
            dataset=dataset_name,
            mode=mode,
            metrics=test_summary,
            split="test",
            checkpoint=str(best_ckpt_path),
            resolution_mode="original" if eval_at_original_res else "resized",
        )
        logger.info("\n" + format_comparison_table(all_results))


if __name__ == "__main__":
    main()

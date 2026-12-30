"""Evaluation script for fine-tuned official UltraSAM3 checkpoints.

Computes all 5 required segmentation metrics:
  - Dice coefficient
  - Intersection over Union (IoU)
  - Sensitivity (Recall / TPR)
  - Specificity (TNR)
  - Hausdorff Distance 95 (HD95, in pixels)

Examples:
    # Evaluate one experiment config's best checkpoint:
    python eval.py --config configs/bus_bra_no_aug.yaml --split test

    # Evaluate a specific checkpoint explicitly:
    python eval.py --dataset BUS-BRA --augment False \
        --checkpoint outputs/BUS-BRA/no-aug/checkpoints/best.pt --split test --save-preds

    # Evaluate all available best.pt checkpoints across all 6 runs:
    python eval.py --all --split test
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from models.ultrasam3_wrapper import UltraSAM3Wrapper
from train import (
    build_dataset,
    evaluate_test_full,
    load_config,
    normalize_dataset_name,
    str2bool,
)
from utils.metrics import (
    DATASET_ORDER,
    MODE_ORDER,
    format_comparison_table,
    load_results_file,
    save_per_image_metrics_csv,
    update_results_file,
)


@torch.no_grad()
def evaluate_checkpoint(
    dataset_name: str,
    mode: str,
    checkpoint_path: Path,
    cfg: Dict[str, Any],
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    data_root_override: str = "",
    sam3_code_dir_override: str = "",
    sam3_config_override: str = "",
    bpe_path_override: str = "",
    mask_source_override: str = "",
    save_preds: bool = False,
    output_root: Path = Path("./outputs"),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model_cfg = cfg["model"]
    paths_cfg = cfg["paths"]
    train_cfg = cfg["training"]

    use_amp = bool(train_cfg.get("amp", True)) and (device.type == "cuda")
    amp_dtype = str(train_cfg.get("amp_dtype", "bfloat16"))
    if use_amp and amp_dtype.lower() == "bfloat16" and not torch.cuda.is_bf16_supported():
        amp_dtype = "float16"
    mask_threshold = float(model_cfg.get("mask_threshold", 0.5))
    mask_source = mask_source_override or str(model_cfg.get("mask_source", "semantic"))
    eval_at_original_res = bool(model_cfg.get("eval_at_original_res", True))
    empty_hd95_mode = str(model_cfg.get("empty_hd95_mode", "nan"))

    dataset = build_dataset(
        dataset_name=dataset_name,
        cfg=cfg,
        split=split,
        augment=False,  # Never augment during evaluation.
        data_root_override=data_root_override,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    wrapper = UltraSAM3Wrapper(
        sam3_code_dir=sam3_code_dir_override or paths_cfg.get("sam3_code_dir"),
        sam3_config=sam3_config_override or paths_cfg.get("sam3_config"),
        bpe_path=bpe_path_override or paths_cfg.get("bpe_path"),
        checkpoint_path=str(checkpoint_path),
        use_hydra_config=bool(model_cfg.get("use_hydra_config", False)),
        enable_segmentation=bool(model_cfg.get("enable_segmentation", True)),
        use_semantic_seg=bool(model_cfg.get("use_semantic_seg", True)),
        mask_source=mask_source,
        score_threshold=float(model_cfg.get("score_threshold", 0.5)),
        freeze_vision_backbone=True,
        freeze_text_backbone=True,
        strict_checkpoint=bool(model_cfg.get("strict_checkpoint", True)),
        require_checkpoint=True,
        loss_cfg=cfg.get("loss", {}),
        device=str(device),
    )
    pred_dir = (output_root / dataset_name / mode / f"preds_{split}") if save_preds else None
    summary, records = evaluate_test_full(
        wrapper=wrapper,
        loader=loader,
        device=device,
        mask_threshold=mask_threshold,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        empty_hd95_mode=empty_hd95_mode,
        eval_at_original_res=eval_at_original_res,
        mask_source=mask_source,
        save_preds_dir=pred_dir,
        desc=f"Eval {dataset_name} ({mode}, {split})",
    )
    save_per_image_metrics_csv(
        records, output_root / dataset_name / mode / f"per_image_metrics_{split}.csv"
    )
    return summary, records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate UltraSAM3 fine-tuned checkpoints.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--dataset", type=str, default="", help="BUS-BRA, MMOTU (OTU_2d), or TN3K.")
    parser.add_argument(
        "--augment",
        type=str2bool,
        default=None,
        help="Select no-aug (False) or with-aug (True) run directory.",
    )
    parser.add_argument("--checkpoint", type=str, default="", help="Explicit path to checkpoint (.pt).")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all available best.pt checkpoints across all 3 datasets x 2 modes.",
    )
    parser.add_argument("--split", type=str, default="test", choices=("val", "test"))
    parser.add_argument("--data-root", type=str, default="", help="Override dataset root path.")
    parser.add_argument("--sam3-code-dir", type=str, default="", help="Override UltraSAM3/code path.")
    parser.add_argument("--sam3-config", type=str, default="", help="Override UltraSAM3/config/config.yaml path.")
    parser.add_argument("--bpe-path", type=str, default="", help="Override BPE vocab path.")
    parser.add_argument("--mask-source", type=str, default="", help="Override mask extraction: semantic, top1, or threshold.")
    parser.add_argument("--output-dir", type=str, default="", help="Override output directory.")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size.")
    parser.add_argument("--num-workers", type=int, default=-1, help="Override DataLoader num_workers.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-preds", action="store_true", help="Save predicted binary masks & error maps.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    exp_cfg = cfg.get("experiment", {})

    output_root = Path(args.output_dir or cfg["paths"].get("output_dir", "./outputs"))
    results_path = output_root / "results.json"
    device = torch.device(args.device)

    batch_size = args.batch_size if args.batch_size > 0 else int(cfg["training"].get("batch_size", 2))
    num_workers = args.num_workers if args.num_workers >= 0 else int(cfg["training"].get("num_workers", 4))

    jobs: List[Tuple[str, str, Path]] = []
    if args.all:
        for ds in DATASET_ORDER:
            for mode in MODE_ORDER:
                ckpt = output_root / ds / mode / "checkpoints" / "best.pt"
                if ckpt.is_file():
                    jobs.append((ds, mode, ckpt))
                else:
                    print(f"[Skip] Missing checkpoint: {ckpt}")
        if not jobs:
            print("No checkpoints found under outputs/. Printing current table:")
            print(format_comparison_table(load_results_file(results_path)))
            return
    else:
        ds_raw = args.dataset or exp_cfg.get("dataset", "")
        if not ds_raw:
            raise ValueError("Provide --dataset <BUS-BRA|MMOTU|TN3K>, --config <exp.yaml>, or --all.")
        ds_name = normalize_dataset_name(ds_raw)
        if args.augment is not None:
            mode = "with-aug" if args.augment else "no-aug"
        elif "augment" in exp_cfg:
            mode = "with-aug" if bool(exp_cfg["augment"]) else "no-aug"
        else:
            mode = "no-aug"
        ckpt_path = (
            Path(args.checkpoint)
            if args.checkpoint
            else output_root / ds_name / mode / "checkpoints" / "best.pt"
        )
        jobs.append((ds_name, mode, ckpt_path))

    all_results = load_results_file(results_path)
    for ds_name, mode, ckpt_path in jobs:
        summary, _ = evaluate_checkpoint(
            dataset_name=ds_name,
            mode=mode,
            checkpoint_path=ckpt_path,
            cfg=cfg,
            split=args.split,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            data_root_override=args.data_root,
            sam3_code_dir_override=args.sam3_code_dir,
            sam3_config_override=args.sam3_config,
            bpe_path_override=args.bpe_path,
            mask_source_override=args.mask_source,
            save_preds=args.save_preds,
            output_root=output_root,
        )
        print(
            f"[{ds_name} | {mode} | {args.split}] "
            f"Dice={summary['dice']:.4f} | "
            f"IoU={summary['iou']:.4f} | "
            f"Sens={summary['sensitivity']:.4f} | "
            f"Spec={summary['specificity']:.4f} | "
            f"HD95={summary['hd95']:.2f}px (nan={summary['hd95_nan']})"
        )
        eval_at_orig = bool(cfg["model"].get("eval_at_original_res", True))
        all_results = update_results_file(
            results_path=results_path,
            dataset=ds_name,
            mode=mode,
            metrics=summary,
            split=args.split,
            checkpoint=str(ckpt_path),
            resolution_mode="original" if eval_at_orig else "resized",
        )

    print("\n" + format_comparison_table(all_results))


if __name__ == "__main__":
    main()

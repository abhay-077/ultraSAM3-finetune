"""Quick pre-flight checker for environment, official UltraSAM3 repo, checkpoint, and datasets."""

import argparse
from pathlib import Path
import sys

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def check_path(label: str, path_str: str, is_dir: bool = False) -> bool:
    p = Path(path_str).expanduser()
    ok = p.is_dir() if is_dir else p.is_file()
    status = "OK" if ok else "MISSING"
    print(f"  [{status:<7}] {label:<24} -> {p}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify workstation setup for UltraSAM3 fine-tuning.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    datasets = cfg["datasets"]

    print("=== Environment ===")
    print(f"  Python : {sys.version.split()[0]}")
    print(f"  PyTorch: {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU    : {torch.cuda.get_device_name(0)} ({props.total_memory / 1024**3:.1f} GB VRAM, bf16={torch.cuda.is_bf16_supported()})")

    for pkg in ("albumentations", "cv2", "scipy", "timm", "hydra", "omegaconf", "triton", "torchmetrics", "ftfy"):
        try:
            m = __import__(pkg)
            print(f"  [OK     ] {pkg:<16} {getattr(m, '__version__', 'installed')}")
        except Exception as exc:
            print(f"  [MISSING] {pkg:<16} ({exc})")

    print("\n=== Official UltraSAM3 Paths ===")
    check_path("sam3_code_dir", paths["sam3_code_dir"], is_dir=True)
    check_path("sam3_config", paths["sam3_config"], is_dir=False)
    check_path("bpe_path", paths["bpe_path"], is_dir=False)
    check_path("checkpoint_path", paths["checkpoint_path"], is_dir=False)

    print("\n=== Dataset Paths ===")
    for name, ds_cfg in datasets.items():
        check_path(name, ds_cfg["root"], is_dir=True)


if __name__ == "__main__":
    main()

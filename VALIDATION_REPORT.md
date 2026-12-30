# UltraSAM3_finetune — Validation & Transfer Report

**Date:** 2026-12-27  
**Target Workstation:** NVIDIA GPU with >= 24 GB VRAM (Python 3.10/3.11, CUDA 12.1/12.4)

---

## 1. Corrections & Additions Completed

1. **Native-Resolution HD95 & Evaluation Fix (`train.py`, `eval.py`, `config.yaml`, `configs/*.yaml`)**:
   - **Finding**: `utils/metrics.py` documented `eval_at_original_res=True` (native pixels) and `per_image_metrics_<split>.csv` included `eval_h`/`eval_w` columns, but `train.py:evaluate_test_full` and `eval.py:evaluate_checkpoint` previously evaluated against the `1008×1008` resized `masks` tensor and left `eval_h`/`eval_w` empty.
   - **Fix**: Added `model.eval_at_original_res: true` to `config.yaml` and all 6 `configs/*.yaml`. Updated `evaluate_test_full` in `train.py` (reused by `eval.py` without duplication) to bilinearly resize `pred_logits` back to each image's native `(orig_h, orig_w)` and evaluate all 5 metrics (`Dice`, `IoU`, `Sensitivity`, `Specificity`, `HD95`) against the native-resolution binary ground-truth mask, populating `eval_h` and `eval_w` in `per_image_metrics_<split>.csv` and `resolution_mode: "original"` in `results.json`.
2. **Official `sam3` Runtime Dependencies (`requirements.txt`)**:
   - Verified against cloned `zhuqh19/UltraSAM3` (`UltraSAM3/code`). `sam3/__init__.py` unconditionally imports `sam3.train.data.sam3_image_dataset`, which requires `decord`, `pycocotools`, `scikit-image`, and `scikit-learn`. Added `decord>=0.6.0`, `scikit-image>=0.22.0`, and `scikit-learn>=1.3.0` to `requirements.txt`.
3. **Pretraining Dataset Overlap Investigation (`README.md`)**:
   - Inspected `UltraSAM3/README.md`, `UltraSAM3/config/config.yaml`, and `convert_bus_bra_to_coco.py`, `convert_otu_to_coco.py`, `convert_tn3k_to_coco.py`. Confirmed that **BUS-BRA**, **MMOTU (`OTU_2d`)**, and **TN3K** are all part of UltraSAM3's 37-dataset pretraining corpus under 80/20 random splits (`random_state=42`). Documented this in `README.md` along with why the primary `no-aug` vs. `with-aug` comparison remains internally valid.
4. **Test Suite Updates (`tests/test_augmentation.py`, `tests/test_metrics.py`)**:
   - Updated `test_exact_augmentation_spec` for `albumentations==2.0.8` (`ShiftScaleRotate.scale_limit` stored internally as `(0.9, 1.1)`).
   - Updated `test_geometric_sync_and_binary_mask_integrity` to allow `(160, 128)` shapes when `RandomRotate90` rotates a `(128, 160)` image by 90°/270°.
   - Added `test_evaluate_test_full_native_vs_resized` verifying native-resolution vs. resized evaluation and `eval_h`/`eval_w` recording.

---

## 2. Validation Results (Observed Locally)

| Check | Command | Result | Notes |
|---|---|---|---|
| **Python Syntax** | `.venv/bin/python -m py_compile train.py eval.py models/ultrasam3_wrapper.py datasets/*.py utils/*.py scripts/prepare_check.py tests/*.py` | **PASSED** (`SYNTAX_OK`) | All source and test files compile cleanly. |
| **YAML Configs** | Validated `config.yaml` + all 6 `configs/*.yaml` | **PASSED** (7/7) | All 6 experiment configs have `epochs: 35`, `eval_at_original_res: true`, matching seeds (`42`). |
| **Unit & API Tests** | `ULTRASAM3_CODE_DIR=./UltraSAM3/code .venv/bin/python -m pytest -v` | **18 PASSED, 1 SKIPPED** | `test_official_sam3_api_signatures` PASSED against `UltraSAM3/code`. `test_local_busbra_if_present` skipped (local BUS-BRA dataset not present). |
| **Setup Check** | `.venv/bin/python scripts/prepare_check.py --config config.yaml` | **PASSED** (deps + repo) | All Python dependencies and `UltraSAM3/code` paths `[OK]`. `weights/UltraSAM3.pt` and `data/*` are not present locally. |
| **GPU Smoke Test** | Instantiated `UltraSAM3Wrapper` on `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`3.73 GiB` VRAM) | **Model Instantiated; Forward OOM on 4 GB VRAM** | `840,509,750` total params (`486,785,078` trainable, `353,724,672` frozen) loaded onto CUDA; 1008×1008 forward pass raised `torch.OutOfMemoryError` (`3.71 GiB / 3.73 GiB` used). |
| **Full 6-Run Training** | — | **NOT RUN LOCALLY** | Requires >= 24 GB VRAM GPU workstation, `UltraSAM3.pt`, and datasets. No training metrics are fabricated. |

---

## 3. Workstation Execution Checklist

1. **Create environment & install dependencies** (Python 3.10 or 3.11 + CUDA PyTorch):
   ```bash
   conda create -n ultrasam3 python=3.10 -y
   conda activate ultrasam3
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
   pip install -r requirements.txt
   ```
2. **Download official `UltraSAM3.pt` weights** (if `UltraSAM3/` is already included, only weights are needed):
   ```bash
   mkdir -p weights
   huggingface-cli download zhuqh19/UltraSAM3 UltraSAM3.pt --local-dir ./weights
   ```
3. **Prepare datasets under `./data/`** (`BUS-BRA`, `MMOTU/OTU_2d`, `TN3K` — see `README.md` Section 3) and verify:
   ```bash
   python scripts/prepare_check.py --config config.yaml
   ULTRASAM3_CODE_DIR=./UltraSAM3/code pytest -v
   ```
4. **Run 1-batch 8-point GPU smoke test**:
   ```bash
   python train.py --config configs/bus_bra_no_aug.yaml --smoke-test
   ```
5. **Run all 6 experiments (35 epochs each = 210 total epochs)**:
   ```bash
   python train.py --config configs/bus_bra_no_aug.yaml
   python train.py --config configs/bus_bra_with_aug.yaml
   python train.py --config configs/mmotu_no_aug.yaml
   python train.py --config configs/mmotu_with_aug.yaml
   python train.py --config configs/tn3k_no_aug.yaml
   python train.py --config configs/tn3k_with_aug.yaml
   # Or sequentially:
   BATCH_SIZE=2 GRAD_ACCUM=4 bash scripts/run_all_experiments.sh
   ```
6. **Evaluate all 6 best checkpoints on held-out test splits**:
   ```bash
   python eval.py --all --split test
   ```

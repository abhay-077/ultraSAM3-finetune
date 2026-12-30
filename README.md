# UltraSAM3 Fine-Tuning (No-Aug vs. With-Aug)

Complete, audited, and reproducible PyTorch project for fine-tuning the **official UltraSAM3** foundation model (no alternative architectures) on three ultrasound segmentation datasets, each trained **without** and **with** the exact specified augmentation pipeline for **35 epochs per run** (6 experiments, **210 total dataset-specific epochs**).

| Dataset | Anatomical Target | Official Text Prompt | Experiments (35 epochs each) |
|---|---|---|---|
| **BUS-BRA** | Breast lesions | `"breast lesion"` | `no-aug`, `with-aug` |
| **MMOTU (`OTU_2d` only)** | Ovarian tumors | `"ovarian tumor"` | `no-aug`, `with-aug` |
| **TN3K** | Thyroid nodules | `"thyroid nodule"` | `no-aug`, `with-aug` |

Official UltraSAM3 references:
- Repository: <https://github.com/zhuqh19/UltraSAM3> (verified against commit `7ab334166fee7f87cf47a213d97731ad482dad3f`)
- Pretrained weights: <https://huggingface.co/zhuqh19/UltraSAM3> (`UltraSAM3.pt`)

---

## Project Structure

```text
UltraSAM3_finetune/
├── configs/
│   ├── bus_bra_no_aug.yaml       # Experiment 1/6 (35 epochs)
│   ├── bus_bra_with_aug.yaml     # Experiment 2/6 (35 epochs)
│   ├── mmotu_no_aug.yaml         # Experiment 3/6 (35 epochs)
│   ├── mmotu_with_aug.yaml       # Experiment 4/6 (35 epochs)
│   ├── tn3k_no_aug.yaml          # Experiment 5/6 (35 epochs)
│   └── tn3k_with_aug.yaml        # Experiment 6/6 (35 epochs)
├── datasets/
│   ├── __init__.py
│   ├── common.py                 # Grayscale RGB I/O, auto mask thresholding, leakage checks
│   ├── bus_bra.py                # BUS-BRA patient-grouped loader ("breast lesion")
│   ├── mmotu.py                  # MMOTU OTU_2d-only loader ("ovarian tumor")
│   └── tn3k.py                   # TN3K loader preserving official test split ("thyroid nodule")
├── models/
│   ├── __init__.py
│   └── ultrasam3_wrapper.py      # Official UltraSAM3 model, strict ckpt loader & Sam3LossWrapper
├── utils/
│   ├── __init__.py
│   ├── metrics.py                # Dice, IoU, Sensitivity, Specificity, HD95 & comparison tables
│   └── transforms.py             # Exact train_transform & official 1008x1008 preprocessing
├── scripts/
│   ├── prepare_check.py          # Workstation environment, weights & dataset checker
│   └── run_all_experiments.sh    # Runs all 6 experiments + unified evaluation
├── tests/
│   ├── test_augmentation.py
│   ├── test_datasets.py
│   ├── test_metrics.py
│   └── test_model_and_wrapper.py
├── config.yaml                   # Base configuration template
├── train.py                      # Fine-tuning script (preflight, resume, val selection, test eval)
├── eval.py                       # Evaluation script (all 5 metrics + per-image CSV + error maps)
├── requirements.txt              # Pinned compatible dependencies
└── README.md
```

---

## Key Corrections Applied (vs. Original Archive)

Auditing the original code directly against `zhuqh19/UltraSAM3` revealed and fixed the following **critical bugs**:

1. **Fatal loss input type mismatch (`models/ultrasam3_wrapper.py`)**:
   `Sam3LossWrapper.forward` expects `find_targets` to be a list of dicts produced by `model.back_convert(find_target)`, **not** `[BatchedFindTarget]`. Passing the dataclass crashed with `TypeError: 'BatchedFindTarget' object is not subscriptable`. Fixed to call `self.model.back_convert(find_target)`.
2. **Fatal single-GPU distributed crash (`Sam3LossWrapper`)**:
   `Sam3LossWrapper` defaults to `normalization="global"`, which calls `torch.distributed.all_reduce`. Fixed to use `normalization="local"` when not running distributed DDP, and `"global"` only when `world_size > 1`.
3. **Catastrophic target `object_ids_padded` bug (`IABCEMdetr`)**:
   The original wrapper filled `object_ids_padded` with **all `-1`s**. Official `IABCEMdetr.get_loss` defines visible GT boxes using `(object_ids_padded >= 0) & (w > 0) & (h > 0)`, so all `-1`s silently zeroed out classification loss (`loss_ce`) and trained `presence_logit_dec` to predict `0` for every foreground lesion! Fixed to populate `object_ids` / `object_ids_padded` with `0` for valid objects and `-1` **only** for padding.
4. **Mismatched `SemanticSegCriterion` & `Sam3LossWrapper` settings**:
   Aligned with official `UltraSAM3/config/config.yaml`: `presence_head=True`, `presence_loss=False` (because `build_sam3_image_model` builds `UniversalSegmentationHead(..., presence_head=False)` while the decoder handles `presence_logit_dec`), `focal=True`, `focal_alpha=0.6`, `focal_gamma=2.0`, `downsample=False`, `weight_semantic_seg=20.0`, `weight_semantic_dice=30.0`, `weight_semantic_presence=1.0`, `use_o2m_matcher_on_o2m_aux=False`, `scale_by_find_batch_size=True`.
5. **Broken Hydra config path (`use_hydra_config=True`)**:
   Official `config/config.yaml` defines `trainer.loss` as a dict (`{all: Sam3LossWrapper, default: DummyLoss}`). Fixed to instantiate `trainer.loss.all` specifically.
6. **Strict checkpoint verification**:
   Replaced silent `load_state_dict(..., strict=False)` with a full report (total/matched/missing/unexpected/shape mismatches) that **fails loudly** on shape mismatches, zero matches, or critical missing keys. Random initialization is rejected.
7. **Target dataclass types**:
   Fixed `FindStage.input_boxes_label` (`bool`), `input_points` (`(0, B, 257)`), `BatchedFindTarget.semantic_segments` (`bool`), `repeated_boxes`, deduplicated `find_text_batch`/`text_ids`, and `BatchedInferenceMetadata`.
8. **Missing 8-point preflight verification, validation loss, resuming, and metrics**:
   Added standalone `--smoke-test` (and automatic pre-training check), `val_loss` via `forward_val`, lossless `--resume` (`last.pt` includes optimizer/scheduler/scaler/RNG states), `metadata.json`, `training.log`, and full **Sensitivity, Specificity, and HD95** metrics alongside Dice & IoU.
9. **Dataset integrity & leakage hardening**:
   Added `datasets/common.py`, strict `OTU_3d` rejection in `datasets/mmotu.py`, JPEG-noise-safe `> 127` mask thresholding matching official `convert_tn3k_to_coco.py`, missing/duplicate/invalid reporting, and explicit split disjointness assertions.
10. **Six independent configs, `__init__.py` files, pinned `requirements.txt`, and pytest suite**.

---

## 1. Environment Installation (GPU Workstation)

**Recommended workstation specs:**
- Python **3.10 or 3.11** (official SAM3 `pyproject.toml` supports 3.8–3.12)
- CUDA **12.1 or 12.4**
- NVIDIA GPU with **>= 24 GB VRAM** (e.g., A100 40/80GB, H100, L40S, RTX 3090/4090) for full 1008×1008 fine-tuning.
- **Note on laptop testing (4 GB VRAM, 16 GB RAM):** Too small for full UltraSAM3 (ViT-L/14 @ 1008×1008) fine-tuning. Use the laptop for unit tests (`pytest`), dataset checks, and code editing; run the 6 full training experiments on the GPU workstation.

```bash
conda create -n ultrasam3 python=3.10 -y
conda activate ultrasam3

# 1. Install PyTorch matching your workstation CUDA version first (example: CUDA 12.1)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2. Install pinned project + official SAM3 dependencies
pip install -r requirements.txt
```

> **Important package notes:**
> - `albumentations>=2.0.0` is **required** for `A.GaussNoise(std_range=(0.01, 0.03), p=0.2)`.
> - `triton>=3.0.0` (Linux CUDA) is **required** by official `sam3/train/loss/sigmoid_focal_loss.py`.
> - `numpy==1.26.4` and `ftfy==6.1.1` match official `UltraSAM3/code/pyproject.toml`.

---

## 2. Download Official UltraSAM3 Code & Pretrained Checkpoint

```bash
# Inside UltraSAM3_finetune/
git clone https://github.com/zhuqh19/UltraSAM3.git

mkdir -p weights
huggingface-cli download zhuqh19/UltraSAM3 UltraSAM3.pt --local-dir ./weights
```

Verify paths and environment:

```bash
python scripts/prepare_check.py --config config.yaml
```

Default paths expected in all 6 configs:
- `paths.sam3_code_dir`: `./UltraSAM3/code`
- `paths.sam3_config`: `./UltraSAM3/config/config.yaml`
- `paths.bpe_path`: `./UltraSAM3/code/assets/bpe_simple_vocab_16e6.txt.gz`
- `paths.checkpoint_path`: `./weights/UltraSAM3.pt`

---

## 3. Dataset Preparation & Split Documentation

Place the three datasets under `./data/` (or override via `--data-root` / config YAML):

```text
data/
├── BUS-BRA/
│   ├── Images/            # e.g., bus_0001-l.png (grayscale uint8)
│   ├── Masks/             # e.g., mask_0001-l.png ({0, 255})
│   └── bus_data.csv       # Official metadata with Case (patient ID)
├── MMOTU/
│   └── OTU_2d/            # STRICTLY OTU_2d (NOT OTU_3d)
│       ├── images/        # e.g., 1.JPG
│       ├── annotations/   # e.g., 1_binary.PNG and/or 1.PNG
│       ├── train_cls.txt  # Official training list
│       └── val_cls.txt    # Official validation list (held out as test)
└── TN3K/
    ├── trainval-image/    # Official trainval images
    ├── trainval-mask/     # Official trainval masks
    ├── test-image/        # Official held-out test images
    └── test-mask/         # Official held-out test masks
```

### Split Integrity Notes (Explicitly Documented)
- **BUS-BRA**: Official `convert_bus_bra_to_coco.py` in `zhuqh19/UltraSAM3` used an image-level 80/20 split, which leaks left/right views of the same patient (`Case`). Our loader performs **patient-level grouping by `bus_data.csv:Case`** (70% train / 15% val / 15% test, `seed=42`) and asserts zero patient and image overlap.
- **MMOTU (`OTU_2d`)**: Strictly refuses `OTU_3d`. Preserves the official `train_cls.txt` / `val_cls.txt` split: `val_cls.txt` is held out strictly as `test`, and `train_cls.txt` is split deterministically (`val_ratio=0.15`, `seed=42`) into `train`/`val`. Note: MMOTU `OTU_2d` provides no patient IDs, so disjointness is enforced at the image level.
- **TN3K**: Official `convert_tn3k_to_coco.py` in `zhuqh19/UltraSAM3` merged `trainval` and `test` before an 80/20 split. To keep test evaluation strictly unbiased, our loader **preserves the official `test-image/` + `test-mask/` split** as held-out `test`, and splits `trainval-*` deterministically (`val_ratio=0.15`, `seed=42`) into `train`/`val`.

### Pretraining Dataset Overlap Analysis (UltraSAM3 vs. Evaluation Splits)
Direct inspection of the official `zhuqh19/UltraSAM3` repository (`README.md`, `config/config.yaml`, and dataset conversion scripts) confirms that **all three target datasets (`BUS-BRA`, `MMOTU / OTU_2d`, and `TN3K`) were included in UltraSAM3's 37-dataset pretraining corpus**:
- **BUS-BRA**: `UltraSAM3/datasets/Breast/Scripts/convert_bus_bra_to_coco.py` used an image-level 80/20 stratified split (`random_state=42`, `stratify=df['Pathology']`) without patient grouping. Because our loader uses a **patient-grouped** 70/15/15 split by `Case`, ~80% of BUS-BRA images (including images from patients in our held-out test split) were in UltraSAM3's pretraining `train/` set.
- **MMOTU (`OTU_2d`)**: `UltraSAM3/datasets/Ovarian/Scripts/convert_otu_to_coco.py` pooled all `OTU_2d/images/` and applied a random 80/20 split (`random_state=42`), ignoring `train_cls.txt`/`val_cls.txt`. Since our loader holds out `val_cls.txt` as `test`, ~80% of `val_cls.txt` images were likely seen during UltraSAM3 pretraining.
- **TN3K**: `UltraSAM3/datasets/Thyroid/Scripts/convert_tn3k_to_coco.py` merged `trainval-*` and `test-*` and applied a random 80/20 split (`random_state=42`). Since our loader preserves official `test-*` as `test`, ~80% of TN3K test images were likely seen during UltraSAM3 pretraining.

**Experimental Validity**: While absolute zero-shot and fine-tuned scores on these three datasets reflect this pretraining overlap, our primary experimental comparison (**`no-aug` vs. `with-aug`**) remains **strictly fair and unconfounded**, as both arms start from the exact same `UltraSAM3.pt` checkpoint, use identical train/val/test splits (`seed=42`), identical 35-epoch schedules, and differ only in training-time Albumentations augmentation.

### Evaluation & HD95 Resolution
- `model.eval_at_original_res: true` (default in all 6 configs): During test/val evaluation (`train.py:evaluate_test_full` and `eval.py`), model mask logits are bilinearly resized from `1008×1008` back to each image's **native resolution `(orig_h, orig_w)`** and compared against the native-resolution binary ground-truth mask.
- This prevents anisotropic aspect-ratio distortion from the 1008×1008 square resize from skewing **HD95**.
- HD95 is reported in **native pixels (`px`)** (not millimeters, as public BUS-BRA, MMOTU, and TN3K releases omit physical pixel spacing). `eval_h`, `eval_w` are recorded per image in `per_image_metrics_<split>.csv`, and `resolution_mode: "original"` is recorded in `results.json`.

### Preprocessing (Matches Official UltraSAM3)
- Direct square resize to **1008 × 1008** (matching official `config/config.yaml` `square: true`, `sizes: 1008` and `Sam3Processor` `v2.Resize(size=(1008, 1008))`).
- Grayscale ultrasound images are converted identically across 3 channels to RGB.
- Image interpolation: bilinear (`cv2.INTER_LINEAR`). Mask interpolation: nearest-neighbor (`cv2.INTER_NEAREST`).
- Masks use `threshold_mode="auto"` (`> 127` when intensity max ≥ 200 to reject JPEG ringing noise; `> 0` for small class-ID maps like `OTU_2d`) and stay strictly binary `{0, 1}`.
- Normalization: divide by 255, then `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`.

---

## 4. Exact Training Augmentation Pipeline

Enabled **only** for `with-aug` configs and **only** on the `train` split inside `__getitem__` **before resizing**:

```python
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Rotate(limit=20, border_mode=cv2.BORDER_CONSTANT, p=0.5),
    A.ShiftScaleRotate(
        shift_limit=0.05,
        scale_limit=0.10,
        rotate_limit=15,
        border_mode=cv2.BORDER_CONSTANT,
        p=0.5
    ),
    A.RandomBrightnessContrast(
        brightness_limit=0.1,
        contrast_limit=0.1,
        p=0.3
    ),
    A.GaussNoise(std_range=(0.01, 0.03), p=0.2)
])
```

Validation and test splits **never** receive random augmentation.

---

## 5. Run Preflight Verification & All 6 Experiments

### Step A: Run automated unit tests (CPU-safe)

```bash
pytest -v
# To also verify official UltraSAM3 dataclass/signature compatibility:
ULTRASAM3_CODE_DIR=./UltraSAM3/code pytest -v
```

### Step B: Run 1-batch 8-point smoke test on the GPU workstation

```bash
python train.py --config configs/bus_bra_no_aug.yaml --smoke-test
```

This verifies: (1) dataset loading, (2) shapes & binary masks, (3) forward pass, (4) target construction (`object_ids_padded`, `semantic_segments`), (5) finite loss, (6) backprop, (7) finite non-zero gradients on trainable parameters, and (8) optimizer step.

### Step C: Run all 6 training experiments (35 epochs each = 210 total epochs)

```bash
# BUS-BRA
python train.py --config configs/bus_bra_no_aug.yaml
python train.py --config configs/bus_bra_with_aug.yaml

# MMOTU (OTU_2d only)
python train.py --config configs/mmotu_no_aug.yaml
python train.py --config configs/mmotu_with_aug.yaml

# TN3K
python train.py --config configs/tn3k_no_aug.yaml
python train.py --config configs/tn3k_with_aug.yaml
```

Or run all six sequentially:

```bash
BATCH_SIZE=2 GRAD_ACCUM=4 bash scripts/run_all_experiments.sh
```

### Resuming an interrupted run

```bash
python train.py --config configs/bus_bra_no_aug.yaml \
  --resume outputs/BUS-BRA/no-aug/checkpoints/last.pt
```

Each experiment saves under `outputs/<DATASET>/<MODE>/`:
- `checkpoints/best.pt` (selected strictly by **validation Dice**)
- `checkpoints/last.pt` (full resume state: model, optimizer, scheduler, scaler, RNG states)
- `checkpoints/epoch_005.pt`, ..., `epoch_035.pt`
- `history.csv` (`epoch, lr, train_loss, train_dice, train_iou, val_loss, val_dice, val_iou, epoch_time_s`)
- `per_image_metrics_test.csv` (per-image Dice, IoU, Sensitivity, Specificity, HD95)
- `config_used.yaml`, `metadata.json`, and `training.log`

---

## 6. Evaluation

```bash
# Evaluate a single experiment on held-out test split (with masks & error maps):
python eval.py --config configs/bus_bra_no_aug.yaml --split test --save-preds

# Evaluate using top-1 instance mask mode (matching official eval_sam3_all_datasets_topconf.py):
python eval.py --config configs/bus_bra_no_aug.yaml --split test --mask-source top1

# Re-evaluate all 6 best checkpoints and print comparison table:
python eval.py --all --split test
```

Outputs a 6-row comparison table covering **Dice**, **IoU**, **Sensitivity**, **Specificity**, and **HD95 (px)** for all three datasets (`no-aug` vs. `with-aug`). Unrun experiments display `-` (no fabricated results).

---

## 7. Memory & Hardware Tuning

- Effective batch size = `batch_size * grad_accum_steps` (default `2 * 4 = 8`).
- On 24 GB GPUs (RTX 3090/4090): start with `--batch-size 1 --grad-accum-steps 8` (or `2 x 4` with `bfloat16`).
- On 40–80 GB GPUs (A100/H100/L40S): `--batch-size 2 --grad-accum-steps 4` or `4 x 2` works smoothly with `bfloat16`.
- Official UltraSAM3 uses `bfloat16` AMP; on older GPUs without native bf16, `train.py` automatically falls back to `float16` + `GradScaler`.

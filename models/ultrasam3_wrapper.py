"""Official UltraSAM3 model, checkpoint, target, and loss wrapper.

Strictly aligned with the official UltraSAM3 codebase:
  - Repository: https://github.com/zhuqh19/UltraSAM3
  - Weights:    https://huggingface.co/zhuqh19/UltraSAM3  (UltraSAM3.pt)

Verified official APIs used directly (no unofficial architectures or losses):
  - Model builder: `sam3.model_builder.build_sam3_image_model`
      (or `hydra.utils.instantiate(cfg.trainer.model)` when use_hydra_config=True).
  - Dataclasses:   `sam3.model.data_misc.{BatchedDatapoint, BatchedFindTarget,
                    BatchedInferenceMetadata, FindStage}`
  - Target conversion: `Sam3Image.back_convert(find_target)`
  - Matchers:      `sam3.train.matcher.{BinaryHungarianMatcherV2, BinaryOneToManyMatcher}`
  - Loss wrapper:  `sam3.train.loss.sam3_loss.Sam3LossWrapper`
  - Loss fns:      `sam3.train.loss.loss_fns.{Boxes, IABCEMdetr, Masks, SemanticSegCriterion}`
  - Processor:     `sam3.model.sam3_image_processor.Sam3Processor`
"""

import dataclasses
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def ensure_sam3_on_path(sam3_code_dir: Optional[str]) -> None:
    """Add UltraSAM3's `code/` directory to sys.path so `import sam3` resolves."""
    if sam3_code_dir:
        code_path = Path(sam3_code_dir).expanduser().resolve()
        if not code_path.is_dir():
            raise FileNotFoundError(
                f"sam3_code_dir does not exist: {code_path}\n"
                "Clone the official repository first:\n"
                "  git clone https://github.com/zhuqh19/UltraSAM3.git"
            )
        code_str = str(code_path)
        if code_str not in sys.path:
            sys.path.insert(0, code_str)

    try:
        import sam3  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Could not import the official `sam3` package from UltraSAM3.\n"
            "Clone https://github.com/zhuqh19/UltraSAM3 and pass "
            "--sam3-code-dir /path/to/UltraSAM3/code (or set paths.sam3_code_dir "
            "in config.yaml)."
        ) from exc


def _is_distributed() -> bool:
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


def _strip_prefix(
    state_dict: Dict[str, torch.Tensor], prefix: str
) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if all(k.startswith(prefix) for k in state_dict.keys()):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def _extract_state_dict(
    checkpoint: Any,
    has_inst_interactive_predictor: bool = False,
) -> Dict[str, torch.Tensor]:
    """Unwrap official UltraSAM3 / SAM3 / trainer checkpoint state dicts.

    Mirrors `sam3.model_builder._load_checkpoint`:
      - Unwraps `model`, `model_state_dict`, or `state_dict` dicts.
      - Strips DDP `module.` prefix when present.
      - Extracts `detector.` subtree if loading a full SAM3 video checkpoint,
        and maps `tracker.` -> `inst_interactive_predictor.model.` if enabled.
    """
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")

    ckpt = _strip_prefix(checkpoint, "module.")
    ckpt = _strip_prefix(ckpt, "model.")

    has_detector_prefix = any(k.startswith("detector.") for k in ckpt.keys()) or any(
        "detector." in k for k in ckpt.keys()
    )
    if has_detector_prefix:
        out = {
            (k[len("detector."):] if k.startswith("detector.") else k.replace("detector.", "", 1)): v
            for k, v in ckpt.items()
            if "detector." in k
        }
        if has_inst_interactive_predictor:
            out.update(
                {
                    (
                        k[len("tracker."):].replace("", "inst_interactive_predictor.model.", 1)
                        if k.startswith("tracker.")
                        else k.replace("tracker.", "inst_interactive_predictor.model.", 1)
                    ): v
                    for k, v in ckpt.items()
                    if "tracker." in k
                }
            )
        return out

    return ckpt


def _packed_to_padded(
    packed: torch.Tensor, num_boxes: torch.Tensor, fill_value: float = 0
) -> torch.Tensor:
    """Equivalent to official `sam3.train.data.collator.packed_to_padded_naive`.

    Handles all-empty batches cleanly (returns width 1 padded tensor filled with fill_value).
    """
    bsz = int(num_boxes.shape[0])
    counts = num_boxes.tolist()
    max_n = max(1, max(counts) if counts else 1)

    padded = packed.new_full((bsz, max_n, *packed.shape[1:]), fill_value)
    cursor = 0
    for i, nb in enumerate(counts):
        if nb > 0:
            padded[i, :nb] = packed[cursor : cursor + nb]
            cursor += nb
    return padded


def build_official_find_stage(
    batch_size: int,
    text_ids: torch.Tensor,
    device: torch.device,
    FindStageCls: Any,
    input_points_embedding_dim: int = 257,
) -> Any:
    """Construct an official `FindStage` dataclass for text-only concept prompting.

    Matches `sam3.train.data.collator.collate_fn_api` shapes and dtypes:
      - `img_ids`:           (B,) long
      - `text_ids`:          (B,) long
      - `input_boxes`:       (0, B, 4) float32
      - `input_boxes_label`: (0, B) bool
      - `input_boxes_mask`:  (B, 0) bool
      - `input_points`:      (0, B, 257) float32
      - `input_points_mask`: (B, 0) bool
      - `object_ids`:        list of empty lists per query
    """
    img_ids = torch.arange(batch_size, dtype=torch.long, device=device)
    return FindStageCls(
        img_ids=img_ids,
        text_ids=text_ids.to(device=device, dtype=torch.long),
        input_boxes=torch.zeros((0, batch_size, 4), dtype=torch.float32, device=device),
        input_boxes_label=torch.zeros((0, batch_size), dtype=torch.bool, device=device),
        input_boxes_mask=torch.zeros((batch_size, 0), dtype=torch.bool, device=device),
        input_points=torch.zeros(
            (0, batch_size, input_points_embedding_dim),
            dtype=torch.float32,
            device=device,
        ),
        input_points_mask=torch.zeros((batch_size, 0), dtype=torch.bool, device=device),
        object_ids=[[] for _ in range(batch_size)],
    )


def build_official_find_target(
    masks: torch.Tensor,
    boxes: torch.Tensor,
    device: torch.device,
    BatchedFindTargetCls: Any,
) -> Any:
    """Construct an official `BatchedFindTarget` dataclass from binary masks and boxes.

    CRITICAL official invariants verified against `sam3/train/loss/loss_fns.py`
    and `sam3/train/data/collator.py`:
      - `object_ids` are non-negative (`0` for each sample's lesion object).
      - `object_ids_padded` is `>= 0` for valid objects and `-1` ONLY for padding!
        (If all `-1`, `IABCEMdetr` treats every sample as negative and zeroes out
        classification loss while pushing presence logits to 0!)
      - `semantic_segments` is a boolean tensor of shape (B, H, W).
      - `segments` is a boolean tensor of shape (sum(num_boxes), H, W).
      - `boxes` and `boxes_padded` are normalized [cx, cy, w, h] float32.
      - `is_exhaustive` is a boolean tensor of shape (B,).
      - `is_valid_segment` is a boolean tensor of shape (sum(num_boxes),).
    """
    if masks.ndim != 4 or masks.shape[1] != 1:
        raise ValueError(f"Expected masks of shape (B, 1, H, W), got {tuple(masks.shape)}")
    batch_size, _, h, w = masks.shape

    num_boxes_list: List[int] = []
    valid_boxes: List[torch.Tensor] = []
    valid_masks: List[torch.Tensor] = []
    valid_object_ids: List[int] = []

    for i in range(batch_size):
        fg_mask = masks[i, 0] > 0
        box_i = boxes[i].to(device=device, dtype=torch.float32)
        has_fg = bool(fg_mask.any().item()) and bool((box_i[2] > 0).item() and (box_i[3] > 0).item())
        if has_fg:
            num_boxes_list.append(1)
            valid_boxes.append(box_i)
            valid_masks.append(fg_mask.to(device=device, dtype=torch.bool))
            valid_object_ids.append(0)  # Single foreground object per image (obj id 0)
        else:
            num_boxes_list.append(0)

    num_boxes = torch.tensor(num_boxes_list, dtype=torch.long, device=device)

    if valid_boxes:
        boxes_cat = torch.stack(valid_boxes, dim=0)  # (N, 4)
        segments_cat = torch.stack(valid_masks, dim=0)  # (N, H, W) bool
        object_ids = torch.tensor(valid_object_ids, dtype=torch.long, device=device)
        is_valid_segment = torch.ones((len(valid_boxes),), dtype=torch.bool, device=device)
    else:
        boxes_cat = torch.zeros((0, 4), dtype=torch.float32, device=device)
        segments_cat = torch.zeros((0, h, w), dtype=torch.bool, device=device)
        object_ids = torch.zeros((0,), dtype=torch.long, device=device)
        is_valid_segment = torch.zeros((0,), dtype=torch.bool, device=device)

    boxes_padded = _packed_to_padded(boxes_cat, num_boxes, fill_value=0.0)
    object_ids_padded = _packed_to_padded(object_ids, num_boxes, fill_value=-1)
    semantic_segments = (masks[:, 0] > 0).to(device=device, dtype=torch.bool)
    is_exhaustive = torch.ones((batch_size,), dtype=torch.bool, device=device)

    return BatchedFindTargetCls(
        num_boxes=num_boxes,
        boxes=boxes_cat,
        boxes_padded=boxes_padded,
        repeated_boxes=boxes_cat.clone(),
        segments=segments_cat,
        semantic_segments=semantic_segments,
        is_valid_segment=is_valid_segment,
        is_exhaustive=is_exhaustive,
        object_ids=object_ids,
        object_ids_padded=object_ids_padded,
    )


def deduplicate_prompts(
    prompts: List[str], device: torch.device
) -> Tuple[List[str], torch.Tensor]:
    """Deduplicate text prompts into (text_batch, text_ids) matching official collator."""
    text_batch: List[str] = []
    text_ids: List[int] = []
    for p in prompts:
        if p not in text_batch:
            text_batch.append(p)
        text_ids.append(text_batch.index(p))
    return text_batch, torch.tensor(text_ids, dtype=torch.long, device=device)


class UltraSAM3Wrapper(nn.Module):
    """Training and inference wrapper strictly using official UltraSAM3 APIs."""

    def __init__(
        self,
        sam3_code_dir: Optional[str] = "./UltraSAM3/code",
        sam3_config: Optional[str] = "./UltraSAM3/config/config.yaml",
        bpe_path: Optional[str] = "./UltraSAM3/code/assets/bpe_simple_vocab_16e6.txt.gz",
        checkpoint_path: Optional[str] = None,
        use_hydra_config: bool = False,
        enable_segmentation: bool = True,
        use_semantic_seg: bool = True,
        mask_source: str = "semantic",
        score_threshold: float = 0.5,
        freeze_vision_backbone: bool = False,
        freeze_text_backbone: bool = True,
        strict_checkpoint: bool = True,
        require_checkpoint: bool = True,
        loss_cfg: Optional[Dict[str, Any]] = None,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        if mask_source not in ("semantic", "top1", "threshold"):
            raise ValueError(
                f"mask_source must be 'semantic', 'top1', or 'threshold', got {mask_source!r}"
            )
        if require_checkpoint and not checkpoint_path:
            raise ValueError(
                "A pretrained UltraSAM3 checkpoint is required. Random initialization "
                "is disabled. Pass --checkpoint /path/to/UltraSAM3.pt."
            )

        ensure_sam3_on_path(sam3_code_dir)

        self.sam3_code_dir = sam3_code_dir
        self.sam3_config = sam3_config
        self.bpe_path = bpe_path
        self.use_hydra_config = use_hydra_config
        self.use_semantic_seg = use_semantic_seg
        self.mask_source = mask_source
        self.score_threshold = score_threshold
        self.strict_checkpoint = strict_checkpoint
        self.loss_cfg = loss_cfg or {}
        self.checkpoint_report: Dict[str, Any] = {}

        # Import official dataclasses & builder directly from UltraSAM3/code/sam3.
        from sam3.model.data_misc import (
            BatchedDatapoint,
            BatchedFindTarget,
            BatchedInferenceMetadata,
            FindStage,
        )
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self._BatchedDatapoint = BatchedDatapoint
        self._BatchedFindTarget = BatchedFindTarget
        self._BatchedInferenceMetadata = BatchedInferenceMetadata
        self._FindStage = FindStage
        self._Sam3Processor = Sam3Processor

        hydra_cfg = None
        if use_hydra_config and sam3_config and Path(sam3_config).expanduser().is_file():
            from hydra.utils import instantiate
            from omegaconf import OmegaConf

            hydra_cfg = OmegaConf.load(str(Path(sam3_config).expanduser().resolve()))
            bpe_resolved = self._resolve_bpe_path(bpe_path)
            if "paths" in hydra_cfg:
                hydra_cfg.paths.bpe_path = bpe_resolved
            hydra_cfg.trainer.model.bpe_path = bpe_resolved
            # Checkpoint is loaded and strictly verified explicitly below.
            hydra_cfg.trainer.model.checkpoint_path = None
            hydra_cfg.trainer.model.load_from_HF = False
            hydra_cfg.trainer.model.device = "cpu"
            hydra_cfg.trainer.model.eval_mode = False
            hydra_cfg.trainer.model.enable_segmentation = enable_segmentation
            self.model = instantiate(hydra_cfg.trainer.model)
        else:
            bpe_resolved = self._resolve_bpe_path(bpe_path)
            self.model = build_sam3_image_model(
                bpe_path=bpe_resolved,
                device="cpu",
                eval_mode=False,
                checkpoint_path=None,  # Loaded & strictly verified explicitly below.
                load_from_HF=False,
                enable_segmentation=enable_segmentation,
                enable_inst_interactivity=False,
            )

        if checkpoint_path is not None:
            self.checkpoint_report = self.load_checkpoint(
                checkpoint_path, strict=strict_checkpoint
            )

        self.criterion = self._build_official_loss(hydra_cfg)

        if freeze_vision_backbone:
            self._freeze_submodule("backbone.vision_backbone")
        if freeze_text_backbone:
            self._freeze_submodule("backbone.language_backbone")

        self.processor = self._Sam3Processor(self.model, device=device)
        self.to(device)

    @staticmethod
    def _resolve_bpe_path(bpe_path: Optional[str]) -> Optional[str]:
        if not bpe_path:
            return None
        p = Path(bpe_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(
                f"BPE vocabulary file not found: {p}\n"
                "Expected UltraSAM3/code/assets/bpe_simple_vocab_16e6.txt.gz"
            )
        return str(p)

    def _freeze_submodule(self, attr_path: str) -> None:
        obj: Any = self.model
        for part in attr_path.split("."):
            if not hasattr(obj, part):
                raise AttributeError(
                    f"Cannot freeze missing submodule '{attr_path}' on {type(self.model).__name__}"
                )
            obj = getattr(obj, part)
        for param in obj.parameters():
            param.requires_grad = False

    def _build_official_loss(self, hydra_cfg: Any) -> nn.Module:
        """Instantiate the official `Sam3LossWrapper` matching UltraSAM3/config/config.yaml."""
        normalization = "global" if _is_distributed() else "local"

        if (
            hydra_cfg is not None
            and "trainer" in hydra_cfg
            and "loss" in hydra_cfg.trainer
            and "all" in hydra_cfg.trainer.loss
        ):
            from hydra.utils import instantiate

            # Instantiate `trainer.loss.all` (the Sam3LossWrapper), NOT the dict `trainer.loss`.
            criterion = instantiate(
                hydra_cfg.trainer.loss.all,
                normalization=normalization,
            )
            return criterion

        from sam3.train.loss import loss_fns
        from sam3.train.loss.sam3_loss import Sam3LossWrapper
        from sam3.train.matcher import BinaryHungarianMatcherV2, BinaryOneToManyMatcher

        lc = self.loss_cfg

        matcher = BinaryHungarianMatcherV2(
            cost_class=float(lc.get("matcher_cost_class", 2.0)),
            cost_bbox=float(lc.get("matcher_cost_bbox", 5.0)),
            cost_giou=float(lc.get("matcher_cost_giou", 2.0)),
            focal=True,
            alpha=float(lc.get("focal_alpha", 0.25)),
            gamma=float(lc.get("focal_gamma", 2.0)),
            stable=False,
        )

        o2m_matcher = BinaryOneToManyMatcher(
            alpha=float(lc.get("o2m_alpha", 0.3)),
            threshold=float(lc.get("o2m_threshold", 0.4)),
            topk=int(lc.get("o2m_topk", 4)),
        )

        loss_fns_find = [
            loss_fns.Boxes(
                weight_dict={
                    "loss_bbox": float(lc.get("weight_bbox", 5.0)),
                    "loss_giou": float(lc.get("weight_giou", 2.0)),
                }
            ),
            loss_fns.IABCEMdetr(
                pos_weight=float(lc.get("pos_weight", 10.0)),
                weight_dict={
                    "loss_ce": float(lc.get("weight_ce", 20.0)),
                    "presence_loss": float(lc.get("weight_presence", 20.0)),
                },
                alpha=float(lc.get("focal_alpha", 0.25)),
                gamma=float(lc.get("focal_gamma", 2.0)),
                weak_loss=False,
                use_presence=True,
                pos_focal=False,
                pad_n_queries=200,
                pad_scale_pos=1.0,
            ),
            loss_fns.Masks(
                weight_dict={
                    "loss_mask": float(lc.get("weight_mask", 200.0)),
                    "loss_dice": float(lc.get("weight_dice", 10.0)),
                },
                compute_aux=False,
                focal_alpha=float(lc.get("focal_alpha", 0.25)),
                focal_gamma=float(lc.get("focal_gamma", 2.0)),
            ),
        ]

        loss_fn_semantic_seg = None
        if self.use_semantic_seg:
            # Exact official UltraSAM3/config/config.yaml SemanticSegCriterion settings.
            # NOTE: presence_loss=False because build_sam3_image_model sets presence_head=False
            # on UniversalSegmentationHead (decoder handles presence_logit_dec).
            loss_fn_semantic_seg = loss_fns.SemanticSegCriterion(
                presence_head=bool(lc.get("semantic_presence_head", True)),
                presence_loss=bool(lc.get("semantic_presence_loss", False)),
                focal=bool(lc.get("semantic_focal", True)),
                focal_alpha=float(lc.get("semantic_focal_alpha", 0.6)),
                focal_gamma=float(lc.get("semantic_focal_gamma", 2.0)),
                downsample=bool(lc.get("semantic_downsample", False)),
                weight_dict={
                    "loss_semantic_seg": float(lc.get("weight_semantic_seg", 20.0)),
                    "loss_semantic_presence": float(lc.get("weight_semantic_presence", 1.0)),
                    "loss_semantic_dice": float(lc.get("weight_semantic_dice", 30.0)),
                },
            )

        return Sam3LossWrapper(
            loss_fns_find=loss_fns_find,
            normalization=normalization,
            matcher=matcher,
            o2m_matcher=o2m_matcher,
            o2m_weight=float(lc.get("o2m_weight", 2.0)),
            use_o2m_matcher_on_o2m_aux=bool(lc.get("use_o2m_matcher_on_o2m_aux", False)),
            loss_fn_semantic_seg=loss_fn_semantic_seg,
            scale_by_find_batch_size=bool(lc.get("scale_by_find_batch_size", True)),
        )

    def load_checkpoint(
        self,
        checkpoint_path: str,
        strict: bool = True,
        min_match_ratio: float = 0.99,
    ) -> Dict[str, Any]:
        """Load and strictly verify an official UltraSAM3.pt or fine-tuned checkpoint.

        Fails loudly if:
          - checkpoint file does not exist,
          - any parameter tensor shape mismatches,
          - critical model keys are missing (beyond ignored optional submodules),
          - matched parameter ratio is below `min_match_ratio` when `strict=True`.
        """
        ckpt_path = Path(checkpoint_path).expanduser().resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}\n"
                "Download official UltraSAM3 weights from:\n"
                "  https://huggingface.co/zhuqh19/UltraSAM3"
            )

        try:
            raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        except Exception:
            raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        has_inst = getattr(self.model, "inst_interactive_predictor", None) is not None
        state_dict = _extract_state_dict(raw, has_inst_interactive_predictor=has_inst)

        model_sd = self.model.state_dict()
        model_keys = set(model_sd.keys())
        ckpt_keys = set(state_dict.keys())

        shape_mismatches: List[str] = []
        filtered_sd: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k in model_sd:
                if tuple(v.shape) != tuple(model_sd[k].shape):
                    shape_mismatches.append(
                        f"{k}: ckpt={tuple(v.shape)} vs model={tuple(model_sd[k].shape)}"
                    )
                else:
                    filtered_sd[k] = v

        incompatible = self.model.load_state_dict(filtered_sd, strict=False)
        missing_keys = list(incompatible.missing_keys)
        unexpected_keys = sorted(ckpt_keys - model_keys)

        # Ignore harmless optional submodule keys when not enabled.
        allowed_missing_prefixes = () if has_inst else ("inst_interactive_predictor.",)
        allowed_unexpected_prefixes = ("tracker.",) if not has_inst else ()

        critical_missing = [
            k for k in missing_keys if not k.startswith(allowed_missing_prefixes)
        ]
        critical_unexpected = [
            k for k in unexpected_keys if not k.startswith(allowed_unexpected_prefixes)
        ]

        matched_count = len(filtered_sd)
        match_ratio = matched_count / max(len(model_keys), 1)

        report: Dict[str, Any] = {
            "checkpoint_path": str(ckpt_path),
            "model_key_count": len(model_keys),
            "ckpt_key_count": len(ckpt_keys),
            "matched_key_count": matched_count,
            "match_ratio": round(match_ratio, 6),
            "missing_count": len(missing_keys),
            "critical_missing_count": len(critical_missing),
            "unexpected_count": len(unexpected_keys),
            "critical_unexpected_count": len(critical_unexpected),
            "shape_mismatch_count": len(shape_mismatches),
            "missing_sample": critical_missing[:15],
            "unexpected_sample": critical_unexpected[:15],
            "shape_mismatches": shape_mismatches[:15],
        }

        print(
            "\n[UltraSAM3 Checkpoint Report]\n"
            f"  Path               : {ckpt_path}\n"
            f"  Model keys         : {len(model_keys)}\n"
            f"  Checkpoint keys    : {len(ckpt_keys)}\n"
            f"  Matched keys       : {matched_count} ({match_ratio * 100:.2f}%)\n"
            f"  Missing keys       : {len(missing_keys)} (critical: {len(critical_missing)})\n"
            f"  Unexpected keys    : {len(unexpected_keys)} (critical: {len(critical_unexpected)})\n"
            f"  Shape mismatches   : {len(shape_mismatches)}"
        )
        if shape_mismatches:
            print("  Shape mismatch examples:", shape_mismatches[:5])
        if critical_missing:
            print("  Critical missing examples:", critical_missing[:5])
        if critical_unexpected:
            print("  Critical unexpected examples:", critical_unexpected[:5])
        print()

        if shape_mismatches:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} has {len(shape_mismatches)} shape mismatches: "
                f"{shape_mismatches[:5]}"
            )
        if matched_count == 0:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} matched 0 keys against {type(self.model).__name__}. "
                "Verify you downloaded the official UltraSAM3.pt checkpoint."
            )
        if strict and (critical_missing or match_ratio < min_match_ratio):
            raise RuntimeError(
                f"Strict checkpoint verification failed for {ckpt_path}: "
                f"matched {matched_count}/{len(model_keys)} ({match_ratio * 100:.2f}%), "
                f"{len(critical_missing)} critical missing keys. Sample: {critical_missing[:10]}"
            )

        self.checkpoint_report = report
        return report

    def _build_metadata(
        self, batch_size: int, orig_hws: Optional[torch.Tensor], device: torch.device
    ) -> Any:
        ids = torch.arange(batch_size, dtype=torch.long, device=device)
        if orig_hws is None:
            orig_size = torch.zeros((batch_size, 2), dtype=torch.long, device=device)
        else:
            orig_size = orig_hws.to(device=device, dtype=torch.long)
        return self._BatchedInferenceMetadata(
            coco_image_id=ids,
            original_image_id=ids,
            original_category_id=torch.ones((batch_size,), dtype=torch.int32, device=device),
            original_size=orig_size,
            object_id=torch.zeros((batch_size,), dtype=torch.long, device=device),
            frame_index=torch.zeros((batch_size,), dtype=torch.long, device=device),
            is_conditioning_only=[None] * batch_size,
        )

    def _build_datapoint(
        self,
        images: torch.Tensor,
        prompts: List[str],
        find_target: Optional[Any] = None,
        orig_hws: Optional[torch.Tensor] = None,
    ) -> Any:
        batch_size = images.shape[0]
        device = images.device
        text_batch, text_ids = deduplicate_prompts(list(prompts), device=device)
        find_stage = build_official_find_stage(
            batch_size=batch_size,
            text_ids=text_ids,
            device=device,
            FindStageCls=self._FindStage,
        )
        metadata = self._build_metadata(batch_size, orig_hws, device)
        return self._BatchedDatapoint(
            img_batch=images,
            find_text_batch=text_batch,
            find_inputs=[find_stage],
            find_targets=[find_target],
            find_metadatas=[metadata],
        )

    def _extract_stage_output(self, outputs: Any) -> Dict[str, Any]:
        """Unpack stage-0 output dictionary returned by `Sam3Image.forward` (`SAM3Output`)."""
        if isinstance(outputs, dict):
            return outputs
        if isinstance(outputs, (list, tuple)) and len(outputs) > 0:
            item = outputs[0]
            if isinstance(item, dict):
                return item
            if isinstance(item, (list, tuple)) and len(item) > 0 and isinstance(item[-1], dict):
                return item[-1]
        # Handle official SAM3Output
        if hasattr(outputs, "__getitem__"):
            item = outputs[0]
            if isinstance(item, dict):
                return item
            if isinstance(item, (list, tuple)) and len(item) > 0 and isinstance(item[-1], dict):
                return item[-1]
        raise TypeError(f"Unexpected Sam3Image output type: {type(outputs)}")

    def extract_mask_logits(
        self,
        outputs: Any,
        target_hw: Tuple[int, int],
        mask_source: Optional[str] = None,
    ) -> torch.Tensor:
        """Extract per-image foreground mask logits of shape (B, 1, H, W).

        Modes:
          - "semantic": uses `semantic_seg` head (trained directly by official
            `SemanticSegCriterion`). Falls back to "top1" if absent.
          - "top1": selects the single highest-scoring instance query using
            `pred_logits.sigmoid() * presence_logit_dec.sigmoid()`, matching
            official `eval_sam3_all_datasets_topconf.py`.
          - "threshold": unions queries with combined score >= score_threshold
            (falls back to top-1 if none exceed threshold).
        """
        source = mask_source or self.mask_source
        out = self._extract_stage_output(outputs)

        if source == "semantic" and self.use_semantic_seg:
            sem = out.get("semantic_seg")
            if sem is not None:
                logits = sem.float()
                if logits.ndim == 3:
                    logits = logits.unsqueeze(1)
                if logits.shape[-2:] != target_hw:
                    logits = F.interpolate(
                        logits,
                        size=target_hw,
                        mode="bilinear",
                        align_corners=False,
                    )
                return logits

        if "pred_masks" not in out or out["pred_masks"] is None:
            raise KeyError(
                f"Expected 'semantic_seg' or 'pred_masks' in model outputs; got keys: {list(out.keys())}"
            )

        pred_masks = out["pred_masks"].float()  # (B, Q, h, w)
        if pred_masks.ndim == 3:
            pred_masks = pred_masks.unsqueeze(1)
        bsz, num_q, _, _ = pred_masks.shape

        if "pred_logits" in out and out["pred_logits"] is not None:
            scores = out["pred_logits"].float().sigmoid()
            if scores.ndim == 3:
                scores = scores.squeeze(-1)
        else:
            scores = torch.ones((bsz, num_q), device=pred_masks.device, dtype=torch.float32)

        if "presence_logit_dec" in out and out["presence_logit_dec"] is not None:
            presence = out["presence_logit_dec"].float().sigmoid().view(bsz, 1)
            scores = scores * presence

        selected_list: List[torch.Tensor] = []
        for i in range(bsz):
            if source == "threshold":
                keep = scores[i] >= self.score_threshold
                if keep.any():
                    selected = pred_masks[i, keep].max(dim=0, keepdim=True).values
                else:
                    best_idx = int(scores[i].argmax().item())
                    selected = pred_masks[i, best_idx : best_idx + 1]
            else:
                best_idx = int(scores[i].argmax().item())
                selected = pred_masks[i, best_idx : best_idx + 1]
            selected_list.append(selected)

        logits = torch.stack(selected_list, dim=0)  # (B, 1, h, w)
        if logits.shape[-2:] != target_hw:
            logits = F.interpolate(
                logits,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        return logits

    def _reduce_loss_dict(
        self, loss_dict: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if not isinstance(loss_dict, dict):
            raise TypeError(f"Expected dict from Sam3LossWrapper, got {type(loss_dict)}")
        if "core_loss" not in loss_dict:
            raise KeyError(
                f"Expected 'core_loss' key from official Sam3LossWrapper, got {list(loss_dict.keys())}"
            )
        total_loss = loss_dict["core_loss"]
        if not isinstance(total_loss, torch.Tensor):
            total_loss = torch.as_tensor(total_loss, dtype=torch.float32, device=self.model.device)
        loss_items = {
            k: float(v.detach().item())
            for k, v in loss_dict.items()
            if isinstance(v, torch.Tensor) and v.numel() == 1
        }
        return total_loss, loss_items

    def forward_train(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        boxes: torch.Tensor,
        prompts: List[str],
        orig_hws: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
        """Run one official forward pass + official `Sam3LossWrapper` computation."""
        device = images.device
        find_target = build_official_find_target(
            masks, boxes, device=device, BatchedFindTargetCls=self._BatchedFindTarget
        )
        target_dict = self.model.back_convert(find_target)
        datapoint = self._build_datapoint(
            images, prompts, find_target=find_target, orig_hws=orig_hws
        )

        # Sam3Image.forward computes matching via BinaryHungarianMatcherV2 when self.training=True.
        outputs = self.model(datapoint)
        # Official Sam3LossWrapper expects a list of back_converted target dicts!
        loss_dict = self.criterion(outputs, [target_dict])
        total_loss, loss_items = self._reduce_loss_dict(loss_dict)

        with torch.no_grad():
            pred_logits = self.extract_mask_logits(outputs, target_hw=masks.shape[-2:])

        return total_loss, loss_items, pred_logits

    @torch.no_grad()
    def forward_val(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        boxes: torch.Tensor,
        prompts: List[str],
        orig_hws: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
        """Run eval-mode forward pass, compute official matching & loss, and return logits."""
        was_training = self.model.training
        self.model.eval()
        try:
            device = images.device
            find_target = build_official_find_target(
                masks, boxes, device=device, BatchedFindTargetCls=self._BatchedFindTarget
            )
            target_dict = self.model.back_convert(find_target)
            datapoint = self._build_datapoint(
                images, prompts, find_target=find_target, orig_hws=orig_hws
            )

            outputs = self.model(datapoint)
            stage_out = self._extract_stage_output(outputs)
            # In eval mode, Sam3Image.forward skips _compute_matching unless interactive steps > 0.
            if "indices" not in stage_out:
                self.model._compute_matching(stage_out, target_dict)

            loss_dict = self.criterion(outputs, [target_dict])
            total_loss, loss_items = self._reduce_loss_dict(loss_dict)
            pred_logits = self.extract_mask_logits(outputs, target_hw=masks.shape[-2:])
            return total_loss, loss_items, pred_logits
        finally:
            if was_training:
                self.model.train()

    @torch.no_grad()
    def forward_predict(
        self,
        images: torch.Tensor,
        prompts: List[str],
        target_hw: Optional[Tuple[int, int]] = None,
        orig_hws: Optional[torch.Tensor] = None,
        mask_source: Optional[str] = None,
    ) -> torch.Tensor:
        """Run batched text-prompted inference and return mask logits (B, 1, H, W)."""
        was_training = self.model.training
        self.model.eval()
        try:
            datapoint = self._build_datapoint(
                images, prompts, find_target=None, orig_hws=orig_hws
            )
            outputs = self.model(datapoint)
            out_hw = target_hw if target_hw is not None else images.shape[-2:]
            return self.extract_mask_logits(
                outputs, target_hw=out_hw, mask_source=mask_source
            )
        finally:
            if was_training:
                self.model.train()

    @torch.no_grad()
    def predict_single(self, pil_image: Image.Image, prompt: str) -> Dict[str, Any]:
        """Run single-image inference via the official `Sam3Processor` API."""
        was_training = self.model.training
        self.model.eval()
        try:
            state = self.processor.set_image(pil_image.convert("RGB"))
            return self.processor.set_text_prompt(state=state, prompt=prompt)
        finally:
            if was_training:
                self.model.train()

    def get_trainable_param_stats(self) -> Dict[str, int]:
        total = 0
        trainable = 0
        for p in self.model.parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
        }

    def get_param_groups(
        self,
        lr: float,
        backbone_lr: float,
        text_lr: Optional[float] = None,
        weight_decay: float = 0.01,
    ) -> List[Dict[str, Any]]:
        """Create AdamW parameter groups aligned with official UltraSAM3 config.

        Separates transformer/heads, vision backbone, and language backbone LRs,
        and applies zero weight decay to biases and LayerNorm parameters (matching
        official `UltraSAM3/config/config.yaml`).
        """
        eff_text_lr = backbone_lr if text_lr is None else text_lr
        layernorm_params = set()
        for module in self.model.modules():
            if isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
                for p in module.parameters(recurse=False):
                    layernorm_params.add(p)

        buckets: Dict[Tuple[float, float], List[nn.Parameter]] = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "vision_backbone" in name:
                group_lr = backbone_lr
            elif "language_backbone" in name:
                group_lr = eff_text_lr
            else:
                group_lr = lr
            is_no_decay = (
                name.endswith(".bias")
                or param.ndim == 1
                or param in layernorm_params
            )
            group_wd = 0.0 if is_no_decay else weight_decay
            buckets.setdefault((group_lr, group_wd), []).append(param)

        return [
            {"params": params, "lr": g_lr, "weight_decay": g_wd}
            for (g_lr, g_wd), params in sorted(buckets.items(), key=lambda x: (-x[0][0], -x[0][1]))
        ]

"""Tests for official UltraSAM3 API compatibility, target invariants, and wrapper logic."""

import dataclasses
import inspect
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from models.ultrasam3_wrapper import (
    UltraSAM3Wrapper,
    _extract_state_dict,
    build_official_find_stage,
    build_official_find_target,
    deduplicate_prompts,
)


OFFICIAL_CODE_DIR = os.environ.get("ULTRASAM3_CODE_DIR", "")


def _get_official_dir() -> Path:
    candidates = [
        Path(OFFICIAL_CODE_DIR) if OFFICIAL_CODE_DIR else None,
        Path("./UltraSAM3/code"),
    ]
    for c in candidates:
        if c and c.is_dir() and (c / "sam3").is_dir():
            return c.resolve()
    return None


def test_deduplicate_prompts():
    text_batch, text_ids = deduplicate_prompts(
        ["breast lesion", "breast lesion", "thyroid nodule", "breast lesion"],
        device=torch.device("cpu"),
    )
    assert text_batch == ["breast lesion", "thyroid nodule"]
    assert text_ids.tolist() == [0, 0, 1, 0]


def test_extract_state_dict_formats():
    sd = {"a.weight": torch.zeros(2, 2)}
    assert set(_extract_state_dict({"model": sd}).keys()) == {"a.weight"}
    assert set(_extract_state_dict({"model_state_dict": sd}).keys()) == {"a.weight"}
    assert set(_extract_state_dict({"state_dict": {"module.a.weight": torch.zeros(2, 2)}}).keys()) == {"a.weight"}

    det_sd = {"detector.backbone.w": torch.zeros(1), "tracker.x": torch.zeros(1)}
    extracted = _extract_state_dict({"model": det_sd}, has_inst_interactive_predictor=False)
    assert set(extracted.keys()) == {"backbone.w"}


def test_find_target_object_ids_and_dtypes():
    """Ensure object_ids_padded >= 0 for real objects and -1 ONLY for padding/empty."""

    @dataclasses.dataclass
    class FakeBatchedFindTarget:
        num_boxes: torch.Tensor
        boxes: torch.Tensor
        boxes_padded: torch.Tensor
        repeated_boxes: torch.Tensor
        segments: torch.Tensor
        semantic_segments: torch.Tensor
        is_valid_segment: torch.Tensor
        is_exhaustive: torch.Tensor
        object_ids: torch.Tensor
        object_ids_padded: torch.Tensor

    masks = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    masks[0, 0, 4:10, 4:10] = 1.0  # non-empty
    # sample 1 is empty
    boxes = torch.tensor([[0.4375, 0.4375, 0.375, 0.375], [0.0, 0.0, 0.0, 0.0]])

    ft = build_official_find_target(
        masks, boxes, device=torch.device("cpu"), BatchedFindTargetCls=FakeBatchedFindTarget
    )
    assert ft.num_boxes.tolist() == [1, 0]
    assert ft.object_ids.tolist() == [0]
    assert ft.object_ids_padded.tolist() == [[0], [-1]]
    assert ft.semantic_segments.dtype == torch.bool
    assert ft.segments.dtype == torch.bool
    assert ft.is_exhaustive.dtype == torch.bool
    assert ft.is_valid_segment.dtype == torch.bool
    assert ft.boxes.shape == (1, 4)
    assert ft.boxes_padded.shape == (2, 1, 4)


def test_official_sam3_api_signatures():
    """Verify exact dataclass fields and function signatures against official UltraSAM3 repo."""
    official_dir = _get_official_dir()
    if official_dir is None:
        pytest.skip("Official UltraSAM3/code not available (set ULTRASAM3_CODE_DIR)")

    if str(official_dir) not in sys.path:
        sys.path.insert(0, str(official_dir))

    from sam3.model.data_misc import (
        BatchedDatapoint,
        BatchedFindTarget,
        BatchedInferenceMetadata,
        FindStage,
    )
    from sam3.model_builder import build_sam3_image_model

    # Verify FindStage construction
    text_batch, text_ids = deduplicate_prompts(["breast lesion", "breast lesion"], torch.device("cpu"))
    stage = build_official_find_stage(2, text_ids, torch.device("cpu"), FindStage)
    assert stage.input_boxes_label.dtype == torch.bool
    assert stage.input_boxes_mask.dtype == torch.bool
    assert stage.img_ids.tolist() == [0, 1]

    # Verify BatchedFindTarget construction
    masks = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
    masks[0, 0, 5:15, 5:15] = 1.0
    masks[1, 0, 10:20, 10:20] = 1.0
    boxes = torch.tensor([[0.3, 0.3, 0.3, 0.3], [0.45, 0.45, 0.3, 0.3]])
    ft = build_official_find_target(masks, boxes, torch.device("cpu"), BatchedFindTarget)
    assert ft.object_ids_padded.tolist() == [[0], [0]]

    # Verify builder signature matches wrapper kwargs
    sig = inspect.signature(build_sam3_image_model)
    for arg in (
        "bpe_path",
        "device",
        "eval_mode",
        "checkpoint_path",
        "load_from_HF",
        "enable_segmentation",
        "enable_inst_interactivity",
    ):
        assert arg in sig.parameters, f"Missing expected arg {arg} in build_sam3_image_model"

    # Verify BatchedDatapoint & BatchedInferenceMetadata fields
    dp_fields = {f.name for f in dataclasses.fields(BatchedDatapoint)}
    assert {"img_batch", "find_text_batch", "find_inputs", "find_targets", "find_metadatas"}.issubset(dp_fields)
    md_fields = {f.name for f in dataclasses.fields(BatchedInferenceMetadata)}
    assert {
        "coco_image_id",
        "original_image_id",
        "original_category_id",
        "original_size",
        "object_id",
        "frame_index",
        "is_conditioning_only",
    }.issubset(md_fields)


def test_checkpoint_strict_verification_rejects_bad_weights(tmp_path: Path):
    """Verify load_checkpoint fails loudly on missing keys, shape mismatch, and zero matches."""
    wrapper = UltraSAM3Wrapper.__new__(UltraSAM3Wrapper)
    nn.Module.__init__(wrapper)
    wrapper.model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    wrapper.checkpoint_report = {}

    # 1. Valid checkpoint passes
    good = tmp_path / "good.pt"
    torch.save({"model_state_dict": wrapper.model.state_dict()}, good)
    report = wrapper.load_checkpoint(str(good), strict=True)
    assert report["match_ratio"] == 1.0
    assert report["critical_missing_count"] == 0

    # 2. Missing key fails under strict=True
    partial_sd = {k: v for k, v in wrapper.model.state_dict().items() if k.startswith("0.")}
    partial = tmp_path / "partial.pt"
    torch.save({"model_state_dict": partial_sd}, partial)
    with pytest.raises(RuntimeError, match="Strict checkpoint verification failed"):
        wrapper.load_checkpoint(str(partial), strict=True)

    # 3. Shape mismatch ALWAYS fails
    bad_shape_sd = wrapper.model.state_dict()
    bad_shape_sd["0.weight"] = torch.zeros(9, 9)
    bad_shape = tmp_path / "bad_shape.pt"
    torch.save({"model_state_dict": bad_shape_sd}, bad_shape)
    with pytest.raises(RuntimeError, match="shape mismatches"):
        wrapper.load_checkpoint(str(bad_shape), strict=False)

    # 4. Zero matching keys ALWAYS fails
    unrelated = tmp_path / "unrelated.pt"
    torch.save({"model_state_dict": {"foo.bar": torch.zeros(1)}}, unrelated)
    with pytest.raises(RuntimeError, match="matched 0 keys"):
        wrapper.load_checkpoint(str(unrelated), strict=False)

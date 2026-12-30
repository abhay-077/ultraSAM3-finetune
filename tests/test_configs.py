"""Tests validating all six experiment YAML configurations."""

import copy
from pathlib import Path

import yaml


CONFIG_PAIRS = [
    ("BUS-BRA", "configs/bus_bra_no_aug.yaml", "configs/bus_bra_with_aug.yaml"),
    ("MMOTU", "configs/mmotu_no_aug.yaml", "configs/mmotu_with_aug.yaml"),
    ("TN3K", "configs/tn3k_no_aug.yaml", "configs/tn3k_with_aug.yaml"),
]


def test_six_experiment_configs_paired_and_valid():
    """Verify all 6 configs have 35 epochs and differ only in experiment.name and augment."""
    repo_root = Path(__file__).resolve().parent.parent
    for dataset_name, no_aug_rel, with_aug_rel in CONFIG_PAIRS:
        no_aug = yaml.safe_load((repo_root / no_aug_rel).read_text(encoding="utf-8"))
        with_aug = yaml.safe_load((repo_root / with_aug_rel).read_text(encoding="utf-8"))

        assert no_aug["experiment"]["dataset"] == dataset_name
        assert with_aug["experiment"]["dataset"] == dataset_name
        assert no_aug["experiment"]["augment"] is False
        assert with_aug["experiment"]["augment"] is True

        assert no_aug["training"]["epochs"] == 35
        assert with_aug["training"]["epochs"] == 35
        assert no_aug["model"]["eval_at_original_res"] is True
        assert with_aug["model"]["eval_at_original_res"] is True

        # Strip only experiment.name and experiment.augment; everything else must be identical.
        norm_no = copy.deepcopy(no_aug)
        norm_with = copy.deepcopy(with_aug)
        norm_no["experiment"].pop("name", None)
        norm_with["experiment"].pop("name", None)
        norm_no["experiment"].pop("augment", None)
        norm_with["experiment"].pop("augment", None)
        assert norm_no == norm_with, f"{no_aug_rel} and {with_aug_rel} differ outside experiment.name/augment!"

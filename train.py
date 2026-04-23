# -*- coding: utf-8 -*-
"""
SEED-Net training script.

This file now acts as a compatibility facade so existing imports keep working,
while the implementation is split into smaller modules under `training/`.
"""

from training.data import prepare_data, prepare_fit_eval_loaders
from training.losses import PhaseConsistencyLoss
from training.modeling import build_model, load_pretrained_if_available
from training.presets import (
    PHASE_LOSS_FULL,
    PHASE_LOSS_STABLE,
    PRESET_CONFIGS,
    STRAIN_WEIGHTS_RANDOM_BALANCE,
    build_config,
)
from training.runner import main, parse_args, run_training
from training.trainer import ModelEMA, Trainer

__all__ = [
    "PHASE_LOSS_FULL",
    "PHASE_LOSS_STABLE",
    "STRAIN_WEIGHTS_RANDOM_BALANCE",
    "PRESET_CONFIGS",
    "build_model",
    "load_pretrained_if_available",
    "ModelEMA",
    "Trainer",
    "PhaseConsistencyLoss",
    "prepare_data",
    "prepare_fit_eval_loaders",
    "build_config",
    "run_training",
    "parse_args",
    "main",
]


if __name__ == "__main__":
    main()

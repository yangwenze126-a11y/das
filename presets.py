"""Training presets and config helpers (hybrid-only)."""

from __future__ import annotations

import copy

PHASE_LOSS_FULL = {
    "value_weight": 0.28,
    "diff_weight": 0.18,
    "curvature_weight": 0.02,
    "edge_weight": 0.08,
    "multiscale_weight": 0.18,
    "pooled_weight": 0.08,
    "span_weight": 0.16,
    "stable_weight": 0.03,
    "tail_weight": 0.06,
    "mean_weight": 0.06,
    "extrema_weight": 0.12,
    "beta": 0.05,
    "edge_threshold": 0.03,
    "stable_threshold": 0.008,
    "edge_width": 2,
    "edge_boost": 2.1,
    "edge_curve_relax": 0.74,
    "amp_focus_weight": 0.24,
    "amp_focus_quantile": 0.70,
    "range_focus_weight": 0.20,
}

PHASE_LOSS_STABLE = {
    "value_weight": 0.34,
    "diff_weight": 0.24,
    "curvature_weight": 0.01,
    "edge_weight": 0.05,
    "multiscale_weight": 0.14,
    "pooled_weight": 0.05,
    "span_weight": 0.10,
    "stable_weight": 0.02,
    "tail_weight": 0.03,
    "mean_weight": 0.03,
    "extrema_weight": 0.06,
    "beta": 0.05,
    "edge_threshold": 0.035,
    "stable_threshold": 0.010,
    "edge_width": 2,
    "edge_boost": 1.7,
    "edge_curve_relax": 0.78,
    "amp_focus_weight": 0.12,
    "amp_focus_quantile": 0.78,
    "range_focus_weight": 0.15,
}

STRAIN_WEIGHTS_RANDOM_BALANCE = {
    "sine": 0.30,
    "multi_freq": 0.43,
    "chirp": 0.07,
    "random": 0.20,
}


PRESET_CONFIGS = {
    "full": {
        "data_mode": "physics",
        "num_samples": 5200,
        "seq_len": 128,
        "batch_size": 64,
        "epochs": 300,
        "lr": 2.0e-4,
        "hidden_size": 192,
        "num_layers": 2,
        "input_channels": 1,
        "input_mode": "raw",
        "dropout": 0.14,
        "activation": "silu",
        "norm_type": "group",
        "norm_groups": 8,
        "use_se": True,
        "se_reduction": 8,
        "zero_anchor": True,
        "loss_name": "phase_consistency",
        "optimizer": "adamw",
        "weight_decay": 4e-4,
        "scheduler": "cosine",
        "post_smooth_sigma": 0.0,
        "notch_suppress": 0.04,
        "noise_std": (0.002, 0.070),
        "noise_sampling": "beta",
        "noise_beta": (2.2, 4.2),
        "fiber_seed_cycle": 6,
        "z_obs_mode": "best_inside",
        "z_obs_fixed": 146.0,
        "min_multi_freq_fraction": 0.45,
        "fit_eval_every": 4,
        "fit_eval_samples_per_type": 224,
        "fit_score_weights": {
            "multi_freq": 0.45,
            "random": 0.35,
            "sine": 0.20,
        },
        "fit_eval_types": ("multi_freq", "random", "sine"),
        "phase_loss": dict(PHASE_LOSS_STABLE),
        "save_path": "seed_net_best.pth",
        "auto_resume": False,
        "augment": {
            "gain_std": 0.03,
            "input_noise_std": 0.006,
            "time_roll": 1,
            "mixup_alpha": 0.06,
            "mixup_prob": 0.08,
        },
        "mse_aux_weight": 0.22,
        "ema_decay": 0.9993,
        "grad_clip_norm": 0.7,
        "early_stop_patience": 52,
        "strain_type_weights": dict(STRAIN_WEIGHTS_RANDOM_BALANCE),
        "model_name": "hybrid",
    },
    "cpu_debug": {
        "data_mode": "physics",
        "num_samples": 768,
        "seq_len": 128,
        "batch_size": 32,
        "epochs": 24,
        "lr": 5e-4,
        "hidden_size": 112,
        "num_layers": 1,
        "input_channels": 1,
        "input_mode": "raw",
        "dropout": 0.10,
        "activation": "elu",
        "norm_type": "group",
        "norm_groups": 8,
        "use_se": True,
        "zero_anchor": True,
        "loss_name": "phase_consistency",
        "optimizer": "adamw",
        "weight_decay": 1e-4,
        "scheduler": "onecycle",
        "post_smooth_sigma": 0.0,
        "notch_suppress": 0.04,
        "noise_std": (0.003, 0.075),
        "fiber_seed_cycle": 4,
        "z_obs_mode": "best_inside",
        "z_obs_fixed": 146.0,
        "min_multi_freq_fraction": 0.65,
        "fit_eval_every": 4,
        "fit_eval_samples_per_type": 48,
        "fit_score_weights": {
            "multi_freq": 0.70,
            "random": 0.00,
            "sine": 0.30,
        },
        "fit_eval_types": ("multi_freq", "sine"),
        "phase_loss": dict(PHASE_LOSS_FULL),
        "save_path": "seed_net_cpu_debug.pth",
        "auto_resume": False,
        "augment": {
            "gain_std": 0.03,
            "input_noise_std": 0.006,
            "time_roll": 1,
            "mixup_alpha": 0.06,
            "mixup_prob": 0.18,
        },
        "mse_aux_weight": 0.12,
        "ema_decay": 0.9975,
        "early_stop_patience": 12,
        "strain_type_weights": dict(STRAIN_WEIGHTS_RANDOM_BALANCE),
        "model_name": "hybrid",
    },
}


def build_config(preset="full", overrides=None):
    """Build a training config from a preset and optional overrides."""
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset: {preset}")

    config = copy.deepcopy(PRESET_CONFIGS[preset])
    config["preset"] = preset

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                config[key] = value

    return config

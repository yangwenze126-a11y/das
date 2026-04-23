"""Training job orchestration and CLI."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from .data import prepare_data, prepare_fit_eval_loaders
from .modeling import build_model, load_pretrained_if_available
from .presets import PRESET_CONFIGS, build_config
from .trainer import Trainer


def _display_choice(key, value):
    labels = {
        "data_mode": {
            "physics": "物理仿真",
        },
        "loss_name": {
            "phase_consistency": "相位一致性损失",
            "mse": "MSE",
            "smooth_l1": "Smooth L1",
        },
        "optimizer": {
            "adamw": "AdamW",
            "adam": "Adam",
        },
        "scheduler": {
            "cosine": "余弦退火",
            "onecycle": "OneCycle",
            "plateau": "Plateau",
        },
        "model_name": {
            "hybrid": "Hybrid",
        },
    }
    return labels.get(str(key), {}).get(value, value)


def _format_training_overview(config):
    preset = config.get("preset", "custom")
    data_mode = _display_choice("data_mode", config.get("data_mode", "physics"))
    model_name = _display_choice("model_name", config.get("model_name", "hybrid"))
    loss_name = _display_choice("loss_name", config.get("loss_name", "mse"))
    optimizer = _display_choice("optimizer", config.get("optimizer", "adamw"))
    scheduler = _display_choice("scheduler", config.get("scheduler", "onecycle"))

    lines = [
        f"预设/数据: {preset} | {data_mode}",
        (
            f"训练规模: 样本={int(config['num_samples'])} | 序列={int(config['seq_len'])} | "
            f"批量={int(config['batch_size'])} | 轮数={int(config['epochs'])}"
        ),
        (
            f"模型: {model_name} | hidden={int(config['hidden_size'])} | "
            f"layers={int(config.get('num_layers', 1))} | dropout={float(config.get('dropout', 0.0)):.2f}"
        ),
        (
            f"优化: {loss_name} | {optimizer} | "
            f"lr={float(config['lr']):.2e} | {scheduler}"
        ),
    ]
    return "\n".join(lines)


def _build_save_metadata(config, phase_scale, raw_scale, init_model_path, random_seed):
    return {
        "phase_scale": phase_scale,
        "raw_scale": raw_scale,
        "input_norm_mode": "global_percentile",
        "data_mode": config["data_mode"],
        "input_mode": config.get("input_mode", "raw"),
        "input_channels": config.get("input_channels", 1),
        "seq_len": config["seq_len"],
        "hidden_size": config["hidden_size"],
        "num_layers": config.get("num_layers", 1),
        "dropout": config.get("dropout", 0.1),
        "activation": config.get("activation", "elu"),
        "norm_type": config.get("norm_type", "batch"),
        "norm_groups": config.get("norm_groups", 8),
        "use_se": config.get("use_se", False),
        "se_reduction": config.get("se_reduction", 8),
        "zero_anchor": config.get("zero_anchor", False),
        "model_name": config.get("model_name", "hybrid"),
        "init_model_path": init_model_path or "",
        "post_smooth_sigma": config.get("post_smooth_sigma", 0.0),
        "notch_suppress": config.get("notch_suppress", 0.0),
        "fiber_seed_cycle": config.get("fiber_seed_cycle", 1),
        "z_obs_mode": config.get("z_obs_mode", "fixed"),
        "z_obs_fixed": config.get("z_obs_fixed", 145.0),
        "phase_bias_mode": config.get("phase_bias_mode", "auto_quadrature"),
        "force_strain_type": config.get("force_strain_type"),
        "min_multi_freq_fraction": config.get("min_multi_freq_fraction", 0.0),
        "fit_eval_types": tuple(config.get("fit_eval_types", ("multi_freq", "sine", "random"))),
        "optimizer": config.get("optimizer", "adamw"),
        "scheduler": config.get("scheduler", "onecycle"),
        "weight_decay": config.get("weight_decay", 1e-4),
        "noise_sampling": config.get("noise_sampling", "uniform"),
        "noise_beta": tuple(config.get("noise_beta", (2.0, 5.0))),
        "augment": dict(config.get("augment", {})),
        "early_stop_patience": int(config.get("early_stop_patience", 0)),
        "mse_aux_weight": float(config.get("mse_aux_weight", 0.0)),
        "grad_clip_norm": float(config.get("grad_clip_norm", 1.0)),
        "ema_decay": float(config.get("ema_decay", 0.0)),
        "random_seed": random_seed,
        "auto_resume": bool(config.get("auto_resume", True)),
        "preset": config.get("preset", "custom"),
        "train_config": config,
    }


def run_training(config):
    """Run one full training job."""
    print("=" * 60)
    print("SEED-Net 训练")
    print("=" * 60)
    print("训练摘要:")
    print(_format_training_overview(config))
    print()

    random_seed = int(config.get("random_seed", 42))
    if str(config.get("target_mode", "full")).lower() != "full":
        raise ValueError("Full-phase-only pipeline: training target_mode must be 'full'.")

    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    train_loader, val_loader, phase_scale, raw_scale = prepare_data(
        num_samples=config["num_samples"],
        seq_len=config["seq_len"],
        batch_size=config["batch_size"],
        data_mode=config["data_mode"],
        random_seed=random_seed,
        input_mode=config.get("input_mode", "raw"),
        noise_std=config.get("noise_std", (0.005, 0.08)),
        noise_sampling=config.get("noise_sampling", "uniform"),
        noise_beta=config.get("noise_beta", (2.0, 5.0)),
        strain_type_weights=config.get("strain_type_weights"),
        fiber_seed_cycle=config.get("fiber_seed_cycle", 1),
        z_obs_mode=config.get("z_obs_mode", "fixed"),
        z_obs_fixed=config.get("z_obs_fixed", 145.0),
        phase_bias_mode=config.get("phase_bias_mode", "auto_quadrature"),
        force_strain_type=config.get("force_strain_type"),
        min_multi_freq_fraction=config.get("min_multi_freq_fraction", 0.0),
    )

    model = build_model(
        input_channels=config.get("input_channels", 1),
        seq_len=config["seq_len"],
        hidden_size=config["hidden_size"],
        dropout=config.get("dropout", 0.1),
        num_layers=config.get("num_layers", 1),
        activation=config.get("activation", "elu"),
        norm_type=config.get("norm_type", "batch"),
        norm_groups=config.get("norm_groups", 8),
        use_se=config.get("use_se", False),
        se_reduction=config.get("se_reduction", 8),
        zero_anchor=config.get("zero_anchor", False),
        model_name=config.get("model_name", "hybrid"),
    )

    init_model_path = config.get("init_model_path")
    if not init_model_path and bool(config.get("auto_resume", True)):
        candidate = config.get("save_path", "seed_net_best.pth")
        if candidate and os.path.exists(candidate):
            init_model_path = candidate
            print(f"已启用自动续训，将从以下权重继续训练：{init_model_path}")

    load_pretrained_if_available(
        model,
        init_model_path=init_model_path,
        device="cpu",
    )

    trainer = Trainer(
        model=model,
        lr=config["lr"],
        weight_decay=config.get("weight_decay", 1e-4),
        loss_name=config.get("loss_name", "mse"),
        loss_kwargs=config.get("phase_loss"),
        fit_score_weights=config.get("fit_score_weights"),
        optimizer_name=config.get("optimizer", "adamw"),
        scheduler_name=config.get("scheduler", "onecycle"),
        augment_cfg=config.get("augment"),
        early_stop_patience=config.get("early_stop_patience", 0),
        mse_aux_weight=config.get("mse_aux_weight", 0.0),
        grad_clip_norm=config.get("grad_clip_norm", 1.0),
        ema_decay=config.get("ema_decay", 0.0),
    )

    fit_eval_loaders = prepare_fit_eval_loaders(
        seq_len=config["seq_len"],
        batch_size=config["batch_size"],
        data_mode=config["data_mode"],
        random_seed=2026,
        input_mode=config.get("input_mode", "raw"),
        noise_std=0.05,
        noise_sampling=config.get("noise_sampling", "uniform"),
        noise_beta=config.get("noise_beta", (2.0, 5.0)),
        fiber_seed_cycle=config.get("fiber_seed_cycle", 1),
        z_obs_mode=config.get("z_obs_mode", "fixed"),
        z_obs_fixed=config.get("z_obs_fixed", 145.0),
        phase_bias_mode=config.get("phase_bias_mode", "auto_quadrature"),
        strain_types=config.get("fit_eval_types", ("multi_freq", "sine", "random")),
        samples_per_type=config.get("fit_eval_samples_per_type", 48),
        phase_scale_ref=phase_scale,
        raw_scale_ref=raw_scale,
    )

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config["epochs"],
        save_path=config.get("save_path", "seed_net_best.pth"),
        fit_eval_loaders=fit_eval_loaders,
        fit_eval_every=config.get("fit_eval_every", 5),
        save_metadata=_build_save_metadata(
            config=config,
            phase_scale=phase_scale,
            raw_scale=raw_scale,
            init_model_path=init_model_path,
            random_seed=random_seed,
        ),
    )
    trainer.plot_losses("training_loss.png")

    print()
    print("训练完成！")
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="使用物理仿真数据训练 SEED-Net")
    parser.add_argument("--preset", choices=sorted(PRESET_CONFIGS.keys()), default="full")
    parser.add_argument("--num-samples", type=int, dest="num_samples")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, dest="batch_size")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seq-len", type=int, dest="seq_len")
    parser.add_argument("--hidden-size", type=int, dest="hidden_size")
    parser.add_argument("--num-layers", type=int, dest="num_layers")
    parser.add_argument("--dropout", type=float, dest="dropout")
    parser.add_argument("--init-model", type=str, dest="init_model_path")
    parser.add_argument("--save-path", type=str, dest="save_path")
    parser.add_argument("--weight-decay", type=float, dest="weight_decay")
    parser.add_argument("--optimizer", choices=("adamw", "adam"))
    parser.add_argument("--scheduler", choices=("onecycle", "cosine", "plateau"))
    parser.add_argument("--mse-aux-weight", type=float, dest="mse_aux_weight")
    parser.add_argument("--ema-decay", type=float, dest="ema_decay")
    parser.add_argument("--grad-clip", type=float, dest="grad_clip_norm")
    parser.add_argument("--norm-type", choices=("group", "batch", "instance", "none"), dest="norm_type")
    parser.add_argument("--norm-groups", type=int, dest="norm_groups")
    parser.add_argument("--random-seed", type=int, dest="random_seed")
    parser.add_argument("--noise-sampling", choices=("uniform", "beta"), dest="noise_sampling")
    parser.add_argument("--noise-beta-a", type=float, dest="noise_beta_a")
    parser.add_argument("--noise-beta-b", type=float, dest="noise_beta_b")
    parser.add_argument("--no-se", action="store_true", dest="disable_se")
    parser.add_argument("--no-zero-anchor", action="store_true", dest="disable_zero_anchor")
    parser.add_argument("--no-auto-resume", action="store_true", dest="disable_auto_resume")
    parser.add_argument("--min-multi-fraction", type=float, dest="min_multi_freq_fraction")
    parser.add_argument("--fit-eval-every", type=int, dest="fit_eval_every")
    parser.add_argument("--fit-eval-samples", type=int, dest="fit_eval_samples_per_type")
    parser.add_argument("--fit-eval-types", type=str, dest="fit_eval_types")
    parser.add_argument("--early-stop-patience", type=int, dest="early_stop_patience")
    parser.add_argument("--edge-threshold", type=float, dest="edge_threshold")
    parser.add_argument("--edge-width", type=int, dest="edge_width")
    parser.add_argument("--edge-boost", type=float, dest="edge_boost")
    parser.add_argument("--edge-curve-relax", type=float, dest="edge_curve_relax")
    parser.add_argument("--edge-weight", type=float, dest="edge_weight")
    return parser.parse_args(argv)


def main(argv=None):
    """CLI entry point."""
    args = parse_args(argv)
    use_se_override = False if args.disable_se else None
    zero_anchor_override = False if args.disable_zero_anchor else None
    auto_resume_override = False if args.disable_auto_resume else None
    fit_eval_types_override = None
    noise_beta_override = None

    if args.noise_beta_a is not None or args.noise_beta_b is not None:
        a = args.noise_beta_a if args.noise_beta_a is not None else 2.0
        b = args.noise_beta_b if args.noise_beta_b is not None else 5.0
        noise_beta_override = (a, b)
    if args.fit_eval_types:
        fit_eval_types_override = tuple(
            item.strip() for item in str(args.fit_eval_types).split(",") if item.strip()
        )

    config = build_config(
        preset=args.preset,
        overrides={
            "num_samples": args.num_samples,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seq_len": args.seq_len,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "init_model_path": args.init_model_path,
            "save_path": args.save_path,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer,
            "scheduler": args.scheduler,
            "mse_aux_weight": args.mse_aux_weight,
            "grad_clip_norm": args.grad_clip_norm,
            "ema_decay": args.ema_decay,
            "norm_type": args.norm_type,
            "norm_groups": args.norm_groups,
            "random_seed": args.random_seed,
            "noise_sampling": args.noise_sampling,
            "noise_beta": noise_beta_override,
            "use_se": use_se_override,
            "zero_anchor": zero_anchor_override,
            "auto_resume": auto_resume_override,
            "min_multi_freq_fraction": args.min_multi_freq_fraction,
            "fit_eval_every": args.fit_eval_every,
            "fit_eval_samples_per_type": args.fit_eval_samples_per_type,
            "fit_eval_types": fit_eval_types_override,
            "early_stop_patience": args.early_stop_patience,
        },
    )

    phase_loss_overrides = {}
    for key in ("edge_threshold", "edge_width", "edge_boost", "edge_curve_relax", "edge_weight"):
        value = getattr(args, key)
        if value is not None:
            phase_loss_overrides[key] = value
    if phase_loss_overrides:
        phase_loss_cfg = dict(config.get("phase_loss", {}))
        phase_loss_cfg.update(phase_loss_overrides)
        config["phase_loss"] = phase_loss_cfg

    run_training(config)

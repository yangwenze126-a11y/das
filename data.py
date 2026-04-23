"""Data preparation helpers for SEED-Net training."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from das_simulation import generate_physical_raw_data


def _print_data_summary(train_count, val_count, phase_scale, raw_scale):
    """Print a compact dataset summary for training logs."""
    total_count = int(train_count) + int(val_count)
    train_ratio = (float(train_count) / total_count) if total_count > 0 else 0.0
    val_ratio = (float(val_count) / total_count) if total_count > 0 else 0.0

    print(
        f"Data: total={total_count} | "
        f"train={train_count} ({train_ratio:.0%}) | "
        f"val={val_count} ({val_ratio:.0%})"
    )
    print(f"Norm: phase={phase_scale:.4f} | raw={raw_scale:.6f}")


def prepare_data(
    num_samples=512,
    seq_len=128,
    batch_size=32,
    val_ratio=0.2,
    data_mode="physics",
    random_seed=42,
    input_mode="raw",
    target_mode="full",
    noise_std=(0.005, 0.08),
    noise_sampling="uniform",
    noise_beta=(2.0, 5.0),
    strain_type_weights=None,
    fiber_seed_cycle=1,
    z_obs_mode="fixed",
    z_obs_fixed=145.0,
    phase_bias_mode="auto_quadrature",
    force_strain_type=None,
    min_multi_freq_fraction=0.0,
    Ts_slow=20e-6,
):
    """Prepare training and validation data."""
    print(f"Preparing data | mode={data_mode}")
    if data_mode == "physics":
        X, Y, phase_scale, raw_scale = generate_physical_raw_data(
            num_samples=num_samples,
            seq_len=seq_len,
            Ts_slow=Ts_slow,
            random_seed=random_seed,
            input_mode=input_mode,
            target_mode=target_mode,
            noise_std=noise_std,
            noise_sampling=noise_sampling,
            noise_beta=noise_beta,
            strain_type_weights=strain_type_weights,
            fiber_seed_cycle=fiber_seed_cycle,
            z_obs_mode=z_obs_mode,
            z_obs_fixed=z_obs_fixed,
            phase_bias_mode=phase_bias_mode,
            force_strain_type=force_strain_type,
            min_multi_freq_fraction=min_multi_freq_fraction,
        )
    else:
        raise ValueError(f"Unknown data_mode: {data_mode}")

    X = torch.FloatTensor(X)
    Y = torch.FloatTensor(Y)

    n_val = int(num_samples * val_ratio)
    n_train = num_samples - n_val

    split_generator = torch.Generator().manual_seed(int(random_seed))
    indices = torch.randperm(num_samples, generator=split_generator)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    X_train, Y_train = X[train_indices], Y[train_indices]
    X_val, Y_val = X[val_indices], Y[val_indices]

    train_dataset = TensorDataset(X_train, Y_train)
    val_dataset = TensorDataset(X_val, Y_val)

    use_pin_memory = bool(torch.cuda.is_available())
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin_memory,
    )

    _print_data_summary(
        train_count=len(train_dataset),
        val_count=len(val_dataset),
        phase_scale=phase_scale,
        raw_scale=raw_scale,
    )

    return train_loader, val_loader, phase_scale, raw_scale


def prepare_fit_eval_loaders(
    seq_len=128,
    batch_size=64,
    data_mode="physics",
    random_seed=2026,
    input_mode="raw",
    target_mode="full",
    noise_std=0.05,
    noise_sampling="uniform",
    noise_beta=(2.0, 5.0),
    fiber_seed_cycle=1,
    z_obs_mode="fixed",
    z_obs_fixed=145.0,
    phase_bias_mode="auto_quadrature",
    Ts_slow=20e-6,
    strain_types=("multi_freq", "sine"),
    samples_per_type=48,
    phase_scale_ref=None,
    raw_scale_ref=None,
):
    """
    Build deterministic per-type holdout loaders used for fit-driven checkpointing.
    """
    if data_mode != "physics":
        return {}

    if strain_types is None:
        strain_types = ("multi_freq", "sine")
    strain_types = tuple(str(s) for s in strain_types)
    samples_per_type = max(0, int(samples_per_type))
    if samples_per_type <= 0:
        return {}

    eval_loaders = {}
    for idx, strain_type in enumerate(strain_types):
        X, Y, phase_scale_eval, raw_scale_eval = generate_physical_raw_data(
            num_samples=samples_per_type,
            seq_len=seq_len,
            Ts_slow=Ts_slow,
            random_seed=int(random_seed + 97 * (idx + 1)),
            input_mode=input_mode,
            target_mode=target_mode,
            noise_std=noise_std,
            noise_sampling=noise_sampling,
            noise_beta=noise_beta,
            fiber_seed_cycle=fiber_seed_cycle,
            z_obs_mode=z_obs_mode,
            z_obs_fixed=z_obs_fixed,
            phase_bias_mode=phase_bias_mode,
            force_strain_type=strain_type,
            progress_every=0,
        )

        # Align holdout normalization with training-set normalization scales.
        raw_eval = X[..., 0].astype(np.float32) * float(raw_scale_eval)
        if raw_scale_ref is not None:
            X_eval = (raw_eval / max(float(raw_scale_ref), 1e-8))[..., None].astype(np.float32)
        else:
            X_eval = X.astype(np.float32)

        Y_eval = Y.astype(np.float32)
        if phase_scale_ref is not None:
            Y_eval = Y_eval * (float(phase_scale_eval) / (float(phase_scale_ref) + 1e-8))

        dataset = TensorDataset(
            torch.from_numpy(X_eval),
            torch.from_numpy(Y_eval),
        )
        eval_loaders[strain_type] = DataLoader(
            dataset,
            batch_size=max(1, int(batch_size)),
            shuffle=False,
            num_workers=0,
            pin_memory=bool(torch.cuda.is_available()),
        )

    return eval_loaders

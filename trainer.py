"""Training loop and checkpointing."""

from __future__ import annotations

import contextlib
import time

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .losses import PhaseConsistencyLoss

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DISPLAY_NAME_MAP = {
    "multi_freq": "multi",
    "random": "random",
    "sine": "sine",
    "chirp": "chirp",
    "onecycle": "OneCycle",
    "cosine": "Cosine",
    "plateau": "Plateau",
}

AUGMENT_LABELS = {
    "gain_std": "gain",
    "input_noise_std": "noise",
    "time_roll": "roll",
    "mixup_alpha": "mixup_a",
    "mixup_prob": "mixup_p",
}


def _display_name(name):
    """Map internal identifiers to short display names."""
    return DISPLAY_NAME_MAP.get(str(name), str(name))


def _format_scalar(value, decimals=3):
    """Format scalars without noisy trailing zeros."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        text = f"{float(value):.{int(decimals)}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text
    return str(value)


def _format_augment_cfg(cfg):
    """Format augmentation settings in one compact line."""
    if not cfg:
        return "off"
    parts = []
    ordered_keys = ["gain_std", "input_noise_std", "time_roll", "mixup_alpha", "mixup_prob"]
    seen = set()
    for key in ordered_keys:
        if key in cfg:
            seen.add(key)
            parts.append(f"{AUGMENT_LABELS.get(key, key)}={_format_scalar(cfg[key])}")
    for key in cfg:
        if key not in seen:
            parts.append(f"{AUGMENT_LABELS.get(key, key)}={_format_scalar(cfg[key])}")
    return ", ".join(parts)


def _format_weight_dict(weights):
    """Format fit-score weights in one compact line."""
    if not weights:
        return "off"
    parts = []
    ordered_keys = ["multi_freq", "random", "sine", "chirp"]
    seen = set()
    for key in ordered_keys:
        if key in weights:
            seen.add(key)
            parts.append(f"{_display_name(key)}={float(weights[key]):.2f}")
    for key, value in weights.items():
        if key not in seen:
            parts.append(f"{_display_name(key)}={float(value):.2f}")
    return ", ".join(parts)


class ModelEMA:
    """Exponential moving average for model parameters."""

    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {}
        self.backup = {}
        for name, tensor in model.state_dict().items():
            if torch.is_floating_point(tensor):
                self.shadow[name] = tensor.detach().clone()

    def update(self, model):
        one_minus = 1.0 - self.decay
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                if name in self.shadow:
                    self.shadow[name].mul_(self.decay).add_(tensor.detach(), alpha=one_minus)

    def apply_to(self, model):
        self.backup = {}
        state = model.state_dict()
        for name, ema_tensor in self.shadow.items():
            self.backup[name] = state[name].detach().clone()
            state[name].copy_(ema_tensor)

    def restore(self, model):
        if not self.backup:
            return
        state = model.state_dict()
        for name, tensor in self.backup.items():
            state[name].copy_(tensor)
        self.backup = {}


class Trainer:
    """SEED-Net trainer."""

    def __init__(
        self,
        model,
        device="cuda" if torch.cuda.is_available() else "cpu",
        lr=1e-3,
        weight_decay=1e-4,
        loss_name="mse",
        loss_kwargs=None,
        fit_score_weights=None,
        optimizer_name="adamw",
        scheduler_name="onecycle",
        augment_cfg=None,
        early_stop_patience=0,
        mse_aux_weight=0.0,
        grad_clip_norm=1.0,
        ema_decay=0.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.base_lr = float(lr)
        self.scheduler_name = str(scheduler_name or "onecycle").lower()
        self.scheduler = None
        self.step_scheduler_per_batch = False
        self.augment_cfg = dict(augment_cfg or {})
        self.early_stop_patience = max(0, int(early_stop_patience or 0))
        self.mse_aux_weight = max(0.0, float(mse_aux_weight or 0.0))
        self.grad_clip_norm = max(0.1, float(grad_clip_norm or 1.0))
        self.ema_decay = float(ema_decay or 0.0)

        default_fit_weights = {
            "multi_freq": 0.70,
            "random": 0.00,
            "sine": 0.30,
        }
        self.fit_score_weights = dict(default_fit_weights)
        if isinstance(fit_score_weights, dict):
            for key, value in fit_score_weights.items():
                if key in self.fit_score_weights and value is not None:
                    self.fit_score_weights[key] = float(value)

        opt_name = str(optimizer_name or "adamw").lower()
        if opt_name == "adam":
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )

        if loss_name == "phase_consistency":
            self.criterion = PhaseConsistencyLoss(**(loss_kwargs or {}))
        elif loss_name == "smooth_l1":
            self.criterion = torch.nn.SmoothL1Loss(beta=0.05)
        else:
            self.criterion = torch.nn.MSELoss()

        self.train_losses = []
        self.val_losses = []
        self.train_mse = []
        self.val_mse = []
        self.ema = ModelEMA(self.model, decay=self.ema_decay) if self.ema_decay > 0 else None

    def _configure_scheduler(self, epochs, steps_per_epoch):
        name = self.scheduler_name
        self.scheduler = None
        self.step_scheduler_per_batch = False
        if name == "onecycle":
            self.scheduler = optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.base_lr,
                epochs=max(1, int(epochs)),
                steps_per_epoch=max(1, int(steps_per_epoch)),
                pct_start=0.12,
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=150.0,
            )
            self.step_scheduler_per_batch = True
        elif name == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, int(epochs)),
                eta_min=max(self.base_lr * 0.05, 1e-6),
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=5,
            )

    @contextlib.contextmanager
    def _ema_scope(self):
        if self.ema is None:
            yield
            return
        self.ema.apply_to(self.model)
        try:
            yield
        finally:
            self.ema.restore(self.model)

    def _augment_batch(self, batch_x, batch_y):
        """Lightweight sequence augmentation for regression generalization."""
        if not self.augment_cfg:
            return batch_x, batch_y

        x = batch_x
        y = batch_y
        bsz = int(x.shape[0])
        if bsz <= 0:
            return x, y

        gain_std = float(self.augment_cfg.get("gain_std", 0.0))
        if gain_std > 0:
            gains = 1.0 + gain_std * torch.randn((bsz, 1, 1), device=x.device, dtype=x.dtype)
            x = x * gains

        noise_std = float(self.augment_cfg.get("input_noise_std", 0.0))
        if noise_std > 0:
            x = x + noise_std * torch.randn_like(x)

        max_roll = int(self.augment_cfg.get("time_roll", 0))
        if max_roll > 0:
            shifts = torch.randint(
                low=-max_roll,
                high=max_roll + 1,
                size=(bsz,),
                device=x.device,
            )
            for idx in range(bsz):
                shift = int(shifts[idx].item())
                if shift != 0:
                    x[idx] = torch.roll(x[idx], shifts=shift, dims=0)
                    y[idx] = torch.roll(y[idx], shifts=shift, dims=0)

        mixup_alpha = float(self.augment_cfg.get("mixup_alpha", 0.0))
        mixup_prob = float(self.augment_cfg.get("mixup_prob", 0.0))
        if mixup_alpha > 0 and mixup_prob > 0 and np.random.rand() < mixup_prob:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(bsz, device=x.device)
            x = lam * x + (1.0 - lam) * x[perm]
            y = lam * y + (1.0 - lam) * y[perm]

        return x, y

    def train_epoch(self, train_loader):
        """Train one epoch."""
        self.model.train()
        total_loss = 0.0
        total_mse = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            batch_x, batch_y = self._augment_batch(batch_x, batch_y)

            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            mse_loss = F.mse_loss(outputs, batch_y)
            loss_for_opt = loss + self.mse_aux_weight * mse_loss

            loss_for_opt.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)

            self.optimizer.step()
            if self.ema is not None:
                self.ema.update(self.model)
            if self.scheduler is not None and self.step_scheduler_per_batch:
                self.scheduler.step()

            total_loss += loss.item()
            total_mse += mse_loss.item()

        denom = max(1, len(train_loader))
        return total_loss / denom, total_mse / denom

    def validate(self, val_loader):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        total_mse = 0.0

        with self._ema_scope():
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs = self.model(batch_x)
                    loss = self.criterion(outputs, batch_y)
                    mse_loss = F.mse_loss(outputs, batch_y)

                    total_loss += loss.item()
                    total_mse += mse_loss.item()

        denom = max(1, len(val_loader))
        return total_loss / denom, total_mse / denom

    def evaluate_fit_benchmark(self, eval_loaders):
        """
        Evaluate per-type MSE on deterministic holdout sets.
        Returns (weighted_score, per_type_metrics).
        """
        self.model.eval()
        per_type = {}

        with self._ema_scope():
            with torch.no_grad():
                for strain_type, loader in eval_loaders.items():
                    all_mse = []
                    for batch_x, batch_y in loader:
                        batch_x = batch_x.to(self.device)
                        batch_y = batch_y.to(self.device)
                        pred = self.model(batch_x)
                        mse = torch.mean((pred - batch_y) ** 2, dim=1)
                        all_mse.extend(mse.detach().cpu().numpy().tolist())

                    if all_mse:
                        arr = np.asarray(all_mse, dtype=np.float64)
                        p90 = float(np.percentile(arr, 90))
                        trimmed = arr[arr <= p90]
                        trimmed_mean = float(trimmed.mean()) if trimmed.size > 0 else float(arr.mean())
                        per_type[strain_type] = {
                            "mean": float(arr.mean()),
                            "median": float(np.median(arr)),
                            "p90": p90,
                            "trimmed_mean": trimmed_mean,
                        }
                    else:
                        per_type[strain_type] = {
                            "mean": float("inf"),
                            "median": float("inf"),
                            "p90": float("inf"),
                            "trimmed_mean": float("inf"),
                        }

        weighted = 0.0
        weight_sum = 0.0
        for strain_type, weight in self.fit_score_weights.items():
            if strain_type in per_type:
                weighted += float(weight) * float(per_type[strain_type]["trimmed_mean"])
                weight_sum += float(weight)

        if weight_sum <= 0:
            weighted = (
                float(np.mean([v["trimmed_mean"] for v in per_type.values()]))
                if per_type
                else float("inf")
            )
        else:
            weighted /= weight_sum
        return weighted, per_type

    def train(
        self,
        train_loader,
        val_loader,
        epochs=100,
        save_path="best_model.pth",
        save_metadata=None,
        fit_eval_loaders=None,
        fit_eval_every=5,
    ):
        """Run the full training loop."""
        best_val_loss = float("inf")
        best_val_mse = float("inf")
        best_fit_score = float("inf")
        best_fit_metrics = None
        best_epoch = -1

        model_param_count = sum(p.numel() for p in self.model.parameters())

        print("\nTraining setup:")
        print(f"  device={self.device} | params={model_param_count:,}")
        print(f"  train={len(train_loader.dataset)} | val={len(val_loader.dataset)}")
        print(f"  optimizer={self.optimizer.__class__.__name__} | scheduler={_display_name(self.scheduler_name)}")
        extra_parts = []
        if self.mse_aux_weight > 0:
            extra_parts.append(f"aux_mse={self.mse_aux_weight:.3f}")
        if self.ema is not None:
            extra_parts.append(f"ema={self.ema_decay:.5f}")
        if self.early_stop_patience > 0:
            extra_parts.append(f"early_stop={self.early_stop_patience}")
        if extra_parts:
            print("  " + " | ".join(extra_parts))
        if self.augment_cfg:
            print(f"  augment={_format_augment_cfg(self.augment_cfg)}")
        if fit_eval_loaders:
            print(
                f"  holdout_every={max(1, int(fit_eval_every))} | "
                f"fit_weights={_format_weight_dict(self.fit_score_weights)}"
            )
        print("-" * 60)

        self._configure_scheduler(epochs=epochs, steps_per_epoch=len(train_loader))
        start_time = time.time()

        for epoch in range(epochs):
            train_loss, train_mse = self.train_epoch(train_loader)
            val_loss, val_mse = self.validate(val_loader)
            fit_score = None
            fit_metrics = None
            do_fit_eval = bool(fit_eval_loaders) and (
                epoch == 0 or (epoch + 1) % max(1, int(fit_eval_every)) == 0
            )
            if do_fit_eval:
                fit_score, fit_metrics = self.evaluate_fit_benchmark(fit_eval_loaders)

            self.train_losses.append(train_loss)
            self.train_mse.append(train_mse)
            self.val_losses.append(val_loss)
            self.val_mse.append(val_mse)

            if self.scheduler is not None and (not self.step_scheduler_per_batch):
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_mse)
                else:
                    self.scheduler.step()

            prev_best_val = best_val_loss
            prev_best_mse = best_val_mse
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch

            save_this_epoch = epoch == 0
            if fit_score is not None:
                mse_guard = (not np.isfinite(prev_best_mse)) or (val_mse <= prev_best_mse * 1.12)
                if fit_score < best_fit_score and mse_guard:
                    best_fit_score = fit_score
                    best_fit_metrics = fit_metrics
                    save_this_epoch = True

            if val_mse < prev_best_mse * 0.995:
                save_this_epoch = True
            elif fit_score is None and val_loss < prev_best_val:
                save_this_epoch = True

            if save_this_epoch:
                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "ema_state_dict": (self.ema.shadow if self.ema is not None else None),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "train_loss": train_loss,
                    "train_mse": train_mse,
                    "val_loss": val_loss,
                    "val_mse": val_mse,
                    "best_val_mse": best_val_mse,
                    "fit_score": fit_score,
                    "fit_metrics": fit_metrics,
                    "best_fit_score": best_fit_score,
                    "best_fit_metrics": best_fit_metrics,
                }
                if save_metadata:
                    checkpoint.update(save_metadata)
                torch.save(checkpoint, save_path)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                elapsed = time.time() - start_time
                fields = [
                    f"Epoch {epoch + 1:3d}/{epochs}",
                    f"ValMSE {val_mse:.6f}",
                    f"Best {best_val_mse:.6f}",
                    f"TrainLoss {train_loss:.6f}",
                    f"{elapsed:.1f}s",
                ]
                print(" | ".join(fields))

            if self.early_stop_patience > 0 and best_epoch >= 0:
                stale_epochs = epoch - best_epoch
                if stale_epochs >= self.early_stop_patience:
                    print(
                        f"Early stop at epoch {epoch + 1} | "
                        f"no ValMSE improvement for {stale_epochs} epochs"
                    )
                    break

        print("-" * 60)
        summary_fields = [
            f"best ValMSE {best_val_mse:.6f}",
            f"best ValLoss {best_val_loss:.6f}",
        ]
        print("Training done | " + " | ".join(summary_fields))

        return self.train_losses, self.val_losses, self.train_mse, self.val_mse

    def plot_losses(self, save_path="training_loss.png"):
        """Plot training and validation loss curves."""
        fig, ax = plt.subplots(figsize=(7.2, 4.5))

        ax.plot(self.train_losses, label="Train Loss", linewidth=2.0)
        ax.plot(self.val_losses, label="Validation Loss", linewidth=2.0)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training and Validation Loss")
        ax.legend()
        ax.grid(True)

        fig.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved loss curves to {save_path}")

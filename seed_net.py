# -*- coding: utf-8 -*-
"""SEED-Net model definitions (hybrid-only runtime)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_activation(name: str) -> nn.Module:
    """Build an activation module from a short name."""
    if not name:
        return nn.ReLU(inplace=True)

    name = str(name).lower()
    if name == "elu":
        return nn.ELU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name in {"silu", "swish"}:
        return nn.SiLU(inplace=True)
    if name in {"lrelu", "leaky_relu"}:
        return nn.LeakyReLU(0.1, inplace=True)
    return nn.ReLU(inplace=True)


def _resolve_group_count(channels: int, desired_groups: int) -> int:
    channels = max(1, int(channels))
    groups = max(1, min(int(desired_groups), channels))
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return groups


def _build_norm1d(
    channels: int,
    norm_type: str = "group",
    groups: int = 8,
) -> nn.Module:
    norm_type = str(norm_type or "group").lower()
    channels = int(channels)
    if norm_type == "batch":
        return nn.BatchNorm1d(channels)
    if norm_type in {"group", "gn"}:
        g = _resolve_group_count(channels, groups)
        return nn.GroupNorm(g, channels)
    if norm_type in {"instance", "in"}:
        return nn.InstanceNorm1d(channels, affine=True)
    return nn.Identity()


def _ensure_btc_input(x: torch.Tensor) -> torch.Tensor:
    """Normalize input to [B, T, C] layout expected by SEED-Net models."""
    if x.ndim == 2:
        x = x.unsqueeze(-1)
    if x.ndim != 3:
        raise ValueError(f"Expected input with shape [B, T, C], got {tuple(x.shape)}")
    return x


class SqueezeExcite1d(nn.Module):
    """Lightweight channel attention for denoising noisy temporal features."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        channels = int(channels)
        hidden = max(4, channels // max(1, int(reduction)))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.pool(x)
        scale = self.fc1(scale)
        scale = self.act(scale)
        scale = self.fc2(scale)
        scale = torch.sigmoid(scale)
        return x * scale


class DepthwiseTCNBlock(nn.Module):
    """Depthwise-separable temporal residual block with gated mixing."""

    def __init__(
        self,
        channels: int,
        dilation: int = 1,
        dropout: float = 0.1,
        activation: str = "silu",
        norm_type: str = "group",
        norm_groups: int = 8,
        use_se: bool = True,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        channels = int(channels)
        dilation = max(1, int(dilation))
        self.norm1 = _build_norm1d(channels, norm_type=norm_type, groups=norm_groups)
        self.dwconv = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=channels,
        )
        self.pw_expand = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.mix_act = _build_activation(activation)
        self.pw_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm2 = _build_norm1d(channels, norm_type=norm_type, groups=norm_groups)
        self.se = (
            SqueezeExcite1d(channels, reduction=se_reduction)
            if use_se
            else nn.Identity()
        )
        self.drop = nn.Dropout(float(max(0.0, dropout)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.norm1(x)
        y = self.dwconv(y)
        y = self.pw_expand(y)
        y = F.glu(y, dim=1)
        y = self.mix_act(y)
        y = self.pw_proj(y)
        y = self.norm2(y)
        y = self.se(y)
        y = self.drop(y)
        return residual + y


class SEEDNetHybrid(nn.Module):
    """Hybrid SEED-Net: depthwise-TCN front-end + BiGRU sequence decoder."""

    def __init__(
        self,
        input_channels: int = 1,
        seq_len: int = 128,
        hidden_size: int = 160,
        num_layers: int = 2,
        dropout: float = 0.18,
        activation: str = "silu",
        norm_type: str = "group",
        norm_groups: int = 8,
        use_se: bool = True,
        se_reduction: int = 8,
        zero_anchor: bool = True,
    ) -> None:
        super().__init__()

        self.input_channels = int(input_channels)
        self.seq_len = int(seq_len)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.norm_type = str(norm_type)
        self.norm_groups = int(norm_groups)
        self.use_se = bool(use_se)
        self.se_reduction = int(se_reduction)
        self.zero_anchor = bool(zero_anchor)

        self.stem = nn.Sequential(
            nn.Conv1d(self.input_channels, self.hidden_size, kernel_size=5, padding=2),
            _build_norm1d(self.hidden_size, norm_type=self.norm_type, groups=self.norm_groups),
            _build_activation(self.activation),
        )
        self.stem_drop = nn.Dropout(self.dropout * 0.30) if self.dropout > 0 else nn.Identity()

        base_cycle = (1, 2, 4, 8)
        num_blocks = max(4, self.num_layers * 3)
        dilations = [base_cycle[i % len(base_cycle)] for i in range(num_blocks)]
        self.blocks = nn.ModuleList(
            [
                DepthwiseTCNBlock(
                    channels=self.hidden_size,
                    dilation=d,
                    dropout=self.dropout * 0.75,
                    activation=self.activation,
                    norm_type=self.norm_type,
                    norm_groups=self.norm_groups,
                    use_se=self.use_se,
                    se_reduction=self.se_reduction,
                )
                for d in dilations
            ]
        )

        self.pre_rnn = nn.Sequential(
            _build_norm1d(self.hidden_size, norm_type=self.norm_type, groups=self.norm_groups),
            nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=1),
            _build_activation(self.activation),
        )

        self.rnn_layers = max(1, min(3, self.num_layers))
        self.gru = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=self.rnn_layers,
            batch_first=True,
            dropout=self.dropout if self.rnn_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.skip_proj = nn.Linear(self.hidden_size, self.hidden_size * 2)
        self.post_rnn_norm = nn.LayerNorm(self.hidden_size * 2)

        head_hidden = max(24, self.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size * 2, head_hidden),
            _build_activation(self.activation),
            nn.Dropout(self.dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_btc_input(x)

        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.stem_drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.pre_rnn(x)

        x = x.transpose(1, 2)
        gru_out, _ = self.gru(x)
        x = self.post_rnn_norm(gru_out + self.skip_proj(x))

        x = self.head(x).squeeze(-1)
        if self.zero_anchor and x.shape[-1] > 0:
            x = x - x[:, :1]
        return x


class SEEDNet(SEEDNetHybrid):
    """Backward-compatible alias for legacy imports."""


def build_seed_model(model_name: str = "hybrid", **kwargs) -> nn.Module:
    """Factory for SEED-Net (hybrid-only implementation)."""
    name = str(model_name or "hybrid").lower()
    if name in {"hybrid", "hybrid_tcn_gru", "v4", "seed"}:
        return SEEDNetHybrid(**kwargs)
    raise ValueError(f"Unknown model_name: {model_name}")

class DifferentialPhaseLoss(nn.Module):
    """Blend point-wise and first-order difference losses."""

    def __init__(self, alpha: float = 0.5, beta: float = 0.05) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.base = nn.SmoothL1Loss(beta=float(beta))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        value_loss = self.base(pred, target)

        if pred.shape[-1] > 1 and target.shape[-1] > 1:
            pred_diff = pred[..., 1:] - pred[..., :-1]
            target_diff = target[..., 1:] - target[..., :-1]
            diff_loss = self.base(pred_diff, target_diff)
        else:
            diff_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)

        return (1.0 - self.alpha) * value_loss + self.alpha * diff_loss


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "SEEDNet",
    "SEEDNetHybrid",
    "build_seed_model",
    "DifferentialPhaseLoss",
    "count_parameters",
]

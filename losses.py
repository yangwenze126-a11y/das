"""Training loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhaseConsistencyLoss(nn.Module):
    """
    Combine value, difference, curvature, and multiscale constraints
    to stabilize phase-sequence fitting.
    """

    def __init__(
        self,
        value_weight=0.24,
        diff_weight=0.16,
        curvature_weight=0.02,
        edge_weight=0.08,
        multiscale_weight=0.20,
        pooled_weight=0.10,
        span_weight=0.12,
        stable_weight=0.03,
        tail_weight=0.05,
        mean_weight=0.05,
        extrema_weight=0.10,
        beta=0.05,
        edge_threshold=0.03,
        stable_threshold=0.008,
        edge_width=2,
        edge_boost=1.9,
        edge_curve_relax=0.75,
        amp_focus_weight=0.0,
        amp_focus_quantile=0.75,
        range_focus_weight=0.0,
        multiscale_strides=(2, 4, 8, 16, 32),
        pooled_kernels=(4, 8, 16),
        tail_window=16,
    ):
        super().__init__()
        self.value_weight = value_weight
        self.diff_weight = diff_weight
        self.curvature_weight = curvature_weight
        self.edge_weight = edge_weight
        self.multiscale_weight = multiscale_weight
        self.pooled_weight = pooled_weight
        self.span_weight = span_weight
        self.stable_weight = stable_weight
        self.tail_weight = tail_weight
        self.mean_weight = mean_weight
        self.extrema_weight = extrema_weight
        self.beta = float(beta)
        self.edge_threshold = edge_threshold
        self.stable_threshold = stable_threshold
        self.edge_width = int(edge_width)
        self.edge_boost = edge_boost
        self.edge_curve_relax = edge_curve_relax
        self.amp_focus_weight = max(0.0, float(amp_focus_weight))
        self.amp_focus_quantile = float(min(max(amp_focus_quantile, 0.5), 0.95))
        self.range_focus_weight = max(0.0, float(range_focus_weight))
        self.multiscale_strides = tuple(int(s) for s in multiscale_strides if int(s) > 1)
        self.pooled_kernels = tuple(int(k) for k in pooled_kernels if int(k) > 1)
        self.tail_window = max(1, int(tail_window))
        self.base = nn.SmoothL1Loss(beta=self.beta, reduction="none")

    @staticmethod
    def _masked_mean(loss_map, weight_map):
        return (loss_map * weight_map).sum() / (weight_map.sum() + 1e-8)

    def _build_edge_mask(self, target):
        # Edge is inferred from target phase first-order difference.
        target_diff_abs = torch.abs(target[:, 1:] - target[:, :-1])
        edge_core = (target_diff_abs > self.edge_threshold).float()

        edge_left = F.pad(edge_core, (1, 0))
        edge_right = F.pad(edge_core, (0, 1))
        edge_mask = torch.maximum(edge_left, edge_right)

        if self.edge_width > 0:
            kernel = 2 * self.edge_width + 1
            edge_mask = F.max_pool1d(
                edge_mask.unsqueeze(1),
                kernel_size=kernel,
                stride=1,
                padding=self.edge_width,
            ).squeeze(1)
        return edge_mask.clamp(0.0, 1.0)

    @staticmethod
    def _avg_pool_same(x, kernel_size):
        pad_left = kernel_size // 2
        pad_right = kernel_size - 1 - pad_left
        x = F.pad(x.unsqueeze(1), (pad_left, pad_right), mode="replicate")
        return F.avg_pool1d(x, kernel_size=kernel_size, stride=1).squeeze(1)

    def forward(self, pred, target):
        edge_mask = self._build_edge_mask(target)
        target_abs = torch.abs(target)
        if self.amp_focus_weight > 0:
            amp_q = torch.quantile(
                target_abs.detach(),
                q=self.amp_focus_quantile,
                dim=1,
                keepdim=True,
            )
            amp_mask = (target_abs >= amp_q).float()
        else:
            amp_mask = torch.zeros_like(target)

        target_range_full = target.max(dim=1, keepdim=True).values - target.min(dim=1, keepdim=True).values
        range_scale = target_range_full / (target_range_full.mean() + 1e-8)
        range_scale = torch.clamp(range_scale, min=0.8, max=1.8)
        range_gain = 1.0 + self.range_focus_weight * (range_scale - 1.0)

        one_like = torch.ones_like(pred)
        value_weight_map = (
            one_like
            + self.edge_boost * edge_mask
            + self.amp_focus_weight * amp_mask
        ) * range_gain

        value_loss_map = self.base(pred, target)
        value_loss = self._masked_mean(value_loss_map, value_weight_map)

        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        edge_mask_diff = torch.maximum(edge_mask[:, 1:], edge_mask[:, :-1])
        amp_mask_diff = torch.maximum(amp_mask[:, 1:], amp_mask[:, :-1])
        diff_weight_map = (
            torch.ones_like(pred_diff)
            + 0.6 * self.edge_boost * edge_mask_diff
            + 0.6 * self.amp_focus_weight * amp_mask_diff
        ) * range_gain
        diff_loss_map = self.base(pred_diff, target_diff)
        diff_loss = self._masked_mean(diff_loss_map, diff_weight_map)
        stable_mask = (torch.abs(target_diff) < self.stable_threshold).float()
        if torch.any(stable_mask > 0):
            stable_loss = self._masked_mean(diff_loss_map, stable_mask)
        else:
            stable_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)

        pred_curve = pred_diff[:, 1:] - pred_diff[:, :-1]
        target_curve = target_diff[:, 1:] - target_diff[:, :-1]
        edge_mask_curve = torch.maximum(edge_mask_diff[:, 1:], edge_mask_diff[:, :-1])
        amp_mask_curve = torch.maximum(amp_mask_diff[:, 1:], amp_mask_diff[:, :-1])
        curve_weight_map = 1.0 - self.edge_curve_relax * edge_mask_curve
        curve_weight_map = curve_weight_map + 0.35 * self.amp_focus_weight * amp_mask_curve
        curve_weight_map = torch.clamp(curve_weight_map, min=0.1)
        curvature_loss_map = self.base(pred_curve, target_curve)
        curvature_loss = self._masked_mean(curvature_loss_map, curve_weight_map)

        multiscale_losses = []
        for stride in self.multiscale_strides:
            if pred.shape[1] <= stride:
                continue
            pred_ms = pred[:, stride:] - pred[:, :-stride]
            target_ms = target[:, stride:] - target[:, :-stride]
            multiscale_losses.append(F.smooth_l1_loss(pred_ms, target_ms, beta=self.beta))
        if multiscale_losses:
            multiscale_loss = torch.stack(multiscale_losses).mean()
        else:
            multiscale_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)

        pooled_losses = []
        for kernel in self.pooled_kernels:
            if pred.shape[1] < kernel:
                continue
            pred_pool = self._avg_pool_same(pred, kernel)
            target_pool = self._avg_pool_same(target, kernel)
            pooled_losses.append(F.smooth_l1_loss(pred_pool, target_pool, beta=self.beta))
        if pooled_losses:
            pooled_loss = torch.stack(pooled_losses).mean()
        else:
            pooled_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)

        if torch.any(edge_mask > 0):
            edge_loss = self._masked_mean(value_loss_map, edge_mask)
        else:
            edge_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)

        pred_centered = pred - pred.mean(dim=1, keepdim=True)
        target_centered = target - target.mean(dim=1, keepdim=True)
        pred_std = pred_centered.std(dim=1)
        target_std = target_centered.std(dim=1)
        pred_range = pred.max(dim=1).values - pred.min(dim=1).values
        target_range = target_range_full.squeeze(1)
        span_loss = (
            0.5 * F.smooth_l1_loss(pred_std, target_std, beta=0.03)
            + 0.5 * F.smooth_l1_loss(pred_range, target_range, beta=0.04)
        )

        mean_loss = F.smooth_l1_loss(pred.mean(dim=1), target.mean(dim=1), beta=0.03)
        extrema_loss = (
            0.5 * F.smooth_l1_loss(pred.max(dim=1).values, target.max(dim=1).values, beta=0.04)
            + 0.5 * F.smooth_l1_loss(pred.min(dim=1).values, target.min(dim=1).values, beta=0.04)
        )

        tail = min(self.tail_window, pred.shape[1])
        tail_loss = F.smooth_l1_loss(pred[:, -tail:], target[:, -tail:], beta=self.beta)

        return (
            self.value_weight * value_loss
            + self.diff_weight * diff_loss
            + self.curvature_weight * curvature_loss
            + self.edge_weight * edge_loss
            + self.multiscale_weight * multiscale_loss
            + self.pooled_weight * pooled_loss
            + self.span_weight * span_loss
            + self.stable_weight * stable_loss
            + self.tail_weight * tail_loss
            + self.mean_weight * mean_loss
            + self.extrema_weight * extrema_loss
        )

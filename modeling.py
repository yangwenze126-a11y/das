"""Model construction and warm-start helpers."""

from __future__ import annotations

import os

import torch

from seed_net import build_seed_model


def build_model(
    input_channels=1,
    seq_len=128,
    hidden_size=160,
    dropout=0.1,
    num_layers=1,
    activation="elu",
    norm_type="batch",
    norm_groups=8,
    use_se=False,
    se_reduction=8,
    zero_anchor=False,
    model_name="hybrid",
):
    return build_seed_model(
        model_name=model_name,
        input_channels=input_channels,
        seq_len=seq_len,
        hidden_size=hidden_size,
        dropout=dropout,
        num_layers=num_layers,
        activation=activation,
        norm_type=norm_type,
        norm_groups=norm_groups,
        use_se=use_se,
        se_reduction=se_reduction,
        zero_anchor=zero_anchor,
    )


def load_pretrained_if_available(model, init_model_path=None, device="cpu"):
    if not init_model_path:
        return
    if not os.path.exists(init_model_path):
        print(f"未找到初始模型：{init_model_path}；将从头开始训练。")
        return

    checkpoint = torch.load(init_model_path, map_location=device)
    state_dict = checkpoint.get("ema_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        state_dict = checkpoint.get("model_state_dict", checkpoint)
    model_state = model.state_dict()

    matched = {}
    skipped = []
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            matched[key] = value
        else:
            skipped.append(key)

    model.load_state_dict(matched, strict=False)
    print(
        f"已加载初始模型：{init_model_path} | "
        f"匹配参数数={len(matched)} | 跳过参数数={len(skipped)}"
    )

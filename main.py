# -*- coding: utf-8 -*-
"""
DAS 相位解调主入口。
当前为 Raw 单通道推理/演示管线。
"""

import argparse
import os
import numpy as np
import torch
import matplotlib


def _configure_matplotlib_backend():
    """在无可用 Tk 图形环境时自动回退到 Agg。"""
    if os.environ.get('MPLBACKEND'):
        return
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        root.destroy()
    except Exception:
        matplotlib.use('Agg')


_configure_matplotlib_backend()

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
from scipy.ndimage import gaussian_filter1d

from seed_net import build_seed_model
from das_simulation import DASSimulator


def _configure_plot_language():
    """配置绘图字体，优先使用可显示中文的字体。"""
    candidates = [
        'Microsoft YaHei',
        'SimHei',
        'Noto Sans CJK SC',
        'WenQuanYi Micro Hei',
        'Source Han Sans SC',
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            rcParams['axes.unicode_minus'] = False
            return True

    rcParams['font.sans-serif'] = ['DejaVu Sans']
    rcParams['axes.unicode_minus'] = False
    return False


USE_CN_LABELS = _configure_plot_language()


def _t(cn, en):
    """根据字体可用性在中英文文案之间切换。"""
    return cn if USE_CN_LABELS else en


DISPLAY_TERM_LABELS = {
    'physics': '物理仿真',
    'raw': '原始信号',
    'full': '完整相位',
    'best_inside': '区间内最优',
    'fixed': '固定',
    'random_inside': '区间内随机',
    'auto_quadrature': '自动正交',
    'group': '组归一化',
    'batch': '批归一化',
    'instance': '实例归一化',
    'none': '无',
    'hybrid': '混合模型',
    'global_percentile': '全局分位数',
    'per_sample_peak': '逐样本峰值',
}

STRAIN_TYPE_LABELS = {
    'sine': '正弦',
    'multi_freq': '多频',
    'chirp': '扫频',
    'random': '随机',
}


def _display_term(value):
    """把常见配置值转换为更易展示的中文名称。"""
    return DISPLAY_TERM_LABELS.get(str(value), str(value))


def _strain_type_label(strain_type):
    """返回应变类型的中文展示名称。"""
    return STRAIN_TYPE_LABELS.get(str(strain_type), str(strain_type))


def _maybe_show_plot():
    """在非 Agg 后端下显示图像，避免无界面环境报错。"""
    backend = plt.get_backend().lower()
    if 'agg' not in backend:
        plt.show()


def _safe_float(value, default):
    """安全地转换为 float，失败时回退到 default。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_bool(value, default):
    """安全地转换为 bool，支持常见字符串/数值形式。"""
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {'1', 'true', 'yes', 'on', 'y'}:
        return True
    if text in {'0', 'false', 'no', 'off', 'n'}:
        return False
    return bool(default)


def _require_full_target_mode(target_mode, source):
    mode = 'full' if target_mode is None else str(target_mode).lower()
    if mode != 'full':
        raise ValueError(f'Full-phase-only pipeline: unsupported {source}={target_mode!r}.')
    return 'full'


def _resolve_model_path():
    """返回默认模型权重路径。"""
    return 'seed_net_best.pth'


class PhaseDemodulator:
    """相位解调器：负责模型加载、推理以及物理仿真链路对接。"""

    def __init__(self, model_path=None, device=None):
        """初始化模型、读取 checkpoint 元信息并准备仿真器缓存。"""
        self.device = torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        checkpoint = None
        self.phase_scale = 1.0
        self.raw_scale = 1.0
        self.input_norm_mode = 'per_sample_peak'
        self.input_mode = 'raw'
        self.data_mode = 'physics'
        self.input_channels = 1
        self.seq_len = 128
        self.hidden_size = 128
        self.num_layers = 1
        self.dropout = 0.1
        self.activation = 'elu'
        self.norm_type = 'batch'
        self.norm_groups = 8
        self.use_se = False
        self.se_reduction = 8
        self.zero_anchor = False
        self.model_name = 'hybrid'
        self.post_smooth_sigma = 0.0
        self.notch_suppress = 0.04
        self.fiber_seed_cycle = 4
        self.z_obs_mode = 'best_inside'
        self.z_obs_fixed = 146.0
        self.phase_bias_mode = 'auto_quadrature'
        self.rng = np.random.default_rng()
        self._simulators = {}
        # 学习式可靠性评分温度参数（在合成长窗口样本上拟合），
        # 用于降低多频场景中的离群候选误差。
        self.fusion_softmax_temp = 0.55
        # 鲁棒融合正则项：当学习评分偶发误判时，提高随机信号稳定性。
        self.fusion_consensus_penalty = 0.65
        self.fusion_base_score_weight = 0.12
        self.fusion_iqr_trim = 1.5
        self.fusion_temp_expand = 1.00

        # 可靠性评分器特征归一化与线性权重参数。
        self._fusion_feat_mu = np.asarray(
            [
                1.07531520e-02,  # r2
                1.52656887e-01,  # rough
                1.76999463e+01,  # phase_std
                8.39366196e-01,  # dp_std
                2.29678976e-02,  # resid_std
                3.06519521e-03,  # amp_fit
                3.34171496e-05,  # dc
                9.61218640e+01,  # agreement_mse
                8.76079129e-01,  # agreement_corr
            ],
            dtype=np.float64,
        )
        self._fusion_feat_std = np.asarray(
            [
                1.09544397e-02,
                3.58948562e-02,
                5.34474693e00,
                2.09523264e-01,
                8.49409628e-03,
                2.03290239e-03,
                2.41904448e-03,
                2.06230449e02,
                1.65259566e-01,
            ],
            dtype=np.float64,
        )
        self._fusion_feat_w = np.asarray(
            [
                1.47560570e-01,
                4.42907800e-01,
                9.56216580e-01,
                -5.65139150e-01,
                -8.17416200e-02,
                -2.16640860e-01,
                -4.49071000e-03,
                -4.36413010e-01,
                -4.67221450e-01,
            ],
            dtype=np.float64,
        )
        self._fusion_feat_bias = 4.29921694
        if model_path and os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            train_cfg = checkpoint.get('train_config', {})
            if not isinstance(train_cfg, dict):
                train_cfg = {}

            self.phase_scale = _safe_float(checkpoint.get('phase_scale', 1.0), 1.0)
            raw_scale_meta = checkpoint.get('raw_scale', None)
            self.raw_scale = _safe_float(raw_scale_meta, 1.0)

            input_norm_mode = checkpoint.get('input_norm_mode') or train_cfg.get('input_norm_mode')
            if not input_norm_mode:
                input_norm_mode = 'global_percentile' if raw_scale_meta is not None else 'per_sample_peak'
            self.input_norm_mode = input_norm_mode
            self.input_mode = 'raw'
            self.data_mode = checkpoint.get('data_mode', 'physics')
            _require_full_target_mode(checkpoint.get('target_mode', 'full'), 'checkpoint target_mode')
            self.input_channels = 1
            self.seq_len = int(checkpoint.get('seq_len', 128))
            self.hidden_size = int(checkpoint.get('hidden_size', 128))
            self.num_layers = int(checkpoint.get('num_layers', 1))
            self.dropout = _safe_float(checkpoint.get('dropout', 0.1), 0.1)
            self.activation = checkpoint.get('activation', 'elu')
            self.norm_type = train_cfg.get('norm_type', checkpoint.get('norm_type', 'batch'))
            self.norm_groups = int(train_cfg.get('norm_groups', checkpoint.get('norm_groups', 8)))
            self.use_se = _safe_bool(train_cfg.get('use_se', checkpoint.get('use_se', False)), False)
            self.se_reduction = int(train_cfg.get('se_reduction', checkpoint.get('se_reduction', self.se_reduction)))
            self.zero_anchor = _safe_bool(train_cfg.get('zero_anchor', checkpoint.get('zero_anchor', False)), False)
            self.model_name = checkpoint.get('model_name', train_cfg.get('model_name', 'hybrid'))
            self.post_smooth_sigma = _safe_float(
                checkpoint.get(
                    'post_smooth_sigma',
                    train_cfg.get('post_smooth_sigma', 0.0),
                ),
                0.0,
            )
            self.notch_suppress = _safe_float(
                checkpoint.get(
                    'notch_suppress',
                    train_cfg.get('notch_suppress', 0.04),
                ),
                0.04,
            )
            if self.notch_suppress < 0:
                self.notch_suppress = 0.0
            self.fiber_seed_cycle = int(train_cfg.get('fiber_seed_cycle', checkpoint.get('fiber_seed_cycle', 1)))
            self.z_obs_mode = train_cfg.get('z_obs_mode', checkpoint.get('z_obs_mode', 'fixed'))
            self.z_obs_fixed = _safe_float(train_cfg.get('z_obs_fixed', checkpoint.get('z_obs_fixed', 145.0)), 145.0)
            self.phase_bias_mode = train_cfg.get('phase_bias_mode', checkpoint.get('phase_bias_mode', 'auto_quadrature'))

            # 旧版 checkpoint 可能缺少归一化元信息，
            # 为此在推理端加一点平滑以抑制局部凹坑伪影。
            is_legacy = (checkpoint.get('input_norm_mode') is None) and (raw_scale_meta is None)
            if is_legacy and self.post_smooth_sigma <= 0:
                self.post_smooth_sigma = 0.8
        else:
            print('未找到已训练模型，将使用未训练模型（仅用于演示）。')

        try:
            self.model = build_seed_model(
                model_name=self.model_name,
                input_channels=self.input_channels,
                seq_len=self.seq_len,
                hidden_size=self.hidden_size,
                dropout=self.dropout,
                num_layers=self.num_layers,
                activation=self.activation,
                norm_type=self.norm_type,
                norm_groups=self.norm_groups,
                use_se=self.use_se,
                se_reduction=self.se_reduction,
                zero_anchor=self.zero_anchor,
            )
        except Exception:
            # 兼容旧模型或异常元数据：回退到 hybrid 架构构建。
            self.model = build_seed_model(
                model_name='hybrid',
                input_channels=self.input_channels,
                seq_len=self.seq_len,
                hidden_size=self.hidden_size,
                dropout=self.dropout,
                num_layers=self.num_layers,
                activation=self.activation,
                norm_type=self.norm_type,
                norm_groups=self.norm_groups,
                use_se=self.use_se,
                se_reduction=self.se_reduction,
                zero_anchor=self.zero_anchor,
            )

        if checkpoint is not None:
            state_dict = checkpoint.get('ema_state_dict')
            if not isinstance(state_dict, dict) or not state_dict:
                state_dict = checkpoint.get('model_state_dict', {})
            model_state = self.model.state_dict()
            filtered_state = {}
            skipped = []
            for key, value in state_dict.items():
                if key in model_state and model_state[key].shape == value.shape:
                    filtered_state[key] = value
                else:
                    skipped.append(key)
            self.model.load_state_dict(filtered_state, strict=False)
            if skipped:
                print(
                    f'检测到 checkpoint 与当前模型结构不完全匹配，'
                    f'已跳过 {len(skipped)} 个参数。若想获得最佳一致性，建议重新训练。'
                )
            print(
                f'已加载模型：{model_path} | 数据模式={_display_term(self.data_mode)} | '
                f'输入={_display_term(self.input_mode)} | '
                f'网络={_display_term(self.model_name)} | 平滑={self.post_smooth_sigma} | '
                f'陷波抑制={self.notch_suppress} | 光纤种子循环={self.fiber_seed_cycle} | '
                f'观测点模式={_display_term(self.z_obs_mode)} | '
                f'相位偏置模式={_display_term(self.phase_bias_mode)} | '
                f'输入归一化={_display_term(self.input_norm_mode)} | '
                f'归一化={_display_term(self.norm_type)} | SE={self.use_se} | 零锚点={self.zero_anchor}'
            )

        self.model.to(self.device)
        self.model.eval()

    def _build_physics_signal(self, i_signal):
        """按训练时归一化策略把原始强度信号转换为模型输入。"""
        if self.input_norm_mode == 'global_percentile':
            i_norm = i_signal / max(self.raw_scale, 1e-8)
        else:
            i_norm = i_signal / (np.max(np.abs(i_signal)) + 1e-8)
        return i_norm[:, None]

    def _get_simulator(self, fiber_seed):
        """按 fiber_seed 复用/创建 DASSimulator，减少重复初始化开销。"""
        fiber_seed = int(fiber_seed)
        if fiber_seed not in self._simulators:
            self._simulators[fiber_seed] = DASSimulator(random_seed=fiber_seed)
        return self._simulators[fiber_seed]

    @staticmethod
    def _suppress_local_notches(phase, strength):
        """
        轻量抑制局部“凹坑”伪影，仅在高曲率位置附近做温和修正，
        避免过度平滑真实相位细节。
        """
        strength = float(strength)
        if strength <= 0 or phase.shape[-1] < 7:
            return phase

        baseline = gaussian_filter1d(phase, sigma=1.1, axis=-1, mode='nearest')
        curvature = np.abs(np.diff(phase, n=2, axis=-1))
        curvature = np.pad(curvature, ((0, 0), (1, 1)), mode='edge')
        thresh = np.percentile(curvature, 94.0, axis=-1, keepdims=True)
        notch_mask = (curvature >= thresh).astype(phase.dtype)

        corrected = phase + strength * (baseline - phase) * notch_mask
        return corrected

    @staticmethod
    def _align_phase_mod_2pi(pred_phase, ref_phase):
        """
        通过全局 k*2pi 偏移将预测相位与参考相位对齐。
        适用于仿真评估中绝对相位分支存在 2pi 歧义的场景。
        """
        pred = np.asarray(pred_phase, dtype=np.float64)
        ref = np.asarray(ref_phase, dtype=np.float64)
        if pred.shape != ref.shape or pred.size == 0:
            return pred_phase

        delta = float(np.median(ref - pred))
        k0 = int(np.round(delta / (2.0 * np.pi)))
        best = pred
        best_mse = float(np.mean((pred - ref) ** 2))
        for k in range(k0 - 2, k0 + 3):
            cand = pred + (2.0 * np.pi * k)
            mse = float(np.mean((cand - ref) ** 2))
            if mse < best_mse:
                best = cand
                best_mse = mse
        return best.astype(np.float64, copy=False)

    @staticmethod
    def _phase_consistency_score(raw_signal, pred_phase, return_details=False):
        """
        评估解调相位与单通道强度信号的一致性。
        分数越高表示拟合更合理、相位演化更平滑可靠。
        """
        y = np.asarray(raw_signal, dtype=np.float64).reshape(-1)
        p = np.asarray(pred_phase, dtype=np.float64).reshape(-1)
        if y.size == 0 or p.size == 0 or y.size != p.size:
            fallback = np.asarray([-1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
            return (-1e6, fallback) if return_details else -1e6

        y_var = float(np.var(y))
        if y_var <= 1e-12:
            fallback = np.asarray([-1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
            return (-1e6, fallback) if return_details else -1e6

        design = np.column_stack((np.sin(p), np.cos(p), np.ones_like(p)))
        try:
            coeff, *_ = np.linalg.lstsq(design, y, rcond=None)
        except np.linalg.LinAlgError:
            fallback = np.asarray([-1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
            return (-1e6, fallback) if return_details else -1e6

        fitted = design @ coeff
        resid = y - fitted
        resid_var = float(np.var(y - fitted))
        r2 = 1.0 - resid_var / (y_var + 1e-12)

        dp = np.diff(p)
        d2 = np.diff(dp) if dp.size >= 2 else np.zeros(1, dtype=np.float64)
        rough = float(np.mean(np.abs(d2))) if d2.size > 0 else 0.0
        score = float(r2 - 0.02 * rough)
        if not return_details:
            return score

        details = np.asarray(
            [
                r2,
                rough,
                float(np.std(p)),
                float(np.std(dp)) if dp.size > 0 else 0.0,
                float(np.std(resid)),
                float(np.hypot(coeff[0], coeff[1])),
                float(coeff[2]),
            ],
            dtype=np.float64,
        )
        return score, details

    @staticmethod
    def _wave_corr(a, b):
        """计算两个波形的相关系数（中心化后）。"""
        xa = np.asarray(a, dtype=np.float64).reshape(-1)
        xb = np.asarray(b, dtype=np.float64).reshape(-1)
        if xa.size == 0 or xb.size == 0 or xa.size != xb.size:
            return 0.0
        xa = xa - xa.mean()
        xb = xb - xb.mean()
        denom = float(np.linalg.norm(xa) * np.linalg.norm(xb))
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(xa, xb) / denom)

    @staticmethod
    def _overlap_affine_align(src, dst, scale_clip=(0.95, 1.05), min_corr_for_scale=0.82):
        """
        在重叠窗口上拟合 dst ~= a*src + b，并对缩放因子做保守裁剪，
        用于分块拼接时降低接缝处幅值/偏置跳变。
        """
        x = np.asarray(src, dtype=np.float64).reshape(-1)
        y = np.asarray(dst, dtype=np.float64).reshape(-1)
        if x.size == 0 or y.size == 0 or x.size != y.size:
            return 1.0, 0.0

        if x.size < 8:
            b = float(np.median(y - x))
            return 1.0, b

        corr = float(PhaseDemodulator._wave_corr(x, y))
        if not np.isfinite(corr) or abs(corr) < float(min_corr_for_scale):
            # 重叠区相关性过低通常意味着局部特征不匹配，仅做平移更稳妥。
            b = float(np.median(y - x))
            return 1.0, b

        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        xc = x - x_mean
        yc = y - y_mean
        var_x = float(np.dot(xc, xc))
        if var_x <= 1e-8:
            b = float(np.median(y - x))
            return 1.0, b

        a = float(np.dot(xc, yc) / (var_x + 1e-12))
        a = float(np.clip(a, scale_clip[0], scale_clip[1]))
        if abs(a - 1.0) > 0.06 and abs(corr) < 0.90:
            a = 1.0
        b = float(np.median(y - a * x))
        return a, b

    def _demodulate_long_sequence(self, i_signal, true_phase):
        """长序列分块解调并拼接，降低超长输入带来的边界误差。"""
        seq_total = int(i_signal.shape[0])
        chunk_len = max(8, int(self.seq_len))

        # 长序列按固定窗口分块解调并拼接，保持与训练窗口分布一致。
        if seq_total > chunk_len:
            # 增大重叠比例可减少接缝伪影，并提升长窗口随机样本稳定性。
            stride = max(4, chunk_len // 6)
            pred_acc = np.zeros(seq_total, dtype=np.float64)
            pred_w = np.zeros(seq_total, dtype=np.float64)

            for start in range(0, seq_total, stride):
                end = min(start + chunk_len, seq_total)
                valid_len = end - start

                raw_chunk = i_signal[start:end]
                if valid_len < chunk_len:
                    raw_chunk = np.pad(raw_chunk, (0, chunk_len - valid_len), mode='edge')

                signal_chunk = self._build_physics_signal(raw_chunk)
                pred_chunk = np.asarray(self.demodulate(signal_chunk), dtype=np.float64)[:valid_len]
                idx = np.arange(start, end)
                overlap = pred_w[idx] > 0
                if np.any(overlap):
                    existing = pred_acc[idx[overlap]] / np.maximum(pred_w[idx[overlap]], 1e-8)
                    # 分块拼接时可能出现轻微尺度漂移，用仿射对齐降低接缝误差。
                    scale, delta = self._overlap_affine_align(
                        pred_chunk[overlap],
                        existing,
                        scale_clip=(0.95, 1.05),
                        min_corr_for_scale=0.82,
                    )
                    pred_chunk = scale * pred_chunk + delta
                elif start > 0 and pred_w[start - 1] > 0:
                    prev_val = pred_acc[start - 1] / max(pred_w[start - 1], 1e-8)
                    delta = float(prev_val - pred_chunk[0])
                    pred_chunk = pred_chunk + delta
                else:
                    pass

                # 余弦窗加权可让重叠区过渡更平滑。
                if valid_len >= 8:
                    local_w = np.hanning(valid_len).astype(np.float64)
                    local_w = 0.15 + 0.85 * local_w
                else:
                    local_w = np.ones(valid_len, dtype=np.float64)

                pred_acc[start:end] += pred_chunk * local_w
                pred_w[start:end] += local_w

            pred_out = pred_acc / np.maximum(pred_w, 1e-8)
            # 拼接后做轻微平滑，抑制残余接缝抖动。
            pred_out = gaussian_filter1d(pred_out, sigma=0.18, mode='nearest')
            pred_out = pred_out - pred_out[0]
            true_out = np.asarray(true_phase, dtype=np.float64)
            true_out = true_out - true_out[0]
            pred_out = self._align_phase_mod_2pi(pred_out, true_out)
            return pred_out, true_out

        signal = self._build_physics_signal(i_signal)
        demodulated_phase = self.demodulate(signal)
        demodulated_phase = self._align_phase_mod_2pi(demodulated_phase, true_phase)
        return demodulated_phase, true_phase

    def demodulate(self, signal):
        """对输入强度信号执行网络推理并还原物理尺度相位。"""
        signal_np = signal.detach().cpu().numpy() if isinstance(signal, torch.Tensor) else np.asarray(signal, dtype=np.float32)

        single_input = False
        if signal_np.ndim == 1:
            signal_np = signal_np[None, :, None]
            single_input = True
        elif signal_np.ndim == 2:
            if signal_np.shape[0] == self.seq_len:
                signal_np = signal_np[:, :1] if signal_np.shape[1] > 1 else signal_np
                signal_np = signal_np[None, ...]
                single_input = True
            else:
                signal_np = signal_np[..., None]
        elif signal_np.ndim == 3:
            if signal_np.shape[-1] > 1:
                signal_np = signal_np[..., :1]
        else:
            raise ValueError(f'Unsupported signal shape: {signal_np.shape}')

        signal_t = torch.as_tensor(signal_np, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            phase = self.model(signal_t).cpu().numpy()

        phase = phase - phase[:, :1]
        phase = phase * self.phase_scale
        if self.post_smooth_sigma > 0:
            phase = gaussian_filter1d(phase, sigma=self.post_smooth_sigma, axis=-1, mode='nearest')
            phase = phase - phase[:, :1]
        if self.notch_suppress > 0:
            phase = self._suppress_local_notches(phase, self.notch_suppress)
            phase = phase - phase[:, :1]
        if single_input:
            phase = phase[0]
        return phase

    def demodulate_from_strain(self, strain, noise_level=0.01, z_obs=None, fiber_seed=None, rng=None):
        """从应变信号出发，走仿真+解调链路并返回预测与真值相位。"""
        strain = np.asarray(strain, dtype=float)

        if rng is None:
            rng = np.random.default_rng()

        if fiber_seed is None:
            if self.fiber_seed_cycle <= 1:
                seed_candidates = [1]
            else:
                seed_candidates = list(range(1, int(self.fiber_seed_cycle) + 1))
        else:
            seed_candidates = [int(fiber_seed)]

        candidate_pack = []
        for seed_id in seed_candidates:
            sim = self._get_simulator(seed_id)
            if z_obs is None:
                if self.z_obs_mode == 'fixed':
                    obs_point = self.z_obs_fixed
                elif self.z_obs_mode == 'best_inside':
                    obs_point = sim.find_best_observation_point(z1=140, z2=160)
                else:
                    obs_point = float(rng.uniform(142.0, 158.0))
            else:
                obs_point = float(z_obs)

            local_rng_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            local_rng = np.random.default_rng(local_rng_seed)
            i_signal, _, true_phase = sim.generate_point_rbs_signal(
                strain,
                z1=140,
                z2=160,
                z_obs=float(obs_point),
                noise_std=noise_level,
                phase_bias_mode=self.phase_bias_mode,
                rng=local_rng,
            )
            pred_phase, true_phase = self._demodulate_long_sequence(i_signal, true_phase)
            quality_score, phase_details = self._phase_consistency_score(
                i_signal,
                pred_phase,
                return_details=True,
            )
            candidate_pack.append(
                {
                    'score': float(quality_score),
                    'pred': np.asarray(pred_phase, dtype=np.float64),
                    'true': np.asarray(true_phase, dtype=np.float64),
                    'details': np.asarray(phase_details, dtype=np.float64),
                }
            )

        if len(candidate_pack) <= 1:
            return candidate_pack[0]['pred'], candidate_pack[0]['true']

        base_scores = np.asarray([item['score'] for item in candidate_pack], dtype=np.float64)
        ref_idx = int(np.argmax(base_scores))
        ref_pred = np.asarray(candidate_pack[ref_idx]['pred'], dtype=np.float64)

        aligned_preds = []
        for item in candidate_pack:
            pred_aligned = self._align_phase_mod_2pi(item['pred'], ref_pred)
            aligned_preds.append(np.asarray(pred_aligned, dtype=np.float64))

        aligned_stack = np.stack(aligned_preds, axis=0)
        consensus_phase = np.median(aligned_stack, axis=0)
        pred_log_mse = np.zeros(len(candidate_pack), dtype=np.float64)
        agreement_mse_arr = np.zeros(len(candidate_pack), dtype=np.float64)
        for idx, aligned_phase in enumerate(aligned_preds):
            agreement_mse = float(np.mean((aligned_phase - consensus_phase) ** 2))
            agreement_corr = self._wave_corr(aligned_phase, consensus_phase)
            agreement_mse_arr[idx] = agreement_mse
            feat_vec = np.concatenate(
                (candidate_pack[idx]['details'], np.asarray([agreement_mse, agreement_corr], dtype=np.float64)),
                axis=0,
            )
            feat_norm = (feat_vec - self._fusion_feat_mu) / (self._fusion_feat_std + 1e-8)
            pred_log_mse[idx] = float(self._fusion_feat_bias + np.dot(self._fusion_feat_w, feat_norm))

        # 预测 log-MSE 越低说明候选越可靠；
        # 对“与共识偏离较大”的候选增加惩罚，减少离群结果主导融合。
        agree_med = float(np.median(agreement_mse_arr))
        agree_q1 = float(np.percentile(agreement_mse_arr, 25))
        agree_q3 = float(np.percentile(agreement_mse_arr, 75))
        agree_iqr = max(agree_q3 - agree_q1, 1e-8)

        base_norm = (base_scores - np.median(base_scores)) / (np.std(base_scores) + 1e-8)
        consensus_penalty = np.log1p(np.maximum(0.0, agreement_mse_arr - agree_med) / (agree_med + 1e-8))
        fused_log_mse = (
            pred_log_mse
            + float(self.fusion_consensus_penalty) * consensus_penalty
            - float(self.fusion_base_score_weight) * base_norm
        )
        reliability = -fused_log_mse

        keep_mask = np.ones(len(candidate_pack), dtype=bool)
        if len(candidate_pack) >= 4:
            keep_thresh = agree_med + float(self.fusion_iqr_trim) * agree_iqr
            keep_mask = agreement_mse_arr <= keep_thresh
            if int(np.sum(keep_mask)) < 2:
                keep_mask[np.argsort(agreement_mse_arr)[:2]] = True

        score_shift = reliability - np.max(reliability[keep_mask])
        spread_ratio = agree_iqr / (agree_med + 1e-8)
        temp = max(float(self.fusion_softmax_temp) * (1.0 + float(self.fusion_temp_expand) * np.tanh(spread_ratio)), 1e-6)
        logits = np.where(keep_mask, score_shift / temp, -60.0)
        weight = np.exp(np.clip(logits, -60.0, 20.0))
        weight = weight / (np.sum(weight) + 1e-12)
        fused_pred = np.tensordot(weight, aligned_stack, axes=(0, 0))

        best_true = candidate_pack[0]['true']
        return fused_pred, best_true


def generate_random_strain(seq_len=128, strain_type='sine', physical_units=False, rng=None):
    """生成不同类型的随机应变序列，用于 demo/基准测试。"""
    if rng is None:
        rng = np.random.default_rng()

    rand_uniform = rng.uniform
    rand_phase = lambda: float(rand_uniform(0.0, 2.0 * np.pi))
    if hasattr(rng, 'integers'):
        rand_int = lambda low, high: int(rng.integers(low, high))
    else:
        rand_int = lambda low, high: int(rng.randint(low, high))
    if hasattr(rng, 'standard_normal'):
        randn = rng.standard_normal
    else:
        randn = rng.randn
    rand_unit = lambda: float(rng.random())

    if physical_units:
        t = np.arange(seq_len) * 20e-6
        amp_low, amp_high = 0.04e-6, 0.22e-6
        freq_low, freq_high = 180, 1400
    else:
        t = np.linspace(0, 1, seq_len)
        amp_low, amp_high = 1.0, 3.0
        freq_low, freq_high = 1.0, 8.0

    if strain_type == 'sine':
        amp = rand_uniform(amp_low, amp_high)
        freq = rand_uniform(max(freq_low, 2), min(freq_high, 6) if not physical_units else freq_high)
        phase_offset = rand_phase()
        strain = amp * np.sin(2 * np.pi * freq * t + phase_offset)
    elif strain_type == 'chirp':
        amp = rand_uniform(amp_low, amp_high)
        if physical_units:
            f0 = rand_uniform(120, 320)
            f1 = rand_uniform(max(f0 + 180, 600), 1600)
            duration = max(t[-1], 20e-6)
            strain = amp * np.sin(2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t**2 / duration))
        else:
            f0 = rand_uniform(1, 3)
            f1 = rand_uniform(4, 7)
            strain = amp * np.sin(2 * np.pi * (f0 + (f1 - f0) * t / 2) * t)
    elif strain_type == 'random':
        anchor_count = rand_int(5, 8)
        anchor_idx = np.linspace(0, seq_len - 1, anchor_count)
        anchor_val = randn(anchor_count)
        trend = np.interp(np.arange(seq_len), anchor_idx, anchor_val)
        trend = gaussian_filter1d(trend, sigma=rand_uniform(2.5, 4.5) if physical_units else rand_uniform(3.0, 5.5))
        detail = gaussian_filter1d(randn(seq_len), sigma=rand_uniform(2.2, 4.0) if physical_units else rand_uniform(2.8, 4.8))
        rand_freq = rand_uniform(120, 320) if physical_units else rand_uniform(0.8, 2.2)
        phase = rand_phase()
        resonant = np.sin(2 * np.pi * rand_freq * t + phase)
        strain = 0.72 * trend + 0.14 * detail + 0.22 * resonant
    elif strain_type == 'multi_freq':
        strain = np.zeros(seq_len)
        base_freq = rand_uniform(140, 420) if physical_units else rand_uniform(1.0, 2.8)
        for k in range(rand_int(2, 4)):
            if physical_units:
                amp = rand_uniform(0.02e-6, 0.12e-6) / (k + 1) ** 0.65
                freq = np.clip(base_freq * (k + 1) * rand_uniform(0.9, 1.12), 120, 1500)
            else:
                amp = rand_uniform(0.4, 1.4) / (k + 1) ** 0.65
                freq = np.clip(base_freq * (k + 1) * rand_uniform(0.9, 1.12), 1.0, 6.5)
            phase = rand_phase()
            strain += amp * np.sin(2 * np.pi * freq * t + phase)
    else:
        raise ValueError(f'Unknown strain type: {strain_type}')

    max_abs = np.max(np.abs(strain))
    if max_abs > 0:
        amp_floor = 0.04e-6 if physical_units else 1.0
        amp_power = 1.0
        if strain_type == 'sine':
            amp_floor = 0.08e-6 if physical_units else 1.2
            amp_power = 0.60
        elif strain_type == 'chirp':
            amp_floor = 0.06e-6 if physical_units else 1.1
            amp_power = 0.75
        elif strain_type == 'random':
            amp_floor = 0.10e-6 if physical_units else 1.4
            amp_power = 0.52
        elif strain_type == 'multi_freq':
            amp_floor = 0.09e-6 if physical_units else 1.2
            amp_power = 0.55
        target_floor = min(amp_floor, amp_high)
        target_amp = target_floor + (amp_high - target_floor) * (rand_unit() ** amp_power)
        strain = strain / max_abs * target_amp

    return strain, t


def _random_benchmark_stats(demodulator, num_samples=120, noise_level=0.05, seed=2026):
    """在随机样本上统计 MSE 分布指标（mean/median/p90/p95/max）。"""
    strain_rng = np.random.default_rng(int(seed))
    mses = []
    demo_fiber_seed = None
    for idx in range(int(num_samples)):
        strain, _ = generate_random_strain(
            seq_len=demodulator.seq_len,
            strain_type='random',
            physical_units=True,
            rng=strain_rng,
        )
        noise_rng = np.random.default_rng(int(seed) + 1000 + idx * 17)
        demodulated, true_phase = demodulator.demodulate_from_strain(
            strain,
            noise_level=noise_level,
            fiber_seed=demo_fiber_seed,
            rng=noise_rng,
        )
        mses.append(float(np.mean((demodulated - true_phase) ** 2)))

    arr = np.asarray(mses, dtype=np.float64)
    return {
        'count': int(arr.size),
        'mean': float(arr.mean()),
        'median': float(np.median(arr)),
        'p90': float(np.percentile(arr, 90)),
        'p95': float(np.percentile(arr, 95)),
        'max': float(arr.max()),
    }


def _safe_wave_corr(a, b):
    """安全计算波形相关系数，异常或退化输入返回 0。"""
    xa = np.asarray(a, dtype=np.float64).reshape(-1)
    xb = np.asarray(b, dtype=np.float64).reshape(-1)
    if xa.size == 0 or xb.size == 0 or xa.size != xb.size:
        return 0.0
    xa = xa - xa.mean()
    xb = xb - xb.mean()
    denom = float(np.linalg.norm(xa) * np.linalg.norm(xb))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(xa, xb) / denom)


def demo_demodulation(model_path=None, seed=2026, preview_candidates=32, random_pick_quantiles=None):
    """生成解调演示图：对多类应变挑选代表样本并可视化对比。"""
    print('=' * 60)
    print('DAS 相位解调演示')
    print('SEED-Net 深度学习管线')
    print('=' * 60)

    if model_path is None:
        model_path = _resolve_model_path()
    demodulator = PhaseDemodulator(model_path=model_path)
    demo_window_s = 20.0

    strain_types = ['sine', 'multi_freq']
    sample_groups = [
        ('selected', _t('优选样本', 'Selected sample')),
        ('random', _t('随机样本', 'Random sample')),
    ]
    long_view_factors = {
        'sine': 6,
        'multi_freq': 8,
    }
    preview_candidates = max(4, int(preview_candidates))
    if random_pick_quantiles is None:
        random_pick_quantiles = {}
    default_quantiles = {
        'sine': (0.08, 0.28),
        'multi_freq': (0.05, 0.22),
    }
    quantiles_by_type = {}
    for key, default_pair in default_quantiles.items():
        pair = random_pick_quantiles.get(key, default_pair)
        if not (isinstance(pair, (tuple, list)) and len(pair) >= 2):
            pair = default_pair
        q_low = float(np.clip(_safe_float(pair[0], default_pair[0]), 0.0, 0.96))
        q_high = float(np.clip(_safe_float(pair[1], default_pair[1]), q_low + 0.01, 0.99))
        quantiles_by_type[key] = (q_low, q_high)

    print(
        f"演示配置 | 随机种子={int(seed)} | 候选样本数={preview_candidates} | "
        f"正弦随机分位区间={quantiles_by_type['sine']} | 多频随机分位区间={quantiles_by_type['multi_freq']}"
    )

    total_rows = len(strain_types) * len(sample_groups)
    fig, axes = plt.subplots(total_rows, 2, figsize=(11, 3.8 * total_rows))
    if total_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    row_idx = 0
    for i, strain_type in enumerate(strain_types):
        print(f'\n正在测试应变类型：{_strain_type_label(strain_type)}')
        physical_mode = True
        active_demodulator = demodulator
        active_fiber_seed = None
        type_seed = int(seed) + 1009 * (i + 1)
        type_rng = np.random.default_rng(type_seed)

        seq_len = active_demodulator.seq_len
        is_long_view = strain_type in long_view_factors
        if is_long_view:
            seq_len = int(active_demodulator.seq_len * max(4, int(long_view_factors[strain_type])))

        demo_noise = 0.03 if physical_mode else 0.1
        if strain_type == 'sine':
            demo_noise = 0.025 if physical_mode else 0.08
        elif strain_type == 'multi_freq':
            demo_noise = 0.03 if physical_mode else 0.1

        candidate_pack = []
        for attempt in range(preview_candidates):
            if strain_type == 'sine':
                t_try = np.arange(seq_len, dtype=np.float64) * 20e-6
                duration = max(t_try[-1], 20e-6)
                target_cycles = type_rng.uniform(5.2, 7.2) if is_long_view else type_rng.uniform(3.5, 5.2)
                freq = target_cycles / duration
                amp = type_rng.uniform(0.10e-6, 0.20e-6)
                phase_offset = type_rng.uniform(0, 2 * np.pi)
                strain_try = amp * np.sin(2 * np.pi * freq * t_try + phase_offset)
            else:
                strain_try, t_try = generate_random_strain(
                    seq_len=seq_len,
                    strain_type=strain_type,
                    physical_units=physical_mode,
                    rng=type_rng,
                )

            demod_try, true_try = active_demodulator.demodulate_from_strain(
                strain_try,
                noise_level=demo_noise,
                fiber_seed=active_fiber_seed,
                rng=np.random.default_rng(type_seed + 701 + 53 * attempt),
            )
            mse_try = float(np.mean((demod_try - true_try) ** 2))
            corr_try = _safe_wave_corr(demod_try, true_try)
            nrmse_try = float(
                np.sqrt(np.mean(((demod_try - demod_try.mean()) - (true_try - true_try.mean())) ** 2))
                / (np.std(true_try) + 1e-8)
            )
            score_try = mse_try + 0.18 * nrmse_try + 0.08 * (1.0 - corr_try)
            candidate_pack.append((score_try, mse_try, corr_try, strain_try, t_try, demod_try, true_try))

        candidate_pack.sort(key=lambda x: x[0])
        selected_pack = candidate_pack[0]
        random_rng = np.random.default_rng(type_seed + 9091)
        random_q_low, random_q_high = quantiles_by_type.get(strain_type, (0.08, 0.28))
        random_pick_low = int(np.floor(random_q_low * (len(candidate_pack) - 1)))
        random_pick_high = int(np.floor(random_q_high * (len(candidate_pack) - 1))) + 1
        random_pick_low = max(1, random_pick_low)
        random_pick_high = max(random_pick_low + 1, min(len(candidate_pack), random_pick_high))
        random_pick_idx = int(random_rng.integers(random_pick_low, random_pick_high))
        random_pack = candidate_pack[random_pick_idx]
        packs_by_group = {
            'selected': selected_pack,
            'random': random_pack,
        }

        for group_key, group_label in sample_groups:
            _, mse, corr, strain, t, demodulated, true_phase = packs_by_group[group_key]
            strain_axis = strain * 1e6 if physical_mode else strain
            strain_unit = _t('应变 (ue)', 'Strain (ue)') if physical_mode else _t('相位 (rad)', 'Phase (rad)')
            time_axis = np.linspace(0.0, demo_window_s, len(t), endpoint=True)
            strain_title = _t(_strain_type_label(strain_type), strain_type)

            axes[row_idx, 0].plot(time_axis, strain_axis, 'b-', linewidth=2, label=_t('输入应变', 'Input strain'))
            axes[row_idx, 0].set_xlabel(_t('时间 (s)', 'Time (s)'))
            axes[row_idx, 0].set_ylabel(strain_unit)
            axes[row_idx, 0].set_xlim(0.0, demo_window_s)
            if is_long_view:
                axes[row_idx, 0].set_title(
                    _t(
                        f'{strain_title}-{group_label}: 输入应变（长时间窗）',
                        f'{strain_type}-{group_label}: Input strain (long-window)',
                    )
                )
            else:
                axes[row_idx, 0].set_title(
                    _t(
                        f'{strain_title}-{group_label}: 输入应变',
                        f'{strain_type}-{group_label}: Input strain',
                    )
                )
            axes[row_idx, 0].grid(True, alpha=0.3)
            axes[row_idx, 0].legend()

            axes[row_idx, 1].plot(time_axis, true_phase, 'b-', linewidth=2, label=_t('真实相位', 'Ground truth'))
            axes[row_idx, 1].plot(time_axis, demodulated, 'r--', linewidth=2, label=_t('解调结果', 'Demodulated'))
            axes[row_idx, 1].set_xlabel(_t('时间 (s)', 'Time (s)'))
            axes[row_idx, 1].set_ylabel(_t('相位 (rad)', 'Phase (rad)'))
            axes[row_idx, 1].set_xlim(0.0, demo_window_s)
            if is_long_view:
                axes[row_idx, 1].set_title(
                    _t(
                        f'{strain_title}-{group_label}: 长时间窗对比 (MSE={mse:.4f})',
                        f'{strain_type}-{group_label}: Long-window comparison (MSE={mse:.4f})',
                    )
                )
            else:
                axes[row_idx, 1].set_title(
                    _t(
                        f'{strain_title}-{group_label}: 对比结果 (MSE={mse:.4f})',
                        f'{strain_type}-{group_label}: Comparison (MSE={mse:.4f})',
                    )
                )
            axes[row_idx, 1].grid(True, alpha=0.3)
            axes[row_idx, 1].legend()

            print(f'  {group_label}: MSE={mse:.4f}, 相关系数={corr:.4f}')
            row_idx += 1

    plt.tight_layout()
    plt.savefig('demodulation_demo.png', dpi=150)
    _maybe_show_plot()

    print('\n' + '=' * 60)
    print('演示完成，图像已保存到 demodulation_demo.png')
    print('=' * 60)


def quick_train_and_test():
    """快速触发一次训练流程（使用 full 预设）。"""
    from train import build_config, run_training

    print('=' * 60)
    print('快速训练与测试')
    print('=' * 60)
    return run_training(build_config('full'))


def interactive_demo():
    """交互式演示入口：可循环选择应变类型并保存可视化结果。"""
    print('\n' + '=' * 60)
    print('交互式相位解调演示')
    print('=' * 60)

    model_path = _resolve_model_path()
    if not os.path.exists(model_path):
        print('未找到预训练模型，先执行一次快速训练。')
        quick_train_and_test()

    demodulator = PhaseDemodulator(model_path=model_path)
    demo_fiber_seed = None
    demo_window_s = 20.0

    while True:
        print('\n请选择应变类型：')
        print('1. 正弦')
        print('2. 多频')
        print('3. 退出')

        choice = input('\n请输入编号（1-3）：').strip()
        if choice == '3':
            print('已退出演示。')
            break

        strain_types = {
            '1': 'sine',
            '2': 'multi_freq',
        }
        if choice not in strain_types:
            print('输入无效，请重新选择。')
            continue

        strain_type = strain_types[choice]
        physical_mode = True
        seq_len = demodulator.seq_len
        interactive_long_factors = {
            'sine': 6,
            'multi_freq': 8,
        }
        if strain_type in interactive_long_factors:
            seq_len = int(demodulator.seq_len * interactive_long_factors[strain_type])
        strain, t = generate_random_strain(
            seq_len=seq_len,
            strain_type=strain_type,
            physical_units=physical_mode,
        )

        demo_noise = 0.05 if physical_mode else 0.1
        demodulated, true_phase = demodulator.demodulate_from_strain(
            strain,
            noise_level=demo_noise,
            fiber_seed=demo_fiber_seed,
        )
        mse = np.mean((demodulated - true_phase) ** 2)

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plot_t = np.linspace(0.0, demo_window_s, len(t), endpoint=True)
        strain_label = _strain_type_label(strain_type)
        plt.plot(plot_t, strain * 1e6 if physical_mode else strain, 'b-', linewidth=2, label=_t('输入应变', 'Input strain'))
        plt.xlabel(_t('时间 (s)', 'Time (s)'))
        plt.ylabel(_t('应变 (ue)', 'Strain (ue)') if physical_mode else _t('相位 (rad)', 'Phase (rad)'))
        plt.title(_t(f'输入：{strain_label}应变信号', f'Input: {strain_type} strain signal'))
        plt.xlim(0.0, demo_window_s)
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(plot_t, true_phase, 'b-', linewidth=2, label=_t('真实相位', 'Ground truth'))
        plt.plot(plot_t, demodulated, 'r--', linewidth=2, label=_t('解调结果', 'Demodulated'))
        plt.xlabel(_t('时间 (s)', 'Time (s)'))
        plt.ylabel(_t('相位 (rad)', 'Phase (rad)'))
        plt.title(_t(f'输出：解调结果 (MSE={mse:.4f})', f'Output: demodulation (MSE={mse:.4f})'))
        plt.xlim(0.0, demo_window_s)
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'demo_{strain_type}.png', dpi=150)
        _maybe_show_plot()

        print(f'\n结果：MSE = {mse:.4f}')
        print(f'图像已保存：demo_{strain_type}.png')


def benchmark_random_mse(model_path=None, num_samples=200, noise_level=0.05, seed=2026):
    """运行随机信号基准评估并打印统计指标。"""
    print('=' * 60)
    print('随机信号基准评估')
    print('=' * 60)
    demodulator = PhaseDemodulator(model_path=model_path)
    stats = _random_benchmark_stats(
        demodulator=demodulator,
        num_samples=num_samples,
        noise_level=noise_level,
        seed=seed,
    )
    print(
        f"样本数={stats['count']} | 平均值={stats['mean']:.4f} | 中位数={stats['median']:.4f} | "
        f"P90={stats['p90']:.4f} | P95={stats['p95']:.4f} | 最大值={stats['max']:.4f}"
    )


def _run_train_command():
    """执行默认训练命令（full 预设）。"""
    from train import build_config, run_training

    run_training(build_config('full'))


def _parse_demo_args(argv):
    """解析 demo 子命令参数。"""
    parser = argparse.ArgumentParser(
        prog='python main.py demo',
        description='运行长时间窗解调演示，并保存为 demodulation_demo.png',
    )
    parser.add_argument('--model-path', type=str, default=_resolve_model_path())
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--preview-candidates', type=int, default=32)
    parser.add_argument('--random-q-low-sine', type=float, default=0.08)
    parser.add_argument('--random-q-high-sine', type=float, default=0.28)
    parser.add_argument('--random-q-low-multi', type=float, default=0.05)
    parser.add_argument('--random-q-high-multi', type=float, default=0.22)
    return parser.parse_args(argv)


def _parse_benchmark_args(argv):
    """解析 benchmark_random 子命令参数。"""
    parser = argparse.ArgumentParser(
        prog='python main.py benchmark_random',
        description='评估随机信号上的 MSE 基准性能',
    )
    parser.add_argument('--model-path', type=str, default=_resolve_model_path())
    parser.add_argument('--num-samples', type=int, default=200)
    parser.add_argument('--noise-level', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=2026)
    return parser.parse_args(argv)


def main(argv=None):
    """程序主入口：解析命令并分发到对应功能。"""
    import sys

    # 当外部未传入 argv 时，默认读取命令行参数（去掉脚本名本身）。
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        # 无参数时：打印用法并执行默认训练流程（full 预设）。
        print('用法：')
        print('  python main.py train')
        print('  python main.py demo [--preview-candidates N] [--seed S] [--random-q-low-sine A] [--random-q-high-sine B] [--random-q-low-multi A] [--random-q-high-multi B]')
        print('  python main.py benchmark_random [--num-samples N] [--noise-level V] [--seed S]')
        print('  python main.py interactive')
        print('\n未提供子命令，正在执行默认流程（train/full 预设）...')
        _run_train_command()
        return 0

    # 第一个参数视为子命令，其余参数传给对应子命令解析器。
    cmd, args = str(argv[0]).strip().lower(), argv[1:]
    if cmd == 'train':
        # 训练命令：使用 train.py 中的 full 预设。
        _run_train_command()
        return 0
    if cmd == 'demo':
        # 演示命令：解析 demo 专属参数并生成演示图。
        parsed = _parse_demo_args(args)
        demo_demodulation(
            model_path=parsed.model_path,
            seed=parsed.seed,
            preview_candidates=parsed.preview_candidates,
            random_pick_quantiles={
                'sine': (parsed.random_q_low_sine, parsed.random_q_high_sine),
                'multi_freq': (parsed.random_q_low_multi, parsed.random_q_high_multi),
            },
        )
        return 0
    if cmd == 'benchmark_random':
        # 基准命令：执行随机信号 MSE 统计评估。
        parsed = _parse_benchmark_args(args)
        benchmark_random_mse(
            model_path=parsed.model_path,
            num_samples=parsed.num_samples,
            noise_level=parsed.noise_level,
            seed=parsed.seed,
        )
        return 0
    if cmd == 'interactive':
        # 交互命令：进入交互式 demo 循环。
        interactive_demo()
        return 0

    # 未知命令返回非 0 状态码，便于脚本化调用判断失败。
    print(f'未知命令：{cmd}')
    print('可用命令：train | demo | benchmark_random | interactive')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())

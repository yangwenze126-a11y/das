import numpy as np


def _require_full_target_mode(target_mode):
    """Keep backward-compatible signatures while rejecting removed diff-mode targets."""
    mode = "full" if target_mode is None else str(target_mode).lower()
    if mode != "full":
        raise ValueError("Full-phase-only pipeline: target_mode must be 'full'.")

class DASSimulator:
    """DAS/RBS 物理仿真器，封装散射、应变和相干检测相关计算。"""

    def __init__(
        self,
        fc=193e12,
        f0=80e6,
        m0=100,
        L=220,
        Fs=1000e6,
        w=50e-9,
        nf=1.5,
        random_seed=None,
    ):
        """初始化光纤与采样参数，并预生成静态散射体位置。"""
        self.fc = fc
        self.f0 = f0
        self.m0 = m0
        self.L = L
        self.N = int(m0 * L)
        self.Fs = Fs
        self.Ts = 1.0 / Fs
        self.w = w
        self.nf = nf
        self.c = 3e8
        self.v = self.c / nf
        self.p_e = 0.22
        self.one_minus_pe = 1.0 - self.p_e
        self.lambda0 = self.c / (self.fc + self.f0)
        self.alpha_RBS = 9.22e-5
        self.A_scatter = np.sqrt(self.alpha_RBS / m0)
        self.A_lo = 1.0
        self.attenu = 4.61e-5
        self.t = np.arange(0, 2 * L / self.v, self.Ts)
        self.len_t = len(self.t)
        self.dis = self.t * self.v / 2
        if random_seed is not None:
            np.random.seed(random_seed)
        self.Lm = np.sort(L * np.random.rand(self.N))
        self.t_delay_base = 2 * self.Lm / self.v
        self._phase_bias_cache = {}
        self._best_z_cache = {}

    def rectpuls(self, t, width):
        """返回以 0 为中心、宽度为 width 的矩形脉冲掩码。"""
        return np.where(np.abs(t) <= width / 2, 1.0, 0.0)

    def generate_scatter_signal(self, t_delay):
        """按整段时间轴计算所有散射体叠加后的复数回波。"""
        y_scatter = np.zeros(self.len_t, dtype=complex)
        atten = np.exp(-self.attenu * self.c * (t_delay / self.nf))
        for n in range(self.len_t):
            phase = 2 * np.pi * (self.fc + self.f0) * (self.t[n] - t_delay)
            pulse = np.abs(self.t[n] - t_delay - self.w / 2) <= self.w / 2
            y_scatter[n] = np.sum(self.A_scatter * np.exp(1j * phase) * atten * pulse)
        return y_scatter

    def generate_scatter_at_time(self, t_eval, t_delay):
        """只在单个观测时刻计算散射回波，适合点观测加速仿真。"""
        pulse_mask = np.abs(t_eval - t_delay - self.w / 2) <= self.w / 2
        if not np.any(pulse_mask):
            return 0j
        local_delay = t_delay[pulse_mask]
        phase = 2 * np.pi * (self.fc + self.f0) * (t_eval - local_delay)
        atten = np.exp(-self.attenu * self.c * (local_delay / self.nf))
        return np.sum(self.A_scatter * np.exp(1j * phase) * atten)

    def apply_strain(self, strain, z1, z2):
        """把 [z1, z2) 区间内的应变转换为各散射体的时延变化。"""
        t1 = 2 * z1 / self.v
        t2 = 2 * z2 / self.v
        t_delay = self.t_delay_base.copy()
        index_v1 = np.where((t1 <= self.t_delay_base) & (self.t_delay_base < t2))[0]
        index_v2 = np.where(t2 <= self.t_delay_base)[0]
        t_delay[index_v1] = self.t_delay_base[index_v1] + (
            self.t_delay_base[index_v1] - t1
        ) * self.one_minus_pe * strain
        t_delay[index_v2] = self.t_delay_base[index_v2] + (t2 - t1) * self.one_minus_pe * strain
        return t_delay

    def phase_from_strain(self, strain, z1, z2, z_obs=None, relative_to_first=True):
        """根据应变估算相位响应，并可转成相对首帧的相位变化。"""
        strain_arr = np.asarray(strain, dtype=np.float64)
        gauge_length = float(z2) - float(z1)
        phase_gain = (4.0 * np.pi * self.nf / self.lambda0) * gauge_length * self.one_minus_pe
        phase = phase_gain * strain_arr
        if relative_to_first and phase.size > 0:
            phase = phase - phase[0]
        return phase

    def coherent_detection(self, y_scatter):
        """将散射光与本振混频，返回实部、幅值和相位。"""
        y_lo = self.A_lo * np.exp(1j * 2 * np.pi * self.fc * self.t)
        y_sl = 2 * y_scatter * np.conj(y_lo)
        return np.real(y_sl), np.abs(y_sl), np.angle(y_sl)

    def find_best_observation_point(
        self,
        z1=140,
        z2=160,
        margin=2.0,
        num_candidates=33,
        strain_limit=0.18e-6,
    ):
        """在应变区间内搜索相位线性度更好的观测位置。"""
        key = (
            round(float(z1), 3),
            round(float(z2), 3),
            round(float(margin), 3),
            int(num_candidates),
            round(float(strain_limit), 12),
        )
        if key in self._best_z_cache:
            return self._best_z_cache[key]
        low = float(z1) + float(margin)
        high = float(z2) - float(margin)
        if low >= high:
            best_z = 0.5 * (float(z1) + float(z2))
            self._best_z_cache[key] = best_z
            return best_z

        def _score_candidate(z_obs):
            """综合幅值稳定性、线性相关性和相位平滑度给候选点打分。"""
            strain_probe = np.linspace(-float(strain_limit), float(strain_limit), 65)
            _, amplitude, phase = self.generate_point_rbs_signal(
                strain_probe,
                z1=z1,
                z2=z2,
                z_obs=float(z_obs),
                noise_std=0.0,
                phase_bias_mode="auto_quadrature",
                rng=np.random.default_rng(0),
            )
            amp_ratio = float(np.min(amplitude) / (np.max(amplitude) + 1e-12))
            phase_centered = phase - phase.mean()
            strain_centered = strain_probe - strain_probe.mean()
            corr = float(
                np.abs(
                    np.dot(phase_centered, strain_centered)
                    / (np.linalg.norm(phase_centered) * np.linalg.norm(strain_centered) + 1e-12)
                )
            )
            roughness = float(np.mean(np.abs(np.diff(phase, n=2)))) if len(phase) >= 3 else 0.0
            return 2.0 * amp_ratio + corr - 2.0 * roughness

        best_score = None
        best_z = 0.5 * (low + high)
        for z_obs in np.linspace(low, high, int(num_candidates)):
            score = _score_candidate(float(z_obs))
            if best_score is None or score > best_score:
                best_score = score
                best_z = float(z_obs)

        self._best_z_cache[key] = best_z
        return best_z

    def generate_point_rbs_signal(
        self,
        strain_signal,
        z1=140,
        z2=160,
        z_obs=None,
        noise_std=0.01,
        phase_bias_mode="auto_quadrature",
        rng=None,
    ):
        """生成单个观测点的拍频信号、幅值和理论相位序列。"""
        strain_signal = np.asarray(strain_signal, dtype=np.float64)
        if z_obs is None:
            z_obs = 0.5 * (z1 + z2)
        if rng is None:
            rng = np.random.default_rng()
        t_obs = 2 * z_obs / self.v + self.w / 2
        i_signal = np.zeros(len(strain_signal))
        amplitude = np.zeros(len(strain_signal))
        phase = self.phase_from_strain(
            strain_signal,
            z1=z1,
            z2=z2,
            z_obs=z_obs,
            relative_to_first=True,
        )
        y_lo = self.A_lo * np.exp(1j * 2 * np.pi * self.fc * t_obs)
        y_lo_conj = np.conj(y_lo)
        if phase_bias_mode == "auto_quadrature":
            key = (round(float(z_obs), 6), round(float(z1), 3), round(float(z2), 3))
            phase_bias = self._phase_bias_cache.get(key)
            if phase_bias is None:
                t_delay0 = self.apply_strain(0.0, z1, z2)
                y_scatter0 = self.generate_scatter_at_time(t_obs, t_delay0)
                y_sl0 = 2 * y_scatter0 * y_lo_conj
                phase_bias = 0.0 if np.abs(y_sl0) < 1e-12 else float(np.pi / 2 - np.angle(y_sl0))
                self._phase_bias_cache[key] = phase_bias
        else:
            phase_bias = 0.0
        phase_rot = np.exp(1j * phase_bias)
        for idx, strain in enumerate(strain_signal):
            t_delay = self.apply_strain(float(strain), z1, z2)
            y_scatter = self.generate_scatter_at_time(t_obs, t_delay)
            y_sl = 2 * y_scatter * y_lo_conj
            y_sl_meas = y_sl * phase_rot
            i_signal[idx] = np.real(y_sl_meas)
            amplitude[idx] = np.abs(y_sl)
        if noise_std > 0:
            signal_scale = max(np.max(amplitude), 1e-8)
            i_signal = i_signal + noise_std * signal_scale * rng.standard_normal(len(strain_signal))
        return i_signal, amplitude, phase


def generate_random_physical_strain(
    seq_len=128,
    Ts_slow=20e-6,
    strain_limit=0.3e-6,
    strain_type_weights=None,
    force_strain_type=None,
    rng=None,
):
    """随机生成更接近真实振动场景的应变序列。"""
    if rng is None:
        rng = np.random.default_rng()
    t = np.arange(seq_len) * Ts_slow
    effective_limit = min(float(strain_limit), 0.22e-6)
    strain_types = ["sine", "multi_freq", "chirp", "random"]
    if strain_type_weights is None:
        probs = np.array([0.30, 0.45, 0.12, 0.13], dtype=float)
    else:
        probs = np.array([strain_type_weights.get(name, 0.0) for name in strain_types], dtype=float)
        total = float(probs.sum())
        if total <= 0:
            raise ValueError(
                "strain_type_weights must contain positive weights for "
                "'sine'/'multi_freq'/'chirp'/'random'."
            )
        probs = probs / total
    if force_strain_type is None:
        strain_type = rng.choice(strain_types, p=probs)
    else:
        if force_strain_type not in strain_types:
            raise ValueError(f"Unknown force_strain_type: {force_strain_type}")
        strain_type = force_strain_type
    if strain_type == "sine":
        amp = rng.uniform(0.04e-6, effective_limit)
        freq = rng.uniform(180, 1400)
        phase0 = rng.uniform(0, 2 * np.pi)
        strain = amp * np.sin(2 * np.pi * freq * t + phase0)
    elif strain_type == "multi_freq":
        strain = np.zeros(seq_len)
        base_freq = rng.uniform(140, 420)
        for k in range(int(rng.integers(2, 4))):
            harmonic = (k + 1) * rng.uniform(0.9, 1.12)
            freq = np.clip(base_freq * harmonic, 120, 1500)
            amp = rng.uniform(0.02e-6, 0.12e-6) / (k + 1) ** 0.65
            phase0 = rng.uniform(0, 2 * np.pi)
            strain += amp * np.sin(2 * np.pi * freq * t + phase0)
    elif strain_type == "chirp":
        amp = rng.uniform(0.04e-6, effective_limit)
        f0 = rng.uniform(120, 320)
        f1 = rng.uniform(max(f0 + 180, 600), 1600)
        duration = max(t[-1], Ts_slow)
        phase0 = rng.uniform(0, 2 * np.pi)
        phase_traj = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * (t ** 2) / duration) + phase0
        strain = amp * np.sin(phase_traj)
    elif strain_type == "random":
        anchor_count = int(rng.integers(5, 8))
        anchor_idx = np.linspace(0, seq_len - 1, anchor_count)
        anchor_val = rng.standard_normal(anchor_count)
        trend = np.interp(np.arange(seq_len), anchor_idx, anchor_val)
        win_trend = int(rng.integers(9, 17))
        win_detail = int(rng.integers(7, 13))
        kernel_trend = np.ones(win_trend, dtype=np.float64) / float(win_trend)
        kernel_detail = np.ones(win_detail, dtype=np.float64) / float(win_detail)
        trend = np.convolve(trend, kernel_trend, mode="same")
        detail = np.convolve(rng.standard_normal(seq_len), kernel_detail, mode="same")
        rf = rng.uniform(120, 360)
        rp = rng.uniform(0, 2 * np.pi)
        resonant = np.sin(2 * np.pi * rf * t + rp)
        strain = 0.74 * trend + 0.14 * detail + 0.22 * resonant
    else:
        raise ValueError(f"Unsupported strain_type: {strain_type}")
    max_abs = np.max(np.abs(strain))
    if max_abs > 0:
        if strain_type == "sine":
            amp_floor, amp_power = 0.08e-6, 0.60
        elif strain_type == "multi_freq":
            amp_floor, amp_power = 0.09e-6, 0.55
        elif strain_type == "chirp":
            amp_floor, amp_power = 0.07e-6, 0.72
        else:
            amp_floor, amp_power = 0.10e-6, 0.50
        amp_low = min(amp_floor, effective_limit)
        target_amp = amp_low + (effective_limit - amp_low) * (rng.random() ** amp_power)
        strain = strain / max_abs * target_amp
    return strain, t, strain_type


def generate_physical_raw_data(
    num_samples=512,
    seq_len=128,
    z1=140,
    z2=160,
    Ts_slow=20e-6,
    strain_limit=0.3e-6,
    noise_std=(0.005, 0.08),
    noise_sampling="uniform",
    noise_beta=(2.0, 5.0),
    random_seed=42,
    fiber_seed_cycle=1,
    z_obs_mode="fixed",
    z_obs_fixed=145.0,
    phase_bias_mode="auto_quadrature",
    normalize_phase=True,
    input_mode="raw",
    target_mode="full",
    strain_type_weights=None,
    force_strain_type=None,
    min_multi_freq_fraction=0.0,
    progress_every=50,
    **sim_kwargs,
):
    """批量生成原始观测信号和对应相位标签，用于训练或评估。"""
    if input_mode != "raw":
        raise ValueError("Raw-only pipeline: input_mode must be 'raw'.")
    _require_full_target_mode(target_mode)
    if z_obs_mode not in ("fixed", "random_inside", "best_inside"):
        raise ValueError("z_obs_mode must be 'fixed', 'random_inside' or 'best_inside'.")
    valid_force_types = ("sine", "multi_freq", "chirp", "random")
    if force_strain_type is not None and force_strain_type not in valid_force_types:
        raise ValueError(f"force_strain_type must be one of {valid_force_types}, got {force_strain_type!r}")
    noise_sampling = str(noise_sampling or "uniform").lower()
    if noise_sampling not in ("uniform", "beta"):
        raise ValueError("noise_sampling must be 'uniform' or 'beta'.")
    if isinstance(noise_beta, (tuple, list, np.ndarray)) and len(noise_beta) >= 2:
        beta_a = max(0.1, float(noise_beta[0]))
        beta_b = max(0.1, float(noise_beta[1]))
    else:
        beta_a, beta_b = 2.0, 5.0
    rng = np.random.default_rng(random_seed)
    X = np.zeros((num_samples, seq_len, 1), dtype=np.float32)
    Y = np.zeros((num_samples, seq_len), dtype=np.float32)
    sim_template = DASSimulator(random_seed=1, **sim_kwargs)
    phase_limit = min(float(strain_limit), 0.22e-6)
    phase_scale = (
        (4.0 * np.pi * sim_template.nf / sim_template.lambda0)
        * (float(z2) - float(z1))
        * sim_template.one_minus_pe
        * phase_limit
    )
    simulators = {}
    fiber_seed_cycle = max(1, int(fiber_seed_cycle))
    obs_margin = min(2.0, max(0.5, 0.1 * (z2 - z1)))
    min_multi_freq_fraction = float(np.clip(min_multi_freq_fraction, 0.0, 1.0))
    forced_multi_count = min(num_samples, int(round(num_samples * min_multi_freq_fraction)))
    forced_multi_indices = set(rng.permutation(num_samples)[:forced_multi_count].tolist())
    for i in range(num_samples):
        if fiber_seed_cycle == 1:
            fiber_seed = 1
        else:
            fiber_seed = int(rng.integers(1, fiber_seed_cycle + 1))
        if fiber_seed not in simulators:
            simulators[fiber_seed] = DASSimulator(random_seed=fiber_seed, **sim_kwargs)
        sim = simulators[fiber_seed]
        sample_force_type = force_strain_type
        if sample_force_type is None and i in forced_multi_indices:
            sample_force_type = "multi_freq"
        strain_signal, _, _ = generate_random_physical_strain(
            seq_len=seq_len,
            Ts_slow=Ts_slow,
            strain_limit=strain_limit,
            strain_type_weights=strain_type_weights,
            force_strain_type=sample_force_type,
            rng=rng,
        )
        if z_obs_mode == "fixed":
            z_obs = float(np.clip(z_obs_fixed, z1 + 1e-6, z2 - 1e-6))
        elif z_obs_mode == "best_inside":
            z_obs = sim.find_best_observation_point(z1=z1, z2=z2)
        else:
            low = z1 + obs_margin
            high = z2 - obs_margin
            z_obs = 0.5 * (z1 + z2) if low >= high else float(rng.uniform(low, high))
        if isinstance(noise_std, (tuple, list, np.ndarray)):
            low = float(noise_std[0])
            high = float(noise_std[1])
            if noise_sampling == "beta":
                ratio = float(rng.beta(beta_a, beta_b))
                sample_noise_std = low + (high - low) * ratio
            else:
                sample_noise_std = float(rng.uniform(low, high))
        else:
            sample_noise_std = float(noise_std)
        i_signal, _, phase = sim.generate_point_rbs_signal(
            strain_signal,
            z1=z1,
            z2=z2,
            z_obs=z_obs,
            noise_std=sample_noise_std,
            phase_bias_mode=phase_bias_mode,
            rng=rng,
        )
        X[i] = i_signal[:, None].astype(np.float32)
        if normalize_phase:
            phase_label = phase / (phase_scale + 1e-8)
        else:
            phase_label = phase
        Y[i] = phase_label.astype(np.float32)
        if progress_every and (i + 1) % progress_every == 0:
            print(f"已生成物理样本 {i + 1}/{num_samples}")
    raw_scale = max(float(np.percentile(np.abs(X[..., 0].astype(np.float64)), 99.5)), 1e-8)
    X = (X / raw_scale).astype(np.float32)
    return X, Y, phase_scale, raw_scale

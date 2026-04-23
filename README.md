# DASV1.7

> 基于物理仿真的 DAS（Distributed Acoustic Sensing，分布式声学传感）单通道相位解调项目。  
> 仓库包含完整的**数据仿真、SEED-Net 模型训练、推理演示、批量可视化、论文图生成与结构图绘制**流程。

本 README 基于当前仓库文件与实际命令核对结果整理，适用于快速上手、复现实验、理解代码结构以及二次开发。

---

## 1. 项目概述

这个项目的目标是：  
**用物理仿真的 DAS 原始单通道强度信号作为输入，通过神经网络直接回归相位序列，实现单通道 DAS 相位解调。**

整个仓库不是单一脚本，而是一条完整流水线：

1. `das_simulation.py` 负责构建物理仿真器，生成应变、散射、相位和原始单通道强度信号。
2. `training/` 负责数据准备、模型构建、损失函数、训练循环和预设配置。
3. `seed_net.py` 定义当前使用的 `SEEDNetHybrid` 模型。
4. `main.py` 提供训练后的推理接口、演示命令、随机基准测试和交互式可视化。
5. `generate_paper_figures.py`、`batch_visualization/`、`diagram_project/` 提供论文图、批量样本图和架构图。

从工程角度看，它覆盖了以下关键问题：

- 如何构造符合 DAS 物理机理的训练数据。
- 如何将原始单通道强度信号映射为连续相位序列。
- 如何把数据归一化参数、模型配置和推理后处理一起保存在 checkpoint 中。
- 如何用脚本直接产出调试图、论文图和结构图，而不是只给模型文件。

---

## 2. 仓库当前包含什么

### 2.1 核心能力

- 物理仿真生成 DAS 原始单通道信号。
- 支持多种应变模式：`sine`、`multi_freq`、`chirp`、`random`。
- 支持噪声采样、观测点选择、不同散射种子循环。
- 使用 `SEEDNetHybrid` 执行单通道相位解调。
- 提供训练预设、验证集、拟合型 holdout 评估、EMA、早停、梯度裁剪。
- 自带预训练权重 `seed_net_best.pth`。
- 自带论文图、批量 batch 可视化、数据流程图、网络结构图生成脚本。

### 2.2 当前默认预训练权重信息

仓库自带 `seed_net_best.pth`，从 checkpoint 元信息读取到的关键配置如下：

| 项目 | 当前值 |
|---|---|
| `preset` | `full` |
| `epoch` | `227` |
| `seq_len` | `128` |
| `hidden_size` | `192` |
| `num_layers` | `2` |
| `dropout` | `0.14` |
| `activation` | `silu` |
| `model_name` | `hybrid` |
| `data_mode` | `physics` |
| `input_mode` | `raw` |
| `input_norm_mode` | `global_percentile` |
| `phase_scale` | `41.618328761397436` |
| `raw_scale` | `0.06304572597146034` |
| `fiber_seed_cycle` | `6` |
| `z_obs_mode` | `best_inside` |
| `z_obs_fixed` | `146.0` |
| `phase_bias_mode` | `auto_quadrature` |

这意味着：

- 默认模型就是为**物理仿真 raw 单通道输入**训练的。
- 输入不是 IQ 双通道，也不是传统解调后的相位，而是**单通道原始强度序列**。
- 推理时 `PhaseDemodulator` 会自动读取 checkpoint 中的归一化和后处理配置，无需手动重配。

---

## 3. 仓库目录结构

```text
DASV1.7/
├─ main.py                              # 主入口：demo / benchmark / interactive / 默认训练分发
├─ train.py                             # 训练入口兼容层，实际实现位于 training/
├─ das_simulation.py                    # DAS 物理仿真器与数据集生成
├─ seed_net.py                          # SEEDNetHybrid 模型定义
├─ seed_net_best.pth                    # 当前默认预训练权重
├─ requirements.txt                     # 核心依赖
├─ README_das_simulation.md             # 仅针对仿真模块的详细说明
├─ debug_check.py                       # 数据 / 模型 / loss / 单步训练检查脚本
├─ generate_paper_figures.py            # 论文图与性能统计生成脚本
├─ Demodulation_phase.m                 # MATLAB 相关脚本（传统/对照用途）
├─ demodulation_demo.png                # 主 demo 输出图（已有样例）
├─ training_loss.png                    # 训练损失图（已有样例）
│
├─ training/
│  ├─ __init__.py
│  ├─ data.py                           # 数据集生成与 DataLoader
│  ├─ losses.py                         # PhaseConsistencyLoss
│  ├─ modeling.py                       # 模型构建与预训练权重加载
│  ├─ presets.py                        # full / cpu_debug 预设
│  ├─ runner.py                         # 训练 CLI 与训练 orchestrator
│  └─ trainer.py                        # Trainer、EMA、训练/验证/保存逻辑
│
├─ batch_visualization/
│  ├─ README.md                         # 批量可视化子模块说明
│  ├─ visualize_batches.py              # 保存 batch 样本图与 npz
│  └─ outputs/                          # 可视化结果目录
│
├─ diagram_project/
│  ├─ draw_dataset_generation_flow.py   # 数据生成流程图脚本
│  ├─ draw_current_das_architecture.py  # 当前网络结构图脚本
│  ├─ das_dataset_generation_flow.png   # 数据流程图
│  └─ das_current_network_architecture.png
│
└─ figures/
   ├─ fig_test_samples.png              # 论文图：测试样本对比
   ├─ fig_noise_analysis.png            # 论文图：噪声分析
   ├─ fig_error_distribution.png        # 论文图：误差分布
   └─ fig_waterfall.png                 # 论文图：瀑布图
```

---

## 4. 运行环境与依赖

### 4.1 `requirements.txt`

仓库声明的核心依赖如下：

```txt
numpy>=1.21.0
torch>=1.9.0
matplotlib>=3.4.0
scipy>=1.7.0
```

### 4.2 推荐安装方式

先创建虚拟环境，再安装依赖：

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux / macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4.3 关于 PyTorch

`requirements.txt` 只写了 `torch>=1.9.0`。  
如果你需要 GPU 版本 PyTorch，请按你的 CUDA 环境从 PyTorch 官方渠道安装对应版本。

### 4.4 无图形界面环境说明

当前仓库已经做了无 GUI 环境兼容：

- `debug_check.py`
- `generate_paper_figures.py`
- `batch_visualization/visualize_batches.py`
- `diagram_project/*.py`

这些脚本都使用了 `Agg` 后端，可直接在服务器或无桌面环境中保存图片。

`main.py` 也增加了自动回退逻辑：如果本地 `Tk` 图形环境不可用，会自动切换到 `Agg`，因此 `demo` 命令在无图形界面环境里也能正常生成图片。

---

## 5. 30 秒快速上手

### 5.1 查看训练命令帮助

```bash
python train.py --help
```

### 5.2 直接运行主演示

```bash
python main.py demo
```

输出：

- 保存 `demodulation_demo.png`
- 控制台打印不同应变类型下的 MSE 和相关系数

### 5.3 做一轮轻量数据可视化

```bash
python batch_visualization/visualize_batches.py --num-batches 1 --samples-per-batch 4
```

输出：

- `batch_visualization/outputs/batch_01.png`
- `batch_visualization/outputs/batch_01.npz`

### 5.4 做一次完整的调试检查

```bash
python debug_check.py
```

输出：

- 数据 shape/range 检查
- 模型前向检查
- loss 梯度检查
- 单步训练是否能下降
- `debug_data.png`

---

## 6. 代码主线：这个项目到底怎么工作

可以把整个项目理解成 4 层：

### 第 1 层：物理仿真层

由 `das_simulation.py` 提供：

- `DASSimulator`
- `generate_random_physical_strain(...)`
- `generate_physical_raw_data(...)`

它负责从“应变”出发，构造：

1. 光纤中的散射点分布。
2. 应变作用下的传播延迟变化。
3. 单观测点处的散射场。
4. 本振混频后的单通道强度信号。
5. 对应的真实相位标签。

### 第 2 层：训练数据层

由 `training/data.py` 调用仿真器生成：

- 输入 `X`：形状 `[N, T, 1]`
- 标签 `Y`：形状 `[N, T]`
- `phase_scale`：相位归一化尺度
- `raw_scale`：原始强度归一化尺度

再切分出：

- 训练集 `train_loader`
- 验证集 `val_loader`
- 按应变类型构造的 holdout loaders（用于 fit-driven checkpoint）

### 第 3 层：神经网络建模层

由 `seed_net.py` 提供当前模型 `SEEDNetHybrid`。

整体结构是：

1. `Conv1d` stem 做输入投影。
2. 多个深度可分离 TCN 残差块提取局部时序特征。
3. `pre_rnn` 进一步整理通道特征。
4. `BiGRU` 建模全局时间依赖。
5. 全连接 head 输出每个时间点的相位估计。
6. 若启用 `zero_anchor`，则用第一个时间点作为零参考。

### 第 4 层：推理与后处理层

由 `main.py` 中的 `PhaseDemodulator` 完成：

- 自动加载 checkpoint。
- 自动读取训练时的缩放参数和模型结构超参数。
- 自动恢复 `phase_scale`、`raw_scale`、`post_smooth_sigma`、`notch_suppress` 等信息。
- 在长序列输入时执行分块解调与拼接，降低边界误差。
- 对多散射种子候选进行质量评估和鲁棒融合。

---

## 7. 物理仿真模块详解

文件：`das_simulation.py`

### 7.1 `DASSimulator`

这是项目的物理核心类，构造参数包括：

| 参数 | 含义 | 默认值 |
|---|---|---|
| `fc` | 光载波频率 | `193e12` |
| `f0` | 调制频率 | `80e6` |
| `m0` | 每米散射点密度 | `100` |
| `L` | 光纤长度（m） | `220` |
| `Fs` | 快时间采样率 | `1000e6` |
| `w` | 脉冲宽度（s） | `50e-9` |
| `nf` | 光纤折射率 | `1.5` |
| `random_seed` | 随机种子 | `None` |

### 7.2 关键方法

#### `generate_scatter_signal(t_delay)`

生成整条时间轴上的复散射信号。

#### `generate_scatter_at_time(t_eval, t_delay)`

只在单个观测时刻 `t_eval` 计算散射场，这也是数据生成时更常用的高效路径。

#### `apply_strain(strain, z1, z2)`

把应变作用到指定区间 `[z1, z2]`，更新散射点时延。

#### `phase_from_strain(strain, z1, z2, ...)`

根据应变直接计算相位变化。核心关系本质上是：

```text
phase ∝ gauge_length × strain
```

在代码中：

```python
phase_gain = (4.0 * np.pi * nf / lambda0) * gauge_length * (1 - p_e)
phase = phase_gain * strain
```

#### `find_best_observation_point(...)`

在应变区间内搜索更适合作为观测点的 `z_obs`，评分时综合考虑：

- 幅度稳定性
- 相位与应变的线性相关性
- 相位曲线粗糙度

#### `generate_point_rbs_signal(...)`

这是最关键的样本生成函数之一。给定一条应变序列，它会输出：

- `i_signal`：单通道强度序列
- `amplitude`：散射场包络
- `phase`：对应真实相位

### 7.3 随机应变类型

`generate_random_physical_strain(...)` 支持：

- `sine`
- `multi_freq`
- `chirp`
- `random`

每种信号不仅频率分布不同，振幅采样策略也不同，避免所有样本都落在过于单一的形状范围内。

### 7.4 批量数据生成

`generate_physical_raw_data(...)` 是训练数据总入口。

返回 4 个值：

```python
X, Y, phase_scale, raw_scale = generate_physical_raw_data(...)
```

其中：

- `X.shape == (num_samples, seq_len, 1)`
- `Y.shape == (num_samples, seq_len)`
- `phase_scale` 用于把归一化标签还原成真实相位尺度
- `raw_scale` 用于把 raw 单通道信号按全局百分位尺度归一化

### 7.5 常用参数

| 参数 | 说明 |
|---|---|
| `noise_std` | 噪声标准差，可为单值或区间 |
| `noise_sampling` | `uniform` 或 `beta` |
| `noise_beta` | beta 采样参数 |
| `fiber_seed_cycle` | 散射场随机种子循环数量 |
| `z_obs_mode` | `fixed` / `random_inside` / `best_inside` |
| `z_obs_fixed` | 固定观测点位置 |
| `phase_bias_mode` | 当前默认 `auto_quadrature` |
| `force_strain_type` | 强制应变类型 |
| `min_multi_freq_fraction` | 强制多频样本比例下限 |

---

## 8. 模型结构详解

文件：`seed_net.py`

### 8.1 当前主模型：`SEEDNetHybrid`

`SEEDNetHybrid` 是当前仓库唯一主实现，`build_seed_model(...)` 中也只支持 `hybrid` 系列别名。

### 8.2 模型组件

#### `SqueezeExcite1d`

轻量级通道注意力模块，用于在 noisy temporal feature 上做通道重标定。

#### `DepthwiseTCNBlock`

这是项目里最关键的局部时序块，主要由以下部分组成：

- 归一化
- depthwise temporal convolution
- pointwise expand
- GLU gated mixing
- pointwise projection
- 再次归一化
- 可选 SE
- dropout
- residual add

#### `SEEDNetHybrid`

主网络由以下结构串联而成：

1. `stem`
2. 一组 dilation 循环的 `DepthwiseTCNBlock`
3. `pre_rnn`
4. 双向 GRU
5. skip projection
6. layer norm
7. regression head

### 8.3 输入输出约定

模型期望输入布局为：

```text
[B, T, C]
```

当前默认：

```text
C = 1
```

输出为：

```text
[B, T]
```

即每个时间点一个相位值。

---

## 9. 训练系统详解

训练实现位于 `training/`。

### 9.1 `training/presets.py`

当前有两个主要预设：

| 预设 | 用途 |
|---|---|
| `full` | 完整训练，默认正式预设 |
| `cpu_debug` | 更轻量，适合快速调试 |

#### `full` 预设核心参数

| 参数 | 值 |
|---|---|
| `num_samples` | `5200` |
| `seq_len` | `128` |
| `batch_size` | `64` |
| `epochs` | `300` |
| `lr` | `2.0e-4` |
| `hidden_size` | `192` |
| `num_layers` | `2` |
| `dropout` | `0.14` |
| `activation` | `silu` |
| `norm_type` | `group` |
| `use_se` | `True` |
| `zero_anchor` | `True` |
| `loss_name` | `phase_consistency` |
| `optimizer` | `adamw` |
| `scheduler` | `cosine` |
| `noise_std` | `(0.002, 0.070)` |
| `noise_sampling` | `beta` |
| `fiber_seed_cycle` | `6` |
| `z_obs_mode` | `best_inside` |
| `min_multi_freq_fraction` | `0.45` |
| `save_path` | `seed_net_best.pth` |

#### `cpu_debug` 预设特点

- 样本数更少：`768`
- epoch 更少：`24`
- `hidden_size` 更小：`112`
- 调度器使用 `onecycle`
- 适合快速检查训练链路是否跑通

### 9.2 数据准备：`training/data.py`

主要函数：

- `prepare_data(...)`
- `prepare_fit_eval_loaders(...)`

功能：

- 生成训练 / 验证数据
- 切分 `train_loader` 和 `val_loader`
- 构造按应变类型分开的 deterministic holdout loaders

### 9.3 损失函数：`training/losses.py`

当前主损失是 `PhaseConsistencyLoss`，它不只是普通 MSE，而是把以下约束组合起来：

- value loss
- first-order diff loss
- curvature loss
- edge-aware loss
- multiscale loss
- pooled loss
- span / range loss
- stable-region loss
- tail loss
- mean loss
- extrema loss

这能让网络不只拟合点值，还拟合曲线的局部形状、边缘结构和整体动态范围。

### 9.4 训练器：`training/trainer.py`

`Trainer` 里实现了：

- `train_epoch`
- `validate`
- `evaluate_fit_benchmark`
- `train`
- `plot_losses`

还支持：

- EMA（`ModelEMA`）
- 学习率调度器：`onecycle` / `cosine` / `plateau`
- 轻量数据增强
- 梯度裁剪
- 提前停止
- fit-score 驱动的 checkpoint 策略

### 9.5 checkpoint 保存内容

训练得到的 checkpoint 不只是权重，还会保存：

- 模型结构超参数
- `phase_scale`
- `raw_scale`
- `input_norm_mode`
- `post_smooth_sigma`
- `notch_suppress`
- `fiber_seed_cycle`
- `z_obs_mode`
- `phase_bias_mode`
- `train_config`
- `ema_state_dict`

这也是为什么 `PhaseDemodulator` 可以自动恢复推理设置。

---

## 10. 训练命令

### 10.1 使用默认正式预设训练

```bash
python train.py --preset full
```

### 10.2 使用轻量调试预设训练

```bash
python train.py --preset cpu_debug
```

### 10.3 常用覆盖参数示例

```bash
python train.py --preset cpu_debug --epochs 10 --num-samples 512 --batch-size 16
```

```bash
python train.py --preset full --save-path my_seed_model.pth --random-seed 2026
```

```bash
python train.py --preset full --noise-sampling beta --noise-beta-a 2.2 --noise-beta-b 4.2
```

### 10.4 训练时会生成什么

训练结束后通常会得到：

- 模型权重，例如 `seed_net_best.pth`
- 损失曲线 `training_loss.png`

### 10.5 训练命令常用参数

| 参数 | 说明 |
|---|---|
| `--preset` | `cpu_debug` 或 `full` |
| `--num-samples` | 覆盖样本数 |
| `--epochs` | 覆盖训练轮数 |
| `--batch-size` | 覆盖 batch size |
| `--lr` | 学习率 |
| `--seq-len` | 序列长度 |
| `--hidden-size` | 隐藏维度 |
| `--num-layers` | 层数 |
| `--dropout` | dropout |
| `--init-model` | 指定 warm-start 模型 |
| `--save-path` | 权重保存路径 |
| `--optimizer` | `adamw` 或 `adam` |
| `--scheduler` | `onecycle` / `cosine` / `plateau` |
| `--ema-decay` | EMA 衰减 |
| `--grad-clip` | 梯度裁剪阈值 |
| `--norm-type` | `group` / `batch` / `instance` / `none` |
| `--noise-sampling` | `uniform` / `beta` |
| `--fit-eval-types` | 逗号分隔的 holdout 应变类型 |
| `--early-stop-patience` | 早停 patience |

---

## 11. 推理、演示与评估

文件：`main.py`

### 11.1 子命令概览

`main.py` 支持以下子命令：

```bash
python main.py train
python main.py demo
python main.py benchmark_random
python main.py interactive
```

### 11.2 重要注意事项

如果你直接运行：

```bash
python main.py
```

程序会打印 usage，然后**自动执行默认训练流程**。  
因此如果你只是想演示或推理，请务必显式加子命令。

### 11.3 运行 demo

```bash
python main.py demo
```

可选参数：

```bash
python main.py demo --model-path seed_net_best.pth --seed 2026 --preview-candidates 32
```

功能：

- 自动加载模型
- 在 `sine` 和 `multi_freq` 两类样本上生成对比图
- 保存 `demodulation_demo.png`
- 打印每类样本的 MSE 和相关系数

### 11.4 运行随机基准测试

```bash
python main.py benchmark_random
```

可选参数：

```bash
python main.py benchmark_random --num-samples 200 --noise-level 0.05 --seed 2026
```

功能：

- 在随机应变样本上统计解调误差
- 输出 `mean / median / p90 / p95 / max`

### 11.5 交互式 demo

```bash
python main.py interactive
```

功能：

- 在终端里选择 `sine` 或 `multi_freq`
- 保存 `demo_sine.png` 或 `demo_multi_freq.png`

### 11.6 Python API 推理示例

```python
from main import PhaseDemodulator
from das_simulation import generate_random_physical_strain

demod = PhaseDemodulator(model_path="seed_net_best.pth")
strain, _, strain_type = generate_random_physical_strain(seq_len=128)
pred_phase, true_phase = demod.demodulate_from_strain(strain, noise_level=0.03)
```

---

## 12. 批量可视化与论文图脚本

### 12.1 批量 batch 可视化

文件：`batch_visualization/visualize_batches.py`

示例：

```bash
python batch_visualization/visualize_batches.py --num-batches 3 --samples-per-batch 6
```

常用参数：

- `--preset`
- `--num-batches`
- `--samples-per-batch`
- `--out-dir`
- `--num-samples`
- `--batch-size`
- `--seq-len`
- `--ts-slow`
- `--random-seed`
- `--val-ratio`

输出：

- `batch_visualization/outputs/batch_XX.png`
- `batch_visualization/outputs/batch_XX.npz`

### 12.2 论文图生成

文件：`generate_paper_figures.py`

命令：

```bash
python generate_paper_figures.py
```

会生成：

- `figures/fig_test_samples.png`
- `figures/fig_noise_analysis.png`
- `figures/fig_error_distribution.png`
- `figures/fig_waterfall.png`

并打印性能统计表，包括：

- MSE
- RMSE
- MAE
- 推理时间

### 12.3 数据流程图与网络结构图

命令：

```bash
python diagram_project/draw_dataset_generation_flow.py
python diagram_project/draw_current_das_architecture.py
```

输出：

- `diagram_project/das_dataset_generation_flow.png`
- `diagram_project/das_current_network_architecture.png`

---

## 13. 调试与自检

文件：`debug_check.py`

命令：

```bash
python debug_check.py
```

它会依次检查：

1. 数据生成是否正常。
2. 模型前向输出 shape 是否正确。
3. loss 是否可计算、梯度是否存在。
4. 短训练过程中 loss 是否下降。

非常适合在以下场景使用：

- 刚改过 `das_simulation.py`
- 刚改过模型结构
- 刚改过 loss
- 新环境第一次装完依赖后做 sanity check

---

## 14. 关键数据格式说明

### 14.1 训练输入 `X`

```text
shape = [num_samples, seq_len, 1]
```

含义：

- 第 1 维：样本数
- 第 2 维：慢时间序列长度
- 第 3 维：通道数，当前固定为 1

内容：

- 经过 `raw_scale` 归一化的 raw 单通道强度信号

### 14.2 训练标签 `Y`

```text
shape = [num_samples, seq_len]
```

`Y` 是归一化后的完整相位轨迹。

### 14.3 缩放参数

```python
X, Y, phase_scale, raw_scale = generate_physical_raw_data(...)
```

恢复真实尺度时：

- 真实相位约为 `Y * phase_scale`
- 原始强度约为 `X * raw_scale`

---

## 15. 推荐使用路径

### 路径 A：只想快速看效果

```bash
python main.py demo
```

### 路径 B：想确认工程环境没问题

```bash
python debug_check.py
```

### 路径 C：想重新训练一个模型

```bash
python train.py --preset full
```

### 路径 D：想观察训练样本长什么样

```bash
python batch_visualization/visualize_batches.py --num-batches 2 --samples-per-batch 4
```

### 路径 E：想一次性出论文配图

```bash
python generate_paper_figures.py
```

---

## 16. 当前仓库里已经验证通过的命令

以下命令在当前仓库状态下已实际运行通过：

```bash
python train.py --help
python main.py demo --preview-candidates 4 --seed 2026
python batch_visualization/visualize_batches.py --num-batches 1 --samples-per-batch 2 --preset cpu_debug --num-samples 64 --batch-size 8
python debug_check.py
python generate_paper_figures.py
python diagram_project/draw_dataset_generation_flow.py
python diagram_project/draw_current_das_architecture.py
```

这意味着 README 中列出的主流程命令与当前仓库实现是一致的，而不是“只根据代码猜测”。

---

## 17. 常见问题与注意事项

### Q1：为什么 `main.py` 没参数时会开始训练？

因为 `main.py` 的默认逻辑就是“打印用法后执行默认训练流程”。  
如果你不想训练，请明确使用：

```bash
python main.py demo
```

### Q2：为什么有两个 README？

- 本文件 `README.md`：整个仓库级别说明。
- `README_das_simulation.md`：更偏重 `das_simulation.py` 物理仿真细节。

### Q3：训练时最重要的几个可调参数是什么？

优先关注：

- `seq_len`
- `num_samples`
- `noise_std`
- `noise_sampling`
- `fiber_seed_cycle`
- `z_obs_mode`
- `min_multi_freq_fraction`
- `hidden_size`
- `num_layers`

### Q4：这个项目是否依赖外部数据集？

当前主流程**不依赖外部数据集**。  
训练数据是在运行时由物理仿真即时生成的。

### Q5：为什么 checkpoint 里保存了那么多元数据？

因为这个项目的推理不仅依赖模型参数，还依赖：

- 输入归一化方式
- 输出尺度
- 目标模式
- 后处理策略

如果只保存裸权重，推理容易和训练配置不一致。

---

## 18. 二次开发建议

如果你准备在这个仓库上继续做实验，建议优先从以下位置入手：

### 18.1 修改数据分布

文件：

- `das_simulation.py`
- `training/presets.py`

可改内容：

- 噪声分布
- 应变类型比例
- 观测点策略
- 光纤散射种子策略

### 18.2 修改模型

文件：

- `seed_net.py`
- `training/modeling.py`

建议：

- 尽量保持 checkpoint 元信息同步保存
- 改模型输出语义时同步检查 `PhaseDemodulator.demodulate`

### 18.3 修改损失函数

文件：

- `training/losses.py`
- `training/presets.py`

建议：

- 改 loss 后优先跑 `python debug_check.py`
- 再用 `cpu_debug` 预设做快速 smoke training

### 18.4 修改推理后处理

文件：

- `main.py`

建议重点关注：

- 长序列分块拼接
- `phase_scale` 恢复
- `notch_suppress`
- 多候选融合评分逻辑

---

## 19. 相关文件入口速查

| 需求 | 建议先看哪个文件 |
|---|---|
| 看物理仿真怎么生成 | `das_simulation.py` |
| 看主模型结构 | `seed_net.py` |
| 看训练参数预设 | `training/presets.py` |
| 看训练主流程 | `training/runner.py` |
| 看训练循环细节 | `training/trainer.py` |
| 看推理入口 | `main.py` |
| 看 batch 可视化 | `batch_visualization/visualize_batches.py` |
| 看论文图生成 | `generate_paper_figures.py` |
| 看快速自检 | `debug_check.py` |

---

## 20. 总结

`DASV1.7` 不是“单个模型文件 + 一段训练代码”，而是一个完整的 DAS 相位解调实验仓库，特点在于：

- 用物理仿真生成训练数据，而不是依赖外部标注数据集。
- 使用单通道 raw 强度信号直接回归相位。
- 训练、推理、评估、可视化、论文配图都在同一仓库内闭环完成。
- checkpoint 保存了足够多的元信息，使训练配置和推理配置能够自动对齐。

如果你是第一次接触这个项目，最推荐的顺序是：

1. 先看本 README。
2. 再运行 `python debug_check.py`。
3. 然后运行 `python main.py demo`。
4. 最后按需阅读 `das_simulation.py`、`seed_net.py`、`training/`。

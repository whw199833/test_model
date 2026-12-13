# 2026-12-14 · Megatron financial_timeseries 链路冒烟测试

## 目的

在 Windows 的 RTX 3060 上，端到端跑通 `reference/Megatron-LM/examples/financial_timeseries`，确认数据格式、mask、loss、bf16 和评估都正常，作为后续实验的基础设施。**不评估 alpha。**

## 环境

| 项 | 值 |
|---|---|
| 机器 | 办公室 Windows（`ssh cursor-win`），RTX 3060 12GB，i7-12700F，16GB 内存，Windows 10 19045 |
| Python | `D:\venvs\ffm`，Python 3.13.3，torch 2.9.1+cu126，bf16 |
| 代码 | `src/test`，commit `ad0c802`（Windows 上的路径为 `D:\work\financial_foundation_model`） |
| 数据 / 产出 | `D:\ffm_data\{bars,tensors,runs}` |

## 数据

`make_synthetic_bars.py --symbols 50 --days 250 --seed 0`：**合成数据，不是行情**。每天 240 根 1 分钟 bar（A 股时段），共 300 万行。数据里带了以下结构：

- 日内 U 形的波动和成交量
- 日间波动聚集（log-AR(1)）
- 每个品种的分钟收益 AR(1)，φ ∈ [-0.08, 0.15]
- 市场因子，每个品种的 β ∈ [0.5, 1.5]

预处理（`megatron_ts/preprocessing.py`，原版，未改动）：

```
--time-units-per-day 240 --patch-len 8 --context-len 32 --window-stride 8
--horizons 1,5,15,30 --horizon-unit time_units --target-mode cumulative --no-allow-overnight-targets
```

| | train | val | test |
|---|---|---|---|
| 窗口数 | 27,550 | 9,150 | 9,200 |

- 切分比例 0.6 / 0.2 / 0.2（按日期），embargo 2 天。
- 泄漏检查（train/val、train/test、val/test）：**0 0 0**。
- 完整描述见 [meta.json](meta.json)（`target_stats` 只用训练集计算）。

## 训练配置（`train_ts.py`）

两个模型的公共配置：

- AdamW，lr 3e-4，cosine 衰减到 3e-5，warmup 100 步，weight decay 0.01，梯度裁剪 1.0。
- batch 256，共 2000 步，bf16。
- `--target-norm meta`，输入按特征做标准化。
- loss = masked MSE（return + 1.0 × volume），除以全局监督元素数。

| run | 模型 | 参数量 |
|---|---|---|
| [mlp_h256_l2_20261214-011944](runs/mlp_h256_l2_20261214-011944/) | `TSMlpModel`（原示例），hidden 256，2 层 | 158,472 |
| [transformer_h256_l4_20261214-011959](runs/transformer_h256_l4_20261214-011959/) | `TSCausalTransformer`，hidden 256，4 层，4 头，dropout 0.1 | 3,194,632 |

## 结果

性能：

| 模型 | 用时（2000 步） | 速度 | 显存峰值 | 最终训练 return MSE（标准化后） |
|---|---|---|---|---|
| MLP | 5.3 s | 约 376 步/秒 | 285 MB | 0.978 |
| Transformer | 50.7 s | 约 40 步/秒 | 613 MB | 0.829 |

**Test** 集指标（4 个 horizon 依次为 1/5/15/30 分钟；R² 以训练集均值作为基准）：

| 模型 | IC 收益 | R² 收益 | IC 成交量 | R² 成交量 |
|---|---|---|---|---|
| MLP | +0.022 / +0.010 / +0.013 / +0.004 | -0.011 / -0.016 / -0.013 / -0.014 | 0.875 / 0.954 / 0.977 / 0.984 | 0.765 / 0.910 / 0.953 / 0.966 |
| Transformer | +0.015 / +0.004 / +0.008 / +0.013 | -0.050 / -0.099 / -0.131 / -0.146 | 0.878 / 0.959 / 0.982 / 0.988 | 0.771 / 0.919 / 0.963 / 0.976 |

Val 集上 Transformer 收益 R² 的变化：

| 步数 | 500 | 1000 | 1500 | 2000 |
|---|---|---|---|---|
| R²（h=1） | -0.008 | -0.027 | -0.036 | -0.043 |
| R²（h=30） | -0.012 | -0.082 | -0.121 | -0.138 |

最优点在第 500 步左右，之后持续过拟合。

## 结论

1. **链路跑通了**：原版 preprocessing 的输出可以直接接单卡训练，mask、loss、bf16、评估都正常。
2. **成交量学得好**：R² 0.77–0.98，模型学到了日内 U 形和波动聚集，说明训练循环本身是有效的。
3. **收益不可预测**：IC ≤ 0.02，R² < 0，符合合成数据的设定，信号只有很弱的分钟级 AR(1)，而且 cumulative 目标会把它平均掉。不能拿这次结果判断模型的好坏。
4. **Transformer 在收益上过拟合噪声**：训练 MSE 降到 0.83，验证集 R² 却单调变差。真实数据上必须配早停（按 val IC 或 R² 选），并加正则。
5. **3060 的余量很大**：当前规模下显存还不到 1GB，瓶颈会出现在真实 1 秒级数据上（每个品种 600 token、约 40 个品种）。

## 局限

- 没有跑原版 `pretrain_ts.py`（Megatron `pretrain()` 依赖 NCCL，原生 Windows 不支持），改用纯 PyTorch 的 `train_ts.py`，模型结构、mask 和 loss 逐项对齐原版。
- 每个配置只跑了一个 seed，没有置信区间。

## 下一步

- [ ] 接真实数据：股票 1 分钟线（云端 PG `core.minute_bars`，从 2026-10-28 开始），或商品期货 1 秒级盘口数据（待确认数据源）。
- [ ] `train_ts.py` 加早停（按 val 指标保存最优 checkpoint）和多 seed。
- [ ] 加零预测、线性 AR 等基线，再和模型比较。
- [ ] 视需要装 WSL2 跑原版 Megatron。

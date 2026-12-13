# src/test · 跑通 Megatron-LM `examples/financial_timeseries`

在一张 Windows 上的 RTX 3060（12GB）上，端到端跑通参考示例 `reference/Megatron-LM/examples/financial_timeseries` 的完整链路：

```
合成 1 分钟 bar (parquet) ──► preprocessing.py ──► train/val/test/meta.pt ──► train_ts.py (MLP / 因果 Transformer)
```

## 与原示例的关系

| 文件 | 来源 | 改动 |
|---|---|---|
| `megatron_ts/preprocessing.py` | 原样拷贝（Megatron-LM fd8330e） | **无改动**，许可证见 `megatron_ts/LICENSE.megatron`（BSD-3） |
| `megatron_ts/model.py` | `ts_mlp_model.py` | `TSMlpModel` 改为普通 `nn.Module`，逐层结构不变；新增 `TSCausalTransformer`，对应示例里留空的"真实架构" |
| `train_ts.py` | `pretrain_ts.py` + `ts_dataset.py` | 去掉 Megatron 的 `pretrain()` 启动器，改成单卡循环。以下几项与原版一致：mask 规则、masked MSE/MAE、按全局监督元素数归一（等价于 `--calculate-per-token-loss`）、`lambda_volume`、horizon 权重、AdamW + warmup + cosine、bf16 |
| `make_synthetic_bars.py` | 新增 | 生成合成 bar（日内 U 形波动和成交量、波动聚集、AR(1)、市场因子），**不是真实行情** |
| `run_windows.ps1` | 新增 | 一键跑完：数据 → 预处理 → MLP → Transformer |

**为什么不直接跑 `pretrain_ts.py`**：它依赖 `megatron.training` 和 `torch.distributed`（NCCL）。原生 Windows 不支持 NCCL，要跑原版得先装 WSL2 或用 Linux 机器。数据层和 loss 是这里要验证的部分，已经逐项对齐原版。

**train_ts.py 比原版多的部分**（统计量都只用训练集）：

- `--target-norm meta`：用 `meta["target_stats"]` 标准化目标。原版不缩放目标，log 收益的量级约 1e-3，loss 会被成交量项完全压住。传 `--target-norm none` 可以还原原版行为。
- 输入按特征做标准化。
- 评估指标：按 horizon 计算的 IC（Pearson）、相对训练集均值的样本外 R²、MSE。

## 运行

```powershell
# 环境（一次性）
python -m venv D:\venvs\ffm
D:\venvs\ffm\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
D:\venvs\ffm\Scripts\python -m pip install -r src\test\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 一键跑
powershell -ExecutionPolicy Bypass -File src\test\run_windows.ps1
```

单独训练：

```powershell
cd src\test
D:\venvs\ffm\Scripts\python train_ts.py --data D:\ffm_data\tensors --model transformer --layers 4 --iters 2000
```

每次运行的产出都在 `D:\ffm_data\runs\<model>_...\` 下：`log.jsonl`（训练曲线）、`final.json`（val/test 指标）、`model.pt`。

## 运行记录（2026-12-14，RTX 3060 12GB，torch 2.9.1+cu126，bf16）

数据：合成 bar，50 个品种 × 250 天 × 每天 240 根，共 300 万行。P=8，L=32，stride=8，horizons 为 1/5/15/30 分钟，cumulative 目标，不跨日。

| 步骤 | 结果 |
|---|---|
| `make_synthetic_bars.py` | 3,000,000 行，3.4 s |
| `preprocessing.py` | train 27,550 / val 9,150 / test 9,200 个窗口，1.9 s；**泄漏检查结果 0 0 0** |
| MLP（h256 l2，15.8 万参数） | 2000 步 5.3 s（约 376 步/秒），显存峰值 285 MB |
| 因果 Transformer（h256 l4，319 万参数） | 2000 步 50.7 s（约 40 步/秒），显存峰值 613 MB |

Test 集指标（4 个 horizon 依次为 1/5/15/30）：

| 模型 | IC 收益 | R² 收益 | IC 成交量 | R² 成交量 |
|---|---|---|---|---|
| MLP | +0.022 / +0.010 / +0.013 / +0.004 | -0.011 / -0.016 / -0.013 / -0.014 | 0.875 / 0.954 / 0.977 / 0.984 | 0.765 / 0.910 / 0.953 / 0.966 |
| Transformer | +0.015 / +0.004 / +0.008 / +0.013 | -0.050 / -0.099 / -0.131 / -0.146 | 0.878 / 0.959 / 0.982 / 0.988 | 0.771 / 0.919 / 0.963 / 0.976 |

结论：

- **链路跑通了**：数据格式、mask、loss、bf16、评估都正常；成交量目标学得很好，R² 0.77–0.98，说明日内 U 形和波动聚集都学到了。
- **收益几乎没有可预测性**，IC 约 0.01–0.02，R² < 0。这符合合成数据的设定：只有很弱的 AR(1)，而且 cumulative 目标对单根 bar 的 AR 信号做了平均。Transformer 的训练 loss 持续下降（0.83），验证集 R² 却越来越差，是典型的过拟合噪声。接真实数据前要配好 dropout、早停和正则。
- **3060 的余量很大**：在这个规模下显存还不到 1GB。真实 1 秒级数据（600 token × 约 40 个品种）会受显存和吞吐限制，到时再评估 batch 大小和是否用梯度检查点（gradient checkpointing）。

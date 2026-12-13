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

## 运行记录

见 [`exp_log/`](../../exp_log/README.md)，第一次跑通的记录：[2026-12-14_megatron_ts_smoke](../../exp_log/2026-12-14_megatron_ts_smoke/record.md)。

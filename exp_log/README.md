# 实验记录

每个实验一个目录，命名为 `YYYY-MM-DD_<简称>/`。目录里有 `record.md`（目的、配置、结果、结论、下一步），以及从训练机拉回来的小文件（`meta.json`、`runs/*/final.json`、`runs/*/log.jsonl`）。模型权重和数据不入库。

| 日期 | 实验 | 数据 | 一句话结论 |
|---|---|---|---|
| 2026-12-14 | [megatron_ts_smoke](2026-12-14_megatron_ts_smoke/record.md) | 合成 1 分钟 bar | Megatron `financial_timeseries` 链路在 RTX 3060 上跑通；收益不可预测（符合预期），Transformer 过拟合噪声 |

# 商品期货 Alpha 时序基座模型 · 设计文档（Draft v0.1）

> 依据：`../国内商品期货_Alpha预测任务说明_V1.pdf`（2026-12-12），下文简称 **Spec**
> 状态：讨论稿。所有数值都是初始建议，需要用时间顺序的样本外（OOS）实验来确认
> 范围：只做 Spec 定义的预测任务（N×5 收益率回归），不涉及持仓、执行和资金容量

## 0. 一页结论

把"LLM 的 pretrain → post-train → RL"整套范式搬到 1 秒级的盘口时间序列上。要设计的核心是两样东西：**token 表**和**每个阶段的任务**。

| 设计点 | 决定 | 理由 |
|---|---|---|
| 基本 token 单元 | **1 个 token = 1 个品种 × 1 秒的市场状态帧（frame）** | 与 Spec 的 1s 特征步严格对齐；600s 回看即 600 个 token/品种 |
| token 内部 | **多码本（multi-codebook）因子化**：Δmid（半 tick）、价差（tick）、L1 失衡、成交量、持仓变化、主动方向、陈旧度……每个字段一个小词表，embedding 求和 | 期货价格天然离散（tick），1s 级别的 Δmid 可以**无损离散化**；单一乘积词表会爆炸并且稀疏 |
| 序列组织 | 二维网格（时间 × 品种），**时间方向因果 + 滑窗 600**，**同一秒内跨品种全连接** | 一次前向得到每秒、每个品种的预测（dense 训练，与 LLM 的逐位置 loss 一致）；截面信息直接进模型，服务截面 IC |
| 输出（答案 token） | **收益分箱 token**（σ 单位、非均匀、单设 ZERO 箱）+ 分布头 → 用期望还原成连续收益 | 低信噪比回归上，"分类 + 期望"通常比 MSE 稳；天然产出分布，可用于校准和条件收益分析 |
| Pretrain | 广义语料上的自监督：**下一帧多字段预测 + 多尺度未来增量预测 + 跨品种掩码重建** | 学微观结构动力学和跨品种联动，不依赖 Spec 的严格标签口径 |
| Post-train（SFT） | **严格按 Spec 口径**：主力合约、as-of 对齐、有效性 mask、冻结 σ、5 个 horizon | 产出交付物 |
| RL | **以截面指标与校准为奖励的组相对策略优化（GRPO 风格）**，外加可选的"推理 token"测试时计算 | 解决 IC、截面相关这类**不可逐样本分解**的指标；**设为门控阶段**：必须打赢"可微代理损失"基线才保留 |
| 防泄漏 | **pretrain 语料也必须按 fold 截止**；分箱边界、σ、词表统计量全部冻结在训练窗 | 基座模型最容易犯的泄漏：预训练看到了测试期 |

## 1. 文档索引

| 文件 | 内容 |
|---|---|
| [01_data_and_alignment.md](01_data_and_alignment.md) | 数据口径、1s 网格、有效性 mask、会话与换月、规模估算 |
| [02_token_vocabulary.md](02_token_vocabulary.md) | **Token 表**：特殊 token、实体/时间嵌入、市场状态码本、答案 token、任务 token |
| [03_model_and_sequence.md](03_model_and_sequence.md) | 序列布局、注意力掩码、模型骨架、流式推理 |
| [04_training_stages.md](04_training_stages.md) | **每一步的任务**：Pretrain / Post-train / RL 的目标、数据、loss、超参起点 |
| [05_evaluation_and_experiments.md](05_evaluation_and_experiments.md) | Walk-forward 协议、基线、消融矩阵、Spec 3.3 参数实验 |
| [06_open_questions.md](06_open_questions.md) | 待讨论问题清单（请直接在此批注） |
| [token_design_discussion.html](token_design_discussion.html) | **Token 定义专题**：与各模态大模型（文本、图像、音频、时序、决策、推荐）的 token 设计对比，含示意图 |
| [../reference/](../reference/README.md) | Megatron-LM / Megatron-DeepSpeed / DeepSpeed-Chat 参考源码（只读），预训练与后训练的 loss 实现对照 |

## 2. 整体流程

```
 原始快照 (~500ms, L1/L2 + 成交)
        │ as-of join 到 1s 网格；陈旧 ≤2s；会话/换月切段
        ▼
 市场状态帧 F[i, s]  ── 码本化 ──►  多码本 token  (+可选连续特征)
        │
        ├─ Stage 1  Pretrain   广义语料（全品种主力，可选 crypto 永续，宽松 mask）
        │     任务：NFP 下一帧 / MSP 多尺度增量 / CSM 跨品种掩码
        │
        ├─ Stage 2  Post-train  Spec 语料（~40 主力、严格 mask、冻结 σ）
        │     任务：ALPHA 5-horizon 分布预测 (+ 辅助：波动、路径一致性)
        │
        ├─ Stage 3  RL（门控）  奖励 = 截面 IC / R² / 校准 / proper score
        │     GRPO：同一时刻采样 G 个 N×5 预测矩阵，组内相对优势
        │
        ▼
 OOS 预测表 (timestamp, instrument_id, contract_id, horizon_s, y_true, y_pred, valid_mask)
 + 各 horizon 的指标与诊断报告（Spec 3.1）
```

## 3. 设计原则

1. **时间不可逆**：任何统计量（分箱边界、σ、成交量分位数、品种池、主力合约）只能用当时已知的信息或训练窗内的信息。
2. **口径分层**：pretrain 可以宽松（为了学习），post-train 和评估必须严格（为了交付）。两层的差异在文档里逐条列出。
3. **Token 表可参数化**：特征间隔（0.5/1/2/5s）、回看（60–1800s）、horizon（30–1800s）这些 Spec 3.3 要做的实验，都只改配置、不改词表结构。
4. **每一阶段都要有"不做它"的对照**：pretrain 对比从零训练，RL 对比可微代理损失。没有增益的阶段就砍掉。
5. **预测好 ≠ 策略好**：只对 Spec 的 OOS 指标负责。

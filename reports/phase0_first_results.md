# ROM-Spec 下一阶段首轮结果

## 研究目标和完成度

目标是检验输出决策能否由低维动力学稳定预测，以及这种压缩在共同目标验证器和真实连续批处理中能否降低推理成本。首轮冻结了旧版、重测遗留基线、诊断了真实 BF16 首次分歧，并完成了分离投影和动力学误差的两组开发对照。发表级服务比较和最终测试继续按研究目标中的门槛执行。

- [研究目标](../RESEARCH_GOAL.md) · [原合同和核对结论](goal_alignment_log.md) · [运行登记](../EXPERIMENT_REGISTRY.yaml)
- [独立 Git 快照和历史工件检查](../results/raw/P0-v0-manifest-001/v0_manifest.json)

## 四臂回归

单 A40，每个提示固定 128 个输出 token，B=1/4，共 64 个相同历史提示。各组轮换执行 HF width-1 graph、ROM-Spec-v0、Token Recycling、Dense-4096。预填、草稿、验证和提交均计入生成计时。所有方法在两个批大小下各有 64/64 输出 ID 序列与自己的历史结果相同。吞吐中位数相对对应历史组的最大偏差低于 0.4%。

| Batch | HF Graph tok/s | ROM-v0 tok/s | Recycling tok/s | Dense tok/s | ROM 对 graph 配对中位数 [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 1 | 32.76 | 59.10 | 63.85 | 54.08 | 1.804× [1.735, 1.924] |
| 4 | 111.52 | 161.36 | 128.75 | 152.96 | 1.439× [1.379, 1.518] |

本次为四臂同组交叉设计，历史结果来自两个分别配对的实验块。原面板、精度、模型指纹、固定长度、缓存容量和实际 verifier 均已核对。Recycling 在 B=1 的排序和 ROM 在 B=4 的排序复现。

[原始配对输出](../results/raw/P0-Q8-legacy-full-001/timing.json) · [每槽接受、提交量与区间](../results/raw/P0-Q8-legacy-full-001/summary.json)

## 投影与 rollout 的角色随锚点变化

下表固定 v0 rank 128、同一个 8,192 shortlist 和 FP32 输出头。比较对象是同前缀全宽 FP32 输出头的 top-1。开发面板在生成开始和已消费 12 个输出 token 后复用相同的 64 个问题。历史面板的锚点和采集协议不同。

| 样本 | 真实投影 | rollout | 真实投影 − rollout [95% CI] |
|---|---:|---:|---:|
| 历史 48 问题、288 位置 | 199/288（69.10%） | 92/288（31.94%） | +37.15 pp [29.17, 45.14] |
| 新开发面板，生成开头 | 98/384（25.52%） | 161/384（41.93%） | −16.41 pp [−22.92, −9.90] |
| 同开发面板，12 token 后 | 163/384（42.45%） | 129/384（33.59%） | +8.85 pp [2.86, 14.84] |

固定 shortlist 后，真实投影在生成开端低于 rollout，在稍后位置超过 rollout。由此将锚点分层纳入后续公平对照。真实投影 oracle 直接测量该投影的读出效果，预测坐标可能补偿甚至放大投影造成的决策误差。因此，两个准确率的差值描述路径干预，误差贡献不作简单相加。

[历史 oracle](../results/derived/E3-oracle-report-001/oracle_intervals.json) · [开发开头](../results/derived/E3-dev-report-001/oracle_intervals.json) · [12 token 后](../results/derived/E3-dev-offset12-report-001/oracle_intervals.json)

## 输出敏感基底初筛

以训练集目标赢家和 runner-up 的权重方向二阶矩定义固定输出度量。在相同 rank 128 和 shortlist 下，强度参数为 1 的候选在生成开头把纯投影 top-1 从 97/384 提至 132/384（**+9.11 pp**，95% CI [6.25, 11.98]），在 12 token 后从 164/384 提至 179/384（**+3.91 pp**，[1.30, 6.51]）。两个锚点的隐藏状态重构误差均略升。这说明保留更多状态能量与保留更多 token 决策可以给出不同的排序。该结果用于选择带动力学拟合的候选。后续需在同 rank、同词表、同冻结嵌入及同训练预算下，比较标准 POD、学习式投影和输出敏感投影。

[初筛结果与问题级区间](../results/raw/E4-Q8-output-metric-screen-001/summary.json) · [机制实验安排](development_protocol.md)

## 正确性及 serving 资格

六项 CPU 验证测试通过。真实 BF16 记录检查了 570 轮树验证和 26,819 个候选节点，逐槽核对了两层上的 2,540 个已提交位置。14 个首次分歧均在相同 consumed prefix 上，native logits 中两赢家差至多一个 BF16 ULP，FP32 full-prefix 复算的赢家均在这两个候选中。结论限于选入的分歧样本和已检查的布局路径。

官方发布项目列出的 EAGLE-3 候选与 z-lab DFlash 候选均已取得权重并核验 SHA-256。SGLang v0.5.12 的源码已固定，节点 glibc 2.31 与全部常规发行 wheel 不匹配，默认 CUDA 13 组合与现有 R550 驱动也不匹配。后续在可用的隔离 CUDA 12 用户空间验证原生引擎、推测路径和 continuous batching，再比较服务 goodput。

[正确性报告](../correctness/correctness_report.md) · [强基线与近邻工作](related_work_matrix.md) · [引擎兼容性原始记录](../results/raw/E1-engine-probe-001/engine_manifest.json)

## 等参数动力学初筛

在固定 v0 rank-128 基底上，SwiGLU 和 ridge + SwiGLU 共用冻结输入嵌入、同一输出头、30,309 个合法四步窗口和 263,296 个可训练参数。三个独立种子分别使用 420 个更新。每种子先访问每个窗口一次，再补充有放回抽样。下表是逐问题的平均贪心匹配前缀长度，按三个种子平均。

| 锚点 | Ridge | 纯 SwiGLU | Ridge + SwiGLU | 闭合模型减纯 SwiGLU [95% CI] |
|---|---:|---:|---:|---:|
| 生成开头 | 0.000 | 0.010 | 0.052 | +0.042 [0.000, 0.109] |
| 已生成 12 token | 0.266 | 0.260 | 0.323 | +0.063 [−0.052, 0.182] |

区间对完整问题分层重采样，条件于这三个种子。观察到正的种子内点估计，但两个区间都包含零，且绝对草稿长度低。现有结果不足以晋级显式 ridge 分解。下一对照将输出敏感基底与标准 POD 使用相同的训练预算，并优先验证有监督 rollout 能否保留纯投影增益。

[三种子回执](../results/raw/E5-Q8-v0-dynamics-screen-001/summary.json)

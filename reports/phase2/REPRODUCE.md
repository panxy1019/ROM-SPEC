# ROM-Spec Phase II 复现实验

Phase II 工作树在 A40 节点的 /data/panxy/rom-spec/research/icml_phase2。引擎使用 SGLang v0.5.12 提交 127b9e3283f7c2a43234b852ff5c9f1796d53624。开发评测使用 BF16 Qwen3-8B、greedy 解码及原到达轨迹。资源上限为 16 个并发请求、0.60 静态显存比例。SLO 要求 TTFT≤1 s 和 TPOT≤80 ms。Phase I 的分支及论文材料有独立内容指纹。

## 输入与审计

- PHASE2_BASELINE_MANIFEST.json 固定目标和草稿发布版本、数据源、旧六臂、拟合 archive 及论文副本指纹。
- EXPERIMENT_REGISTRY.yaml 包含可执行命令。每个正式进程的 results/raw/ID 下有 argv、Git revision、结果与最终状态。带 GPU 预约时长的索引将等待时间与实际机器占用区分。
- reproduce/env.sh 启用已封存的 Python 环境。SGLang 子进程由 reproduce/sglang-env.sh 启用引擎、CUDA 和兼容依赖。GPU 任务由 reproduce/run.sh 串行占用项目共享锁。
- Phase I 冻结输入及历史 traces 通过只读链接复用。本轮执行的逐请求、逐轮和 profiler 原始记录保存在 Phase II 的 results/raw/。独立自然工作负载来自官方 IFEval 的指定提交和内容 SHA-256。计时使用三个独立面板及五个绝对负载。额外 64 道题仅用于预先固定的中等负载评分。服务启动之前封存问题、到达偏移、stop 合同及词元上限。

## 实验入口

| 目标 | 入口 |
|---|---|
| 共同 eager 六臂 | bash reproduce/phase2-common-eager.sh |
| 真实关键路径 | phase2.profile_service 与 phase2.timeline_report |
| 固定、理想和在线草稿 oracle | bash reproduce/phase2-oracle.sh |
| eager / graph 原生对照 | bash reproduce/phase2-graph-controls.sh |
| 宽度、深度与单项 runtime 改动 | reproduce/phase2-width-and-controls.sh 与 reproduce/phase2-rom-variants.sh |
| 按正确性证据合并系统优化 | bash reproduce/phase2-cumulative.sh |
| 联合表征、历史与定向训练重放 | phase2.dynamics、phase2.dynamics_neighbor_probe 与 phase2.dynamics_stratified |
| 固定与并行 Block-ROM | phase2.block_train 与 phase2.block_report |
| BF16、FP32、停止、Graph 和真实重调度 | phase2.oracle_g0、phase2.oracle_fp32 与 phase2.oracle_lifecycle |
| 独立常规负载、长输出与长上下文 | reproduce/phase2-selected-serving.sh |
| 封存验证阶段执行顺序 | reproduce/phase2-validation.sh |
| 原始 Q8 在相同独立自然轨迹 | reproduce/phase2-q8-companion.sh 与 phase2.original_q8_control |
| 原样本首处分歧及重复 FP32 参考 | reproduce/phase2-precision-diagnostic.sh |
| 全量历史 GSM8K 与 HumanEval | reproduce/phase2-historical-quality.sh 与 phase2/gsm_he_regression_protocol.md |
| 全量历史 Native Graph 独立对照 | reproduce/phase2-native-historical-quality.sh 与 phase2/gsm_he_native_protocol.md |
| 实际请求、排队、分位延迟及序列停止账 | phase2.service_ledger 与 phase2.historical_sequence_audit |
| 吞吐与质量配对报表 | phase2.serving_holdout_report、phase2.ifeval_score 与 phase2.serving_decision |
| 绘图 | phase2.performance_figures、phase2.mechanism_figures、phase2.representation_figures 与 phase2.serving_figures |

这些入口读取或生成已登记的实验 ID。独立复跑时使用新的 ID 并将同一命令登记到 EXPERIMENT_REGISTRY.yaml。GPU 预约规约会检测另一项目对同一 GPU 的竞争。

## 便携发布与复核

[投稿门槛与完整结果](FINAL_GO_NO_GO.md) 引用本工作树的真实运行 ID、配对统计和本轮冻结协议。实验索引记载注册状态、排队事件、实际独占预约秒数和源提交。wrapper 的独占预约秒数包含服务启动和退出，训练及 CUPTI 设备活动耗时按原始分项账本单列。

完整登记和各结果状态可核对后，执行 bash reproduce/phase2-package.sh。生成的 results/phase2-release/rom_spec_phase2.zip 封装当前真实 Git 来源、报告、矢量图及紧凑原始证据，每个成员有 SHA-256。完整权重、逐请求日志、预测文本、训练 replay 和宽表 Parquet 继续保存在集群。压缩包中的成员路径保留集群目录布局。发布校验为 rom_spec_phase2.zip.sha256。

## 结果口径

计时、CUPTI 与已保存草稿的诊断在独立服务运行中采集。核心 goodput 为满足 TTFT 和 TPOT 的请求所输出的 token 总数，除以从计划起点到完整排空的时长。真实索引记录采样的 graph replay、目标计算行数、已提交 token 和各组的有效提议行。真实的每轮输出报告保留预填充锚的计量区分。

BF16 的数值差异、正确 verifier 提交、任务质量非劣效和同负载下的投入产出分别有独立证据。自然工作负载的流式延迟报告客户端观测到的流式块间隔。多 token 验证轮内的逐 token 发出时刻未从流式块推断。

同一目标下使用官方公开 DFlash 和 EAGLE-3 权重。图选项、重叠调度、查询宽度与显存预算在实验登记中逐项保留。Qwen3 的任务提示源与 benchmark split 均使用固定版本。

[SGLang v0.5.12 源码](https://github.com/sgl-project/sglang/tree/127b9e3283f7c2a43234b852ff5c9f1796d53624) · [官方 IFEval 评估实现](https://github.com/google-research/google-research/blob/26d8ccdab6fec61b5c83ad6327ea8bda9e580288/instruction_following_eval/evaluation_main.py) · [DFlash 论文](https://proceedings.mlr.press/v306/chen26bv.html) · [EAGLE-3 Qwen3-8B 草稿发布](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)

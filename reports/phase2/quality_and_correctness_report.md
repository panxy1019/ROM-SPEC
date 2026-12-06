# Phase II 目标验证与任务质量

## G0 已验证范围

固定目标为 Qwen3-8B、BF16、SGLang 127b9e328、Triton attention，运行于 NVIDIA A40。六个新 eager 试验执行真实 prefill、目标算子、KV 申请、验证与提交。Q8 和 Q16 各覆盖 B=1、B=4 同顺序和 B=4 反序，混合 batch 推进时从 4 行降到 1 行。检查 prefix、输入位置、祖先 mask、保留和释放槽位、请求槽隔离、最终 HTTP 输出均通过。此处保留槽位包含每次验证已写入 KV 的 anchor。查看 [G0 摘要](../../results/raw/P2-R1-oracle-g0-001/g0_summary.json) 与 [汇总数据](quality_and_correctness_evidence.json)。

| cap | eager 试验组 | 解码批次 / 请求行次 | 分配查询槽 / 保留 / 驱逐 |
|---|---:|---:|---:|
| Q8 | 3 | 9 / 15 | 120 / 23 / 97 |
| Q16 | 3 | 9 / 15 | 240 / 23 / 217 |

### 实际同前缀数值

历史 gsm8k/train/3848 在第 3 个生成 token 时产生分歧，同一前缀在 Phase I 的 DFlash、EAGLE3 和 ROM Q16 路径复现。Phase II 在完全相同的 49-token 前缀上读取 native sampler 与 ROM verifier 使用的原始目标 logits，前缀 SHA-256 为 7d15a69100c817aedae42505f271beffdc380541e8ba89781ec7ae3f938a2dd1。FP32 输出缓冲承载来自 BF16 路径的分数。

| B 和执行路径 | ID 1744 | ID 1438 | 1744 领先的 BF16 ULP | 实际赢家 |
|---|---:|---:|---:|---:|
| B=1，原 prompt 连续 native decode | 30.500 | 30.500 | 0 | 1438 |
| B=1，native 完整前缀 prefill | 30.875 | 30.500 | 3 | 1744 |
| B=1，native 重新建立 anchor 后 decode | 30.875 | 30.625 | 2 | 1744 |
| B=1，ROM Q8 目标树 | 30.750 | 30.375 | 3 | 1744 |
| B=4，ROM Q8 目标树，两种请求顺序 | 30.750 | 30.500 | 2 | 1744 |
| B=1，ROM Q16 目标树 | 30.875 | 30.500 | 3 | 1744 |
| B=4，ROM Q16 目标树，两种请求顺序 | 30.750 | 30.625 | 1 | 1744 |

所有被测形状的两个候选均为全词表前两名。原 native 逐步路径出现精确平局并按最低 token ID 选择。独立 Phase I HF SDPA 复算给出 BF16 目标差 0.50（4 ULP）、FP32 目标差 0.26087。实际记录重现了同一前缀可因执行形状改变赢家。Phase II 完成独立 HF FP32 eager 全词表重算和多形状 Graph 边界回放。历史运行的调用当下没有拦截原始 logits，此次新运行的范围是上述相同前缀与配置。查看 [历史参照](../../results/raw/E0-Q8-openloop-prefix-reference-001/openloop_prefix_reference.json)、[Phase II Native raw](../../results/raw/P2-R1-oracle-g0-001/g0_native_logits.jsonl)、[Q8 raw](../../results/raw/P2-R1-oracle-g0-001/g0_q8_events.jsonl) 及 [Q16 raw](../../results/raw/P2-R1-oracle-g0-001/g0_q16_events.jsonl)。

独立 FP32 eager 在 A40 将冻结 BF16 checkpoint 的参数扩展为 FP32，关闭 TF32。三个前缀各做两次独立 forward，每次完整读取 151,936 个分数，并检查保存后读回逐位一致。Archived 前缀的 1744 与 1438 分别为 30.625389 与 30.364529，前者领先 0.260860。指定停止与自然 EOS 的独立参考赢家分别为 11625 和 151645，相对 Q8 两个实际次佳 token 领先 1.396473 和 3.577145。峰值 CUDA 分配 32,793,697,792 B。首轮尝试因初始化 allocator 前重置计数器失败，修正后实测 34 秒。查看 [独立 FP32 摘要与向量哈希](../../results/raw/P2-R1-oracle-g0-fp32-002/g0_fp32_summary.json)。

### EOS、退役与 API 计数

两种请求顺序下都强制覆盖配置 stop ID 11625、模型自然 EOS 151645 和 3-token 上限。四个指定停止行与四个 EOS 行均只输出一次停止 token。目标 logits 显示其后有匹配草稿，实际 verifier 仍只保留 anchor 槽并回收后续所有临时槽。四个长度限制行均输出三个 token 并退役。

同一八个 stop/EOS 请求暴露了独立的观测错误。HTTP 的 spec_num_correct_drafts 为 4、直方图在 bin 4，实际 verifier 保留的草稿 KV 槽数为 0。固定长度边界的对应计数一致。固定 SGLang 的 NgramVerifyInput._fill_requests 从截断前的 CPU accept_index_row 更新每请求累计和直方图，再以截断后的 accept_indices 计算目标提交和释放 KV。带自然 EOS 的 acceptance 必须使用实际保留草稿，或由客户端输出扣除一个 prefill token 和各轮 bonus/correction 后复算。查看 [逐请求反例](quality_and_correctness_evidence.json)。

Packed commit 保持上游 greedy 目标匹配及实际终止条件，使用截断后的路径更新 HTTP 计数与直方图。实际 eager 配对 Q8 和 Q16 各包含 9 个验算批次和 9 个请求。所有原始 logits、前缀、树布局、保留节点、输出 token 和终止原因均与独立控制相同，8 个 stop/EOS 计数反例均修正，greedy 测例全部走 packed 路径。使用独立 graph 控制又配对了 29 个真实 replay 批次和 28 个请求，输出、原始目标 logits、布局和实际提交全部一致，Q8、Q16 各自 6 个停止计数反例均消除。合计 20 个计数和直方图异常获修正。查看 [packed eager 对照](../../results/raw/P2-R2-oracle-packed-eager-001/g0_packed_summary.json) 和 [packed graph 对照](../../results/raw/P2-R2-oracle-packed-graph-001/g0_packed_graph_summary.json)。

### Graph 回放与 padding

单独启动 Q8 和 Q16 的真实 target graph 路径。Q8 14/14、Q16 15/15 个实际 decode 批次捕获回放成功。两个 cap 均用到 B=1、2、4 图幅，并各有一次 B=3 送入 B=4。两种 B=4 请求顺序的停止、EOS、长度与 KV 提交约束均通过。18 个与 eager 共有的请求生成完全相同的序列。

独立的 B=3 padded 组观察到档案前缀的 Q8 目标在 30.375 对 30.500 时选择 1438；Q16 在 30.500 对 30.375 时选择 1744。该组只有 graph 路径，数字只描述实际 graph 运行中的不同 Q 形状。查看 [graph 摘要](../../results/raw/P2-R1-oracle-g0-graph-001/g0_graph_summary.json)。

### 运行中取消与真实重新预填充

Q8 eager 基线部署通过独立的真实调度器生命周期测试。两个请求分别完成 3 和 4 次强制 retraction。每次原 KV 和请求槽均释放，SGLang 随后用原输入与已输出 token 重新预填充，之前流送的 token 顺序保持一致。取消试验中，服务器在看到三个仍活跃请求已分别输出 2、3 和 2 个 token 时收到真实 abort。被取消的请求按正常终止路径清理，并在第三个 token 后返回 abort，两个同批请求完成 24 和 40 token。42 个 decode 批次、9 次 prefill 和 347 条原始记录均完成审计，5 个请求退役且记录的 KV 槽全部回收。查看 [Q8 基线生命周期](../../results/raw/P2-R2-g0-lifecycle-rom8-001/lifecycle_summary.json)。

选定部署 P2-R2-rom6-cumulative-n1-001 以相同流程复跑。确认冻结选择的摘要和四个 source 文件指纹一致，启动命令只换了端口，实际初始化为 BF16、Q6、深度 4、beam 2、page size 1。41 个真实 decode 批次共 62 请求行次，实分配 372 槽，验证保留 99 槽、释放 273 槽。7 次 retraction 各自恢复原输出前缀，取消时另两行活跃，四个生存请求完成原长度，五个请求全部退役。查看 [Q6 生命周期原始回执](../../results/raw/P2-R2-g0-lifecycle-selected-001/lifecycle_summary.json)。

冻结 Q6 同时启用 device-resident 树元数据、packed commit 和 proposer CUDA Graph。日志证实 proposer 捕获并回放 bucket 1、2、4，其中 B=3 的实时请求进入 bucket 4。所有目标验证批次走 eager，B=3 的 target 分配仍为 18 槽。逐轮生命周期审计核对了实际申请、留存、释放和客户端输出。该日志提供首个 proposer replay 与物理 KV 记录，packed 路径的逐轮执行计数和原始 logits 未单独采样。独立 A40 对照测试在相同 Q6/K4/beam2 上覆盖 B=1、4、16 的 384 个实际草稿元数据行以及 8 种 proposer graph 形状。查看 [proposer replay 原始记录](../../results/raw/P2-R2-g0-lifecycle-selected-001/drafter_graph.jsonl)、[实际元数据同值审计](../../results/raw/P2-R2-device-geometry-proof-002/device_geometry_real.json) 和 [窄 drafter graph 对照](../../results/raw/P2-R2-proposer-narrow-proof-gpu-001/proposer_proof.json)。

### 更广的固定长度服务

同轮六臂真实到达流量每臂覆盖 9 条轨迹与 576 次请求。与相同轨迹 native 完整序列一致数为 EAGLE3 368、DFlash 366、ROM Q8 347、Q16 356、Q28 349。Native 在变更到达节奏后与自身一致 382/576 对。有些请求进入多个负载对。完整序列一致率反映端到端数值与批形状，逐个未采集 logits 的首次分歧仍需用实际前缀证据解释。查看 [真实服务序列审计](../../results/raw/P2-R1-eager-aggregate-001/sequence_audit.json)。

固定工作的 Q8 与 Q16 分别重复审计了 276 和 267 个一致的 decode 批次。采集、真实复跑和 replay 三臂合计 1,629 个批次、3,693 个请求行次逐一通过物理布局、KV 和提交审计。在线 Q8 的真实采集与 replay/fallback 合计又审计 479 个批次、6,111 个请求行次，峰值 B=16。在线同前缀、同候选也可出现提交差异，查看 [回放归因与逐轮证据](phase2_gap_attribution.md)。两次 Q8 在线提交变化已用新预填充的完整 B8/B16 原始请求组复查。八个焦点都通过完全相同的前缀、候选树和 KV 槽位审计。B8 两组均选 1495，竞争分数都相差 0.250；B16 两组均在 26.125 平局中选 510。历史跨组提交差异仍未复现，历史 KV 数值未保存。冻结 Q6 和 DFlash 的三处最早自然分歧已用串行原提示与精确前缀新预填充分别复查。两臂同路径全词表分数均逐位一致。新预填充让其中两处对各自的串行验证发生赢家翻转。原始到达流量下的跨臂差异仍未重现。独立 FP32 已复算五个完全相同的前缀。三个新 BF16 平局各自的 FP32 赢家由 0.036987 至 0.303413 的候选差分辨，原始在线与自然流量的跨组提交差异仍待归因。查看 [Q8 真实分数、复现范围及其原始证据](oracle_same_prefix_drift.md)。

当前 G0 **部分验证**。自然 EOS 边界在隔离的四行试验中验证。Q8 eager 和冻结 Q6 均覆盖强制 retraction 和受控取消。更广的自然 EOS 流量、真实内存压力、radix 命中和 ROM 多 token 页仍需逐轮提交与 KV 审计。生产 ROM 验证路径目前固定 page size 1 和完整 prefill。ROM page size 16 会被自身校验器拒绝，并需要显式传入实际页大小、页内槽压缩映射与对应验证。FlashInfer 的 16 页 Native/EAGLE3/DFlash 参数可解析。Native 的两个真实 FlashInfer/overlap/graph 运行分别初始化 page size 1 和 16。Page 16 完成全部 192 个请求，已抽样的 48 个 decode 批次均使用 graph，两种页大小共 184/192 个完整输出一致。该比较跨独立调度过程，具体分歧仍缺同前缀 logits；ROM 的多分支页内压缩与回收尚待实现并实测。查看 [运行与限制说明](../../phase2/oracle.md) 和 [Native FlashInfer page 16 原始结果](../../results/raw/P2-R2-native-fi-page16-n1-001/load_results.json)。

## G4 历史回归与 Phase II 状态

冻结动态 v0 逐题配对分数为历史回归。容忍幅度为 −2 个百分点。保守单侧 95% 下界计算增益比例的 Clopper–Pearson 下界减损失比例上界，双尾各 2.5%，并同时记录原逐题配对 Bootstrap。

| 基准 | Native | ROM v0 | ROM 独有 / Native 独有通过 | 差值，百分点 | 保守单侧下界，百分点 |
|---|---:|---:|---:|---:|---:|
| GSM8K | 1199/1319 | 1206/1319 | 21 / 14 | +0.53 | −0.79 |
| HumanEval | 140/164 | 140/164 | 1 / 1 | 0.00 | −3.33 |

历史 GSM8K 回归达到幅度，HumanEval 证据不足。查看 [历史任务计分](../../results/raw/P0-v0-paired-quality-audit-001/historical_quality_audit.json) 与 [历史配对方法](../historical_paired_quality.md)。

实际 SGLang 的冻结 ROM Q6、DFlash Q8 与 Native 完成全量 GSM8K 和 HumanEval，使用原任务提示、BF16 greedy、自然 EOS 和 1,024 token 上限。两组比较使用同一份 Q6 原始生成，两个官方评分过程的 Q6 逐题判分一致。双任务校正的单侧下界均可由独立读回复算。GSM8K 两项比较均过 −2 个百分点，HumanEval 两项仍证据不足。查看 [DFlash 正式复测](../../results/raw/P2-Q-gsm-he-score-001/quality_paired_regression.json)、[Native 正式复测](../../results/raw/P2-Q-gsm-he-native-score-001/quality_paired_regression.json) 与 [首次分歧和长度审计](../../results/raw/P2-Q-gsm-he-sequence-report-001/historical_sequence_audit.json)。

| 对照 / 任务 | ROM Q6 / 对照通过题数 | ROM 独有 / 对照独有通过 | 差值，百分点 | 多重校正单侧 95% 下界，百分点 | token 序列一致 |
|---|---:|---:|---:|---:|---:|---:|
| DFlash · GSM8K | 1214/1319 · 1213/1319 | 21 / 20 | +0.08 | −1.54 | 583/1319 |
| DFlash · HumanEval | 140/164 · 141/164 | 0 / 1 | −0.61 | −3.83 | 143/164 |
| Native · GSM8K | 1214/1319 · 1206/1319 | 24 / 16 | +0.61 | −0.99 | 585/1319 |
| Native · HumanEval | 140/164 · 140/164 | 1 / 1 | 0.00 | −3.82 | 141/164 |

冻结四臂在预登记的 4.739 req/s 档位分别完成全部 256 道独立 IFEval，使用自然 EOS 和相同逐题长度上限。官方 strict evaluator 按题判分并校验每个部署的冻结指纹、原题和轨迹哈希。另一次 CPU 复算与正式逐题结果逐字节一致，结果 SHA-256 为 0df474e6145c9cc6390965caca13960a887f81a062a5663a47553bae66079b74。查看 [正式四臂逐题结果](../../results/raw/P2-R3-ifeval-score-001/ifeval_paired_natural.json) 与 [评分器预检](../../results/raw/P2-R3-ifeval-preflight-002/ifeval_preflight.json)。

| 对照 | ROM Q6 / 对照通过题数 | ROM 独有 / 对照独有通过 | 差值，百分点 | 多重校正单侧 95% 下界，百分点 |
|---|---:|---:|---:|---:|
| Native | 170/256 · 171/256 | 3 / 4 | −0.39 | −4.41 |
| DFlash | 170/256 · 168/256 | 6 / 4 | +0.78 | −3.89 |
| EAGLE-3 | 170/256 · 169/256 | 5 / 4 | +0.39 | −4.09 |

三个 IFEval 下界均低于预登记的 −2 个百分点，G4 当前为 **INCONCLUSIVE**。

从 Phase II worktree 可用以下命令重新汇总正确性与任务结果。脚本从逐轮 KV 与客户端输出独立复算边界，记录每项原始数据 SHA-256。

    source reproduce/env.sh
    "$python" -m phase2.oracle_evidence reports/phase2/quality_and_correctness_evidence.json

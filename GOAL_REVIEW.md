# ROM-Spec Phase II 目标审计

2026-12-03 开场审计 43781df9215249998d1ce7e2572cd7bd 对齐。历史分支为 codex/icml-next 4bde9676baa7f64548d46870fba9e2fac056d5b5。用户 Phase II 附件 SHA-256 为 20b52a5756857c5d44c7e84d98575da6870f4aa69f9347064825e8ac46e2f2ac。三条主线共享已冻结的开发输入。Phase I 保全，选择及晋级遵循 Phase II 计量与验收。另一课题的双卡 27B 及 GDN 验收属于独立项目。

## 2026-12-03 19:34 CST 第一轮实测审计

- 六臂各在九条原始 A40 eager 轨迹完成。全部请求回执、结果哈希及 SLO 分解保存在 P2-R1-eager-reproduction-001。最高负载 ROM8 和 DFlash 分别为 354.76 和 429.94 goodput tok/s，三个配对轨迹中位比 0.847。
- 目标提交数一致的真实 CUPTI 归因已完成。ROM8 256 轮对 DFlash 174 轮，活跃行提交 1.653 对 2.730 tok/row。Recorded 固定回放的单种子开发验证通过，完整 Q8 正在该 A40 上运行。继续同一 verifier 的 Q16、Perfect、在线回放。
- Qwen3 真实全阶 archive 复核完成。两轮联合／历史及两轮 K4 Block-ROM 筛查未晋级。保留已注册的真实 K2 匹配和定点训练暴露末次检验。
- 同前缀 page-1 eager 边界及独立 FP32 参考通过当前限定样例。BF16 差异与近对数几率间距一致。上游终止步的接受直方图有计数缺陷，输出与 KV 选择仍符合检查。Graph 边界、A40 packed commit 和最强部署比较留待通过。
- Native 与 DFlash 的原生目标 Graph 已有真实命中。DFlash 在开发最高负载的同一首条轨迹，以共同 eager 454.20 对目标 Graph 444.77 goodput tok/s。每个方法继续比较合法原生配置，再冻结各自部署。
- 独立 IFEval 自然停止 workload，192 道题与四种负载下的 12 条轨迹，在看见调优完成前封存。SHA-256 为 cef4e414a11c15faa17b2bdf4e540e50db065dd9e1b6147aa6154590466ed836。该工作负载可用于同任务请求级比较，独立任务评分另按 G4 合同。

## 2026-12-03 20:19 CST 第二轮归因与候选审计

- Fixed Recorded-draft 已在 Q8/Q16、B1/B4 各三种子完成。对比实际工作时长分别为 Q8 1.228×/1.253× 和 Q16 1.236×/1.268×。两种 Q 的 actual verifier Perfect-draft 已完成，同形状的 B4 提交均升至 6 个以上的 token/请求轮。用于诊断可节省的提议开销及连续接受空间。在线 Q8 原始高负载 replay 正运行。
- 固定证明覆盖常驻几何在 1,152 个真实草稿行上的逐项相等，也覆盖正常和窄草稿图的五种 batch 桶。通过 47 个实际 eager/graph 验证批次的差分，packed commit 修正 20 处上游停止边界的统计，输出、mask、位置、logits 与 KV 轨迹一致。真实取消及 7 次 retraction 复核通过基准 ROM8。
- 首条原始高负载，ROM8 共同 eager 328.15，Q4 395.26，Q6 406.56，DFlash eager 454.20 goodput tok/s。Q6 的原始吞吐相对 ROM8 +5.3%，输出 token 的 SLO 通过占比 81.3%→95.6%。Q6 同时改变 cap、深度与分支，单项贡献由 CUPTI 复测。SwiGLU 融合虽降低局部开销，独立服务试验未见增益。
- 等暴露的定向重放优于同一模型的均匀顺序，但相对两个锚点各自最强低维对照为 −4.5% 和 +6.9%，配对区间跨零。匹配 K2 的并行 Block 在真实 A40 复核，暖启动的延迟差低于锁定门槛，独立的两词元并行路径在前缀和普通 MTP 对照上未晋级。
- 自然 EOS 五负载的原三面板保持不变，额外 64 题被预先加入独立评分以提高精度。官方 IFEval 严格评分 256 题 CPU preflight 通过。长输出、长上下文及同轮原始 fixed 重测入口已准备。选择只使用冻结开发轨迹，不早看自然指标。Phase I 两套论文文件 SHA-256 复核完成。

## 2026-12-03 20:58 CST 封存部署审计

- 实际 27 个应用和优化配置完成选型。SHA-256 f2081aa93da830b93ca9aef83e577a81cffd1428d14eba4e0ea483144fe3c37b 固定了源命令、日志、质量前置证据、资源合同与部署样本。
- 四臂为 Native Triton graph/overlap、DFlash Q8 原生 Graph、EAGLE-3 graph/Spec V2 overlap 与 ROM Q6 窄树＋常驻几何＋packed commit＋草稿 Graph。ROM 目标 verifier 采用 eager。最高负载开发种子结果为 DFlash 458.98 和 ROM 439.82 goodput tok/s。选择目标是原开发种子最高两个负载的 goodput 和。
- Q6 选定版本真实生命周期测试通过。独立 192 题性能面板、256 题质量面板及五种到达率在看见正式结果前封存，输入 SHA-256 为 8357c55d630b68421f3e449b3a2042b45c834772cd4ffbd96d20d4f1ad0075ae。长输出与长上下文对照同步排队。
- P2-R5-preservation-001 核验 Phase I 分支与 30 项内容哈希，包括实际加载 Qwen 全部权重分片、三个草稿文件、六臂原始结果和两套论文副本。Phase II 开发产物已另存本地工作区。

## 2026-12-03 21:31 CST 定向目标复核

审计 8c0db245392b4b5a8c4231210f826a3a 判定 MINOR_DRIFT。Phase II 主线和锁定门槛保持对齐。补齐两项比较控制。用已验证完整的原 ROM Q8 eager 食谱承接同一独立自然面板，只作为旧方法对照，不从独立结果重选模型。用冻结 Native Graph 补足全量历史任务的 vanilla 参考。DFlash 仍是冻结的最强控制，质量对照复用同一批真实 Q6 预测，须证明输入、上下文、食谱和预测原件一致。

在线 Recorded-draft 的两例不同提交与实际调度联动，保留为 G0 的归因缺口。目标是用原始同前缀、同候选和 peer contexts 做可检验的最小复现。已验证的 eager/graph/selected Q6 安全边界不会替代这两例的原始数值证据。现有线上测量继续执行。机制分支、质量边界和论文冻结不变。

## 2026-12-03 Phase II 收口核验

上一轮定向复核的三项补充已实跑。原始 Q8 的同一自然流量和补充 IFEval 完成并留有 P2-R4-q8-companion-report-001。Native Graph 生成了同样的 1,483 道历史样本，经实参、冻结权重与候选原件核对，复用同一 Q6 预测。两次 WASI 评分对 Q6 的 1,483 个逐题状态完全一致。在线 Q8 两处提交差异和 Q6/DFlash 三处最早的独立流量分歧均完成受控同前缀 A40 复查，五组独立 FP32 全词表向量完成重复读回。旧调度过程含未存档的原 KV 数值，G0 保留部分验证。

冻结选择 SHA-256 与两套服务输入已重新核对。Phase I 的 30 项源内容在 P2-R5-close-preservation-001 二次逐文件验证，与起点取证 JSON 逐字节相同。用户要求的主线、约束和终态在 FINAL_GO_NO_GO.md 汇总。

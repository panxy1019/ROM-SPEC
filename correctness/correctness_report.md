# Qwen3-8B 树验证正确性首轮报告

## 测试范围

六组已有 CPU 验证器测试在隔离源码副本上通过，覆盖串行 full-prefix oracle、beam 分支、查询预算、证书、KV 堆叠和行退出。前两次打包后的 CPU 执行缺少原测试指定的临时目录或冻结 CLI fixture。修复目录与 fixture 后，第三次执行的六项均退出 0。

真实 BF16 回放从 128-token 历史面板取每个 batch 和任务的前两个已有分歧组。入选规则富集分歧样例，可用于故障诊断。结果是 8 个组、20 个序列实例和 14 个首次分歧，涉及 10 个不同提示。每项重放在同一 consumed prefix 上取 native graph、ROM tree、无缓存 BF16 复算和关闭 TF32 的 FP32 math attention 复算。目标权重源均为同一份原 BF16 权重。保存完整 logits、目标位置、父节点、可见 KV 位置和提交时的源到目的槽位。

## 结构与数值

| 检查项 | 观察 |
|---|---:|
| 树验证轮次 | 570 |
| 逐节点检查祖先 mask、token 和逻辑位置 | 26,819 |
| 在首尾两个 transformer 层逐槽核对已复制的 K/V | 2,540 |
| B=1 / B=4 首次分歧 | 4 / 10 |
| 两赢家在 native BF16 logits 中打平 | 9 / 14 |
| native 的两个赢家差不超过一个局部 BF16 ULP | 14 / 14 |
| 无缓存 FP32 的赢家属于 native/tree 两个赢家之一 | 14 / 14 |
| FP32 赢家为 native / tree 的赢家 | 5 / 9 |

实际图的调度宽度为 16 或 28。两赢家在第一次分歧前消费完全相同的 token。逐位置检查支持这批分歧符合有限精度下的近并列改序。FP32 对齐复算拆分了参考路径与具体缓存布局。剩余的 G0 范围包括真实 B=16、混合 EOS 退出以及 SGLang paged KV、请求重排和 chunked prefill。本诊断的分歧比例依赖样例选择。

- [CPU 测试回执](../results/raw/E0-cpu-reference-003/cpu_checks.json)
- [GPU 结构审计](../results/raw/E0-Q8-prefix-audit-002/correctness_summary.json) · [首次分歧原始记录](../results/raw/E0-Q8-prefix-audit-002/divergences.jsonl)
- [研究登记与重现命令](../EXPERIMENT_REGISTRY.yaml)

# 推测解码基线资格与方法重叠

| 方法 | 状态和转移 | 输出头 | 实验定位 |
|---|---|---|---|
| EAGLE | 末层特征，给定 token 的自回归特征草稿 | 使用目标输出头 | 特征转移的直接先例，不能把末层特征草稿作为独立创新 |
| EAGLE-2 | EAGLE 草稿，依上下文置信度动态组织树 | 沿用特征草稿输出 | 动态树与置信度分配强对照 |
| EAGLE-3 | 多个目标层的特征融合，训练中滚动模拟，直接监督 token | 学习式草稿输出 | 同引擎学习型强基线，另用相同冻结嵌入和 shortlist 的低维控制检验机制 |
| DFlash | 多层目标特征作为条件，整块草稿并行预测 | 可复用目标输出头 | 相同 target 和显存限制下按原生生成块比较，实测物理验证宽度 |
| NarrowSpec | 学习的输入与输出适配器，压缩完整 DFlash／EAGLE-3 残差流 | DFlash 预先合成适配器和冻结输出头 | 同时覆盖压缩残差流和线性输出头合成。主要实测使用量化目标和 B200／GB10 |
| SlimSpec | EAGLE-3 草稿输出的低秩参数化 | 低秩内维、全词表 | 对照“只有 head 低秩”的贡献 |
| ROM-Spec v0 | 目标末层 POD、线性 ridge 加 token 条件闭合 | 固定重构与冻结输出头复合，主实验用 8192 shortlist | 对齐前缀分解、相同预算比较，系统收益需同引擎实测 |

已核查原始论文和作者材料。当前可检验的问题是，固定低维维数与相同训练数据后，末层状态投影、决策敏感目标以及显式动力学是否提供独立收益。NarrowSpec 已包含相同形式的线性映射结合律，SlimSpec 已实测低秩草稿词表头，两点须纳入差异定位。公开原文中的数值与本项目 A40 BF16 结果各自采用独立协议。

- [EAGLE](https://proceedings.mlr.press/v235/li24bt.html) · [EAGLE-2](https://aclanthology.org/2024.emnlp-main.422/) · [EAGLE-3](https://arxiv.org/abs/2503.01840)
- [DFlash](https://arxiv.org/abs/2602.06036) · [作者的 Qwen3-8B 权重卡](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16)
- [NarrowSpec](https://arxiv.org/abs/2611.23835) · [SlimSpec](https://arxiv.org/abs/2605.10453)
- [SPEED-Bench](https://proceedings.mlr.press/v306/abramovich26a.html) · [SGLang v0.5.12](https://github.com/sgl-project/sglang/releases/tag/v0.5.12)

已核验两个模型的配置、词表空间和实际下载 SHA-256。EAGLE-3 采用作者项目列出的 AngelSlim Qwen3-8B 权重，DFlash 采用 z-lab 的 Qwen3-8B block 16 权重。两者的引擎启动、greedy 提交序列和物理验证宽度仍需先通过 smoke。SGLang 候选标签 v0.5.12 的 commit 为 `127b9e3283f7c2a43234b852ff5c9f1796d53624`。常规 wheel 需要 glibc ≥2.34，当前节点为 2.31。R550 节点需要 CUDA 12 的程序包组合；后续核验项目隔离的 CUDA 12 构建，再确认 Triton 或 FlashInfer 可用性。

[候选校验记录](../results/raw/E1-candidate-qualification-002/baseline_manifest.json) · [SGLang CUDA 版本选择](https://github.com/sgl-project/sglang/blob/v0.5.12/docker/Dockerfile) · [NVIDIA 兼容性表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

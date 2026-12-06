# ROM-Spec certificate and throughput

The [final paper tables](final_paper_tables.md) include per-sequence denominators, public Hugging Face controls across three targets, and both 64-prompt ablations.

All timings use paired A40 runs on identical GSM8K and HumanEval prompts. The two arms alternate after warmup. Speed is the median of paired throughput ratios.

## Full Qwen3-8B downstream scores

The 28-query ROM policy matches the checkpoint, certificate and runtime from the corresponding wide timing records. The score protocol uses B=16, greedy nonthinking chat, EOS stopping and a 1,024-token ceiling.

| Policy | Dataset | Native | ROM-Spec | Change (pp) | Paired gains | Paired losses |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 28-query cap | GSM8K | 1199/1319 (90.90%) | 1210/1319 (91.74%) | +0.83 | 23 | 12 |
| Fixed 28-query cap | HumanEval | 140/164 (85.37%) | 140/164 (85.37%) | +0.00 | 0 | 0 |
| Dynamic cap and CUDA graph | GSM8K | 1199/1319 (90.90%) | 1206/1319 (91.43%) | +0.53 | 21 | 14 |
| Dynamic cap and CUDA graph | HumanEval | 140/164 (85.37%) | 140/164 (85.37%) | +0.00 | 1 | 1 |

## Paired speed and draft efficiency

The prompt offset identifies the input cohort separately from the detailed per-pair records. Matches exclude the known anchor, target corrections and bonus tokens.

| Timing record | B | Offset | Pairs | Speedup [IQR] | Matches per pass | Matches per row | Draft + head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [tree-budgeted-compact-b4](../certified-tree/tree-budgeted-compact-b4.json) | 4 | 24 | 12 | 1.701× [1.551, 1.865] | 3.671 | 0.918 | 2.75% |
| [tree-budgeted-dynamic16-28-both-graph-original-b1](../certified-tree/tree-budgeted-dynamic16-28-both-graph-original-b1.json) | 1 | 0 | 32 | 1.656× [1.535, 1.889] | 0.984 | 0.984 | 3.55% |
| [tree-budgeted-dynamic16-28-graph-original-b1](../certified-tree/tree-budgeted-dynamic16-28-graph-original-b1.json) | 1 | 0 | 32 | 2.307× [2.132, 2.590] | 0.984 | 0.984 | 2.60% |
| [tree-budgeted-dynamic16-28-original-b1](../certified-tree/tree-budgeted-dynamic16-28-original-b1.json) | 1 | 0 | 32 | 1.840× [1.679, 2.085] | 0.984 | 0.984 | 2.64% |
| [tree-budgeted-fused256-original-b1](../certified-tree/tree-budgeted-fused256-original-b1.json) | 1 | 0 | 32 | 1.849× [1.714, 1.988] | 1.008 | 1.008 | 2.76% |
| [tree-budgeted-wide-b1](../certified-tree/tree-budgeted-wide-b1.json) | 1 | 24 | 48 | 2.112× [1.911, 2.447] | 1.233 | 1.233 | 2.65% |
| [tree-budgeted-wide-b4](../certified-tree/tree-budgeted-wide-b4.json) | 4 | 0 | 8 | 1.568× [1.547, 1.617] | 3.620 | 0.905 | 3.12% |
| [tree-budgeted-wide-ratio-control-b1](../certified-tree/tree-budgeted-wide-ratio-control-b1.json) | 1 | 0 | 32 | 1.863× [1.764, 2.003] | 1.000 | 1.000 | 2.62% |
| [llama-budgeted-independent-b1](../llama-budgeted-independent-b1.json) | 1 | 0 | 48 | 1.729× [1.504, 1.899] | 0.934 | 0.934 | 3.61% |
| [llama-budgeted-independent-b4](../llama-budgeted-independent-b4.json) | 4 | 0 | 12 | 1.286× [1.220, 1.405] | 2.831 | 0.708 | 3.61% |
| [paired-qwen-refined-original-b1](../paired-qwen-refined-original-b1.json) | 1 | 0 | 32 | 1.856× [1.753, 1.991] | 1.012 | 1.012 | 2.64% |
| [paired-qwen-refined-original-b4](../paired-qwen-refined-original-b4.json) | 4 | 0 | 8 | 1.544× [1.497, 1.589] | 3.125 | 0.781 | 2.79% |
| [tree-llama-budgeted-stacked-packed12-b4](../transfer-study/llama8b/tree-llama-budgeted-stacked-packed12-b4.json) | 4 | 24 | 12 | 1.406× [1.265, 1.488] | 3.333 | 0.833 | 3.56% |
| [tree-llama-budgeted-wide-b1](../transfer-study/llama8b/tree-llama-budgeted-wide-b1.json) | 1 | 24 | 48 | 1.853× [1.666, 2.181] | 1.063 | 1.063 | 3.63% |
| [tree-llama-confirmation-offset48-b4](../transfer-study/llama8b/tree-llama-confirmation-offset48-b4.json) | 4 | 48 | 32 | 1.419× [1.309, 1.454] | 3.394 | 0.849 | 3.68% |
| [tree-llama-graph-both-independent-b1](../transfer-study/llama8b/tree-llama-graph-both-independent-b1.json) | 1 | 0 | 48 | 1.726× [1.497, 1.891] | 0.934 | 0.934 | 3.80% |
| [tree-llama-graph-merged-mlp-cap8-independent-b4](../transfer-study/llama8b/tree-llama-graph-merged-mlp-cap8-independent-b4.json) | 4 | 0 | 12 | 1.303× [1.268, 1.321] | 2.406 | 0.602 | 3.47% |
| [tree-llama-graph-onpolicy-packed-independent-b1](../transfer-study/llama8b/tree-llama-graph-onpolicy-packed-independent-b1.json) | 1 | 0 | 48 | 1.917× [1.680, 2.068] | 0.941 | 0.941 | 3.58% |
| [tree-llama-graph-retire-balanced-cap8-independent-b4](../transfer-study/llama8b/tree-llama-graph-retire-balanced-cap8-independent-b4.json) | 4 | 0 | 12 | 1.372× [1.320, 1.531] | 2.590 | 0.647 | 3.66% |
| [tree-llama-graph-retire-compact-independent-b4](../transfer-study/llama8b/tree-llama-graph-retire-compact-independent-b4.json) | 4 | 0 | 12 | 1.329× [1.269, 1.455] | 2.831 | 0.708 | 3.54% |
| [tree-llama-graph-retire-wide-cap8-independent-b4](../transfer-study/llama8b/tree-llama-graph-retire-wide-cap8-independent-b4.json) | 4 | 0 | 12 | 1.365× [1.325, 1.498] | 2.545 | 0.636 | 3.58% |
| [tree-llama-graph-retire-wide-independent-b4](../transfer-study/llama8b/tree-llama-graph-retire-wide-independent-b4.json) | 4 | 0 | 12 | 1.329× [1.290, 1.448] | 2.847 | 0.712 | 3.60% |
| [tree-llama-graph-rom-independent-b1](../transfer-study/llama8b/tree-llama-graph-rom-independent-b1.json) | 1 | 0 | 48 | 1.855× [1.618, 2.024] | 0.934 | 0.934 | 3.57% |
| [tree-llama-graph-stacked-packed12-independent-b4](../transfer-study/llama8b/tree-llama-graph-stacked-packed12-independent-b4.json) | 4 | 0 | 12 | 1.284× [1.219, 1.387] | 2.831 | 0.708 | 3.52% |
| [tree-llama-graph-stacked-packed8-independent-b4](../transfer-study/llama8b/tree-llama-graph-stacked-packed8-independent-b4.json) | 4 | 0 | 12 | 1.344× [1.280, 1.452] | 2.518 | 0.629 | 3.52% |
| [tree-llama-graph-stacked12-b4](../transfer-study/llama8b/tree-llama-graph-stacked12-b4.json) | 4 | 24 | 12 | 1.411× [1.287, 1.480] | 3.333 | 0.833 | 3.52% |
| [tree-q14-budgeted-compact-b4](../transfer-study/qwen14b/tree-q14-budgeted-compact-b4.json) | 4 | 24 | 8 | 1.189× [1.113, 1.267] | 1.967 | 0.492 | 2.09% |
| [tree-q14-budgeted-wide-b1](../transfer-study/qwen14b/tree-q14-budgeted-wide-b1.json) | 1 | 24 | 32 | 1.487× [1.330, 1.591] | 0.577 | 0.577 | 2.05% |

## Certificate and reproducibility

The scaled Qwen held-out error bound covers 47 of 48 problems and 287 of 288 aligned positions. A covered position is a strict winner approval only when the estimated error-to-margin ratio is below 0.5. The conformal guarantee is problem-level and requires exchangeable aligned paths. The frozen target still verifies the emitted path and its KV entries.

- [Error by rollout depth](tree_certificate_routing/tree_error_horizons.csv)
- [Acceptance by error-to-margin ratio](tree_certificate_routing/tree_acceptance_curve.svg)
- [Interleaved throughput scaling](rom_query_budget_scaling.svg)
- [Qwen physical query ablation](qwen_adaptive_query_ablation.svg)
- [Full sealed fixed-tree scores](../refined-quality/qwen8b/scores.json)
- [Full sealed dynamic graph scores](../refined-quality/qwen8b-dynamic-graph/scores.json)
- [Derivation](../../THEORY.md)
- [Reproduction commands](../../REPRODUCE.md)

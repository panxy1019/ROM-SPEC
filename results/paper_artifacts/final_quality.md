## Downstream quality of the frozen Qwen3-8B target

| Policy | Dataset | Native | ROM-Spec | Δ pp [conservative 95% interval] | Gains / losses | Token-identical |
|---|---|---:|---:|---:|---:|---:|
| Fixed 28-query cap | gsm8k | 1199/1319 (90.90%) | 1210/1319 (91.74%) | +0.83 [-0.65, +2.31] | 23 / 12 | 588/1319 |
| Fixed 28-query cap | humaneval | 140/164 (85.37%) | 140/164 (85.37%) | +0.00 [-2.64, +2.64] | 0 / 0 | 138/164 |
| Dynamic cap and CUDA graph | gsm8k | 1199/1319 (90.90%) | 1206/1319 (91.43%) | +0.53 [-0.97, +2.02] | 21 / 14 | 585/1319 |
| Dynamic cap and CUDA graph | humaneval | 140/164 (85.37%) | 140/164 (85.37%) | +0.00 [-3.82, +3.82] | 1 / 1 | 140/164 |

Each pass/fail pair belongs to one official problem. Under independent problem sampling, each discordance direction has a binomial marginal. We combine two exact 97.5% Clopper–Pearson intervals for the gain and loss probabilities with a union bound and subtract their endpoints. These conservative intervals quantify generalization uncertainty even with zero observed discordances. Scores on the finite benchmarks are exact under the stated evaluator. No prospective noninferiority margin was specified.

[Quality counts and interval endpoints](final_quality.csv) · [Full scoring protocol and prediction hashes](../refined-quality/qwen8b-dynamic-graph/scores.json)

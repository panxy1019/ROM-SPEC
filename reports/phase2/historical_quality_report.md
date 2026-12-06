# Full historical SGLang quality and output audit

Full official GSM8K and HumanEval paired historic regressions, evaluated on the frozen greedy BF16 target, templates, natural EOS and 1,024-token maximum. Accuracy and token identity measure different outcomes. Divergence positions are zero-based on the generated continuation.

| Control | Task | ROM / control passes | Paired gain / loss | ROM − control pp | Familywise one-sided 95% lower pp | Exact output | First divergence P50 | Length P50 ROM / control |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash | gsm8k | 1214 / 1213 of 1319 | 21 / 20 | +0.08 | -1.54 | 583 | 67 | 255 / 256 |
| DFlash | humaneval | 140 / 141 of 164 | 0 / 1 | -0.61 | -3.83 | 143 | 152 | 192 / 191.5 |
| Native | gsm8k | 1214 / 1206 of 1319 | 24 / 16 | +0.61 | -0.99 | 585 | 64 | 255 / 255 |
| Native | humaneval | 140 / 140 of 164 | 1 / 1 | +0.00 | -3.82 | 141 | 141 | 192 / 192 |

The identical Q6 predictions acquired 0 different per-example status labels between the two official scoring jobs. The JSON lists any differences.

The target labels are the original dataset numeric answers and sandboxed tests. Per-problem prefix hashes, EOS/cap counters, outcome flips and ranges are retained in the generated JSON and score manifests.

## Paired single-token baselines on A40

All runs use BF16 models with SDPA on one NVIDIA A40, PyTorch 2.11.0+cu126 and Transformers 5.14.1. The project’s shared greedy verifier runs the Hugging Face target either eagerly or with a width-one CUDA graph. The graph captures the transformer body. Vocabulary projection and greedy token selection execute outside it. Graph arms reserve 512 static KV positions. Eager sizes its static cache to the input and generation budget. Both pairings use the same captured ROM with the dynamic 16/28 policy. The transferred policy keeps the Qwen gate constants (tail fraction 0.15 and incremental cost 0.006) and uses the model-specific fixed-28 certificate. The pruning ratio is 24 for the two Qwen models and 160 for Llama. A smaller candidate tree can use a narrower replay. Each timed pair includes prefill and synchronized wall time. Graph capture and the warm-up pair per control take place before timing. Both controls run with the model and graph arenas resident.

This Qwen3-8B pilot uses the first four prompts per domain, 64 output tokens per prompt and two counterbalanced observations per group. The eight B=1 groups and two B=4 groups are resampled as clusters with both observations kept together. B=4 has one group in each domain, so resampling produces a zero-width interval.

Throughputs are medians of batch tokens per second. Speedup is the median within-pair wall time ratio. Each control has its own ROM timing.

| Model | B | Control | Prompts | Groups | Target tok/s (per seq) | ROM tok/s (per seq) | Speedup [Q1, Q3] | 95% interval |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | eager | 8 | 8 | 24.53 (24.53) | 54.84 (54.84) | 2.238 [2.177, 2.460] | [2.024, 2.718] |
| Qwen3-8B | 1 | graph | 8 | 8 | 33.20 (33.20) | 54.60 (54.60) | 1.646 [1.601, 1.820] | [1.480, 2.005] |
| Qwen3-8B | 4 | eager | 8 | 2 | 95.33 (23.83) | 158.14 (39.54) | 1.660 [1.534, 1.787] | [1.660, 1.660] |
| Qwen3-8B | 4 | graph | 8 | 2 | 113.70 (28.42) | 158.08 (39.52) | 1.390 [1.314, 1.467] | [1.390, 1.390] |

### Per-sequence acceptance

Each row pools raw verification counters. Accepted draft tokens per scheduled sequence-pass equal M/(B·V), where M is the number of matched speculative tokens and V is the number of post-prefill verifier calls. The scheduled denominator includes rows that have finished. Nominal τ adds one target token per scheduled sequence-pass. Realized commits use the count of tokens emitted during verification, including matches, corrections, bonuses and target-only tokens. The active-sequence denominator counts one pass for each correction, bonus or target-only token. Exact sequences compare full greedy token IDs against the indicated single-token control.

| Model | B | Control | Exact sequences | Accepted/seq/pass | Nominal τ | Realized/seq/pass | Accepted/active seq | Active τ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | eager | 16/16 | 0.969 | 1.969 | 1.969 | 0.969 | 1.969 |
| Qwen3-8B | 1 | graph | 16/16 | 0.969 | 1.969 | 1.969 | 0.969 | 1.969 |
| Qwen3-8B | 4 | eager | 16/16 | 0.911 | 1.911 | 1.800 | 1.024 | 2.024 |
| Qwen3-8B | 4 | graph | 16/16 | 0.911 | 1.911 | 1.800 | 1.024 | 2.024 |

The audit checks frozen prompt IDs and order against the source manifest, the recorded verifier and ROM hashes, and the token accounting in every timed pair. CUDA graphs replayed for all 1,304 ROM verification calls and all 1,260 width-one graph control calls. Eager performed 1,260 verification calls with zero replays. The CSV includes counts by replay width, identical-ROM-counter pair counts, per-sequence throughput, and SHA-256 fingerprints of the raw files, cohort, model source manifest, archives and runtime sources.
[Complete timings, counts and provenance](final_graph_matrix_pilot.csv) · [Speedup figure](final_graph_matrix_pilot.svg)

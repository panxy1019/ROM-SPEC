## Paired single-token baselines on A40

All runs use BF16 models with SDPA on one NVIDIA A40, PyTorch 2.11.0+cu126 and Transformers 5.14.1. The project’s shared greedy verifier runs the Hugging Face target either eagerly or with a width-one CUDA graph. The graph captures the transformer body. Vocabulary projection and greedy token selection execute outside it. Graph arms reserve 512 static KV positions. Eager sizes its static cache to the input and generation budget. Both pairings use the same captured ROM with the dynamic 16/28 policy. The transferred policy keeps the Qwen gate constants (tail fraction 0.15 and incremental cost 0.006) and uses the model-specific fixed-28 certificate. The pruning ratio is 24 for the two Qwen models and 160 for Llama. A smaller candidate tree can use a narrower replay. Each timed pair includes prefill and synchronized wall time. Graph capture and the warm-up pair per control take place before timing. Both controls run with the model and graph arenas resident.

The frozen cohorts begin at offset 8 in GSM8K and HumanEval. Llama and Qwen3-14B use 32 unique prompts at B=1 and 64 at B=4. Qwen3-8B uses a smaller subset of the same pool with 8 unique prompts at B=1 and 16 at B=4. Each prompt generates 32 tokens. Each group runs once per control with alternating arm order within each domain. The control order is graph followed by eager at B=1 and eager followed by graph at B=4. The 95% interval resamples whole groups within each domain across 10,000 draws with seed 271828. It describes prompt-group variation within this cohort.

Throughputs are medians of batch tokens per second. Speedup is the median within-pair wall time ratio. Each control has its own ROM timing.

| Model | B | Control | Prompts | Groups | Target tok/s (per seq) | ROM tok/s (per seq) | Speedup [Q1, Q3] | 95% interval |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | eager | 8 | 8 | 24.89 (24.89) | 56.75 (56.75) | 2.312 [2.185, 2.489] | [2.169, 2.490] |
| Qwen3-8B | 1 | graph | 8 | 8 | 33.04 (33.04) | 56.86 (56.86) | 1.736 [1.661, 1.866] | [1.653, 1.875] |
| Qwen3-8B | 4 | eager | 16 | 4 | 91.82 (22.96) | 154.86 (38.71) | 1.686 [1.615, 1.730] | [1.595, 1.722] |
| Qwen3-8B | 4 | graph | 16 | 4 | 107.76 (26.94) | 154.66 (38.66) | 1.435 [1.381, 1.468] | [1.357, 1.471] |
| Llama-3.1-8B | 1 | eager | 32 | 32 | 32.82 (32.82) | 65.73 (65.73) | 2.011 [1.659, 2.428] | [1.773, 2.177] |
| Llama-3.1-8B | 1 | graph | 32 | 32 | 35.68 (35.68) | 65.96 (65.96) | 1.874 [1.562, 2.229] | [1.669, 2.040] |
| Llama-3.1-8B | 4 | eager | 64 | 16 | 118.42 (29.61) | 146.20 (36.55) | 1.262 [1.233, 1.402] | [1.248, 1.379] |
| Llama-3.1-8B | 4 | graph | 64 | 16 | 118.61 (29.65) | 145.87 (36.47) | 1.236 [1.219, 1.420] | [1.222, 1.361] |
| Qwen3-14B | 1 | eager | 32 | 32 | 19.09 (19.09) | 26.95 (26.95) | 1.406 [1.229, 1.624] | [1.271, 1.479] |
| Qwen3-14B | 1 | graph | 32 | 32 | 20.04 (20.04) | 26.90 (26.90) | 1.340 [1.174, 1.533] | [1.213, 1.408] |
| Qwen3-14B | 4 | eager | 64 | 16 | 67.78 (16.95) | 73.50 (18.37) | 1.058 [1.019, 1.101] | [1.021, 1.090] |
| Qwen3-14B | 4 | graph | 64 | 16 | 67.71 (16.93) | 73.42 (18.35) | 1.067 [1.002, 1.112] | [1.003, 1.092] |

### Per-sequence acceptance

Each row pools raw verification counters. Accepted draft tokens per scheduled sequence-pass equal M/(B·V), where M is the number of matched speculative tokens and V is the number of post-prefill verifier calls. The scheduled denominator includes rows that have finished. Nominal τ adds one target token per scheduled sequence-pass. Realized commits use the count of tokens emitted during verification, including matches, corrections, bonuses and target-only tokens. The active-sequence denominator counts one pass for each correction, bonus or target-only token. Exact sequences compare full greedy token IDs against the indicated single-token control.

| Model | B | Control | Exact sequences | Accepted/seq/pass | Nominal τ | Realized/seq/pass | Accepted/active seq | Active τ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | eager | 5/8 | 1.102 | 2.102 | 2.102 | 1.102 | 2.102 |
| Qwen3-8B | 1 | graph | 5/8 | 1.102 | 2.102 | 2.102 | 1.102 | 2.102 |
| Qwen3-8B | 4 | eager | 12/16 | 1.038 | 2.038 | 1.908 | 1.195 | 2.195 |
| Qwen3-8B | 4 | graph | 12/16 | 1.038 | 2.038 | 1.908 | 1.195 | 2.195 |
| Llama-3.1-8B | 1 | eager | 27/32 | 1.120 | 2.120 | 2.120 | 1.120 | 2.120 |
| Llama-3.1-8B | 1 | graph | 27/32 | 1.120 | 2.120 | 2.120 | 1.120 | 2.120 |
| Llama-3.1-8B | 4 | eager | 56/64 | 0.896 | 1.896 | 1.693 | 1.124 | 2.124 |
| Llama-3.1-8B | 4 | graph | 56/64 | 0.896 | 1.896 | 1.693 | 1.124 | 2.124 |
| Qwen3-14B | 1 | eager | 27/32 | 0.446 | 1.446 | 1.446 | 0.446 | 1.446 |
| Qwen3-14B | 1 | graph | 27/32 | 0.446 | 1.446 | 1.446 | 0.446 | 1.446 |
| Qwen3-14B | 4 | eager | 55/64 | 0.426 | 1.426 | 1.295 | 0.489 | 1.489 |
| Qwen3-14B | 4 | graph | 55/64 | 0.426 | 1.426 | 1.295 | 0.489 | 1.489 |

The audit checks frozen prompt IDs and order against the source manifest, the recorded verifier and ROM hashes, and the token accounting in every timed pair. CUDA graphs replayed for all 4,026 ROM verification calls and all 3,348 width-one graph control calls. Eager performed 3,348 verification calls with zero replays. The CSV includes counts by replay width, identical-ROM-counter pair counts, per-sequence throughput, and SHA-256 fingerprints of the raw files, cohort, model source manifest, archives and runtime sources.
[Complete timings, counts and provenance](final_graph_matrix.csv) · [Speedup figure](final_graph_matrix.svg)

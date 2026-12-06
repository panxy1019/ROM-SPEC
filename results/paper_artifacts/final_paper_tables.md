# ROM-Spec | Final experimental tables

All timings use one NVIDIA A40. The following tables retain the measurement protocol appropriate to each scientific question. The historical acceptance records identify the source of the earlier batch-level counts. The paired control matrices evaluate dynamic 16/28 ROM-Spec against single-token generation. The two controlled ablations evaluate tree allocation and reduced-state dynamics. The full-task evaluation reports frozen Qwen3-8B responses, scored independently of the timing runs.

[ICML methods and results draft, English](icml_methods_results.md) · [中文方法与结果详稿](icml_methods_results_zh.md) · [Source and figure manifest](final_paper_manifest.json)

## Acceptance per sequence

These historical records identify the source of the previously quoted acceptance numbers. The direct three-way timing comparison below uses its own policy and cohort. The CSV covers every pooled timing record in the previous audit.

| Target | B | Policy | Draft matches / target calls | Batch matches/pass | Accepted/seq/pass | τ = 1 + accepted | Realized commits/seq/pass | Accepted/active seq | τ active |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 1 | [Dynamic 16/28, graph](../certified-tree/tree-budgeted-dynamic16-28-graph-original-b1.json) | 1,000 / 1,016 | 0.984 | 0.984 | 1.984 | 1.984 | 0.984 | 1.984 |
| Qwen3-8B | 4 | [Fixed 28](../certified-tree/tree-budgeted-wide-b4.json) | 1,028 / 284 | 3.620 | 0.905 | 1.905 | 1.775 | 1.040 | 2.040 |
| Llama-3.1-8B | 1 | [On-policy drafter, graph](../transfer-study/llama8b/tree-llama-graph-onpolicy-packed-independent-b1.json) | 1,466 / 1,558 | 0.941 | 0.941 | 1.941 | 1.941 | 0.941 | 1.941 |
| Llama-3.1-8B | 4 | [Fixed 12](../transfer-study/llama8b/tree-llama-confirmation-offset48-b4.json) | 4,046 / 1,192 | 3.394 | 0.849 | 1.849 | 1.691 | 1.007 | 2.007 |
| Qwen3-14B | 1 | [Fixed wide](../transfer-study/qwen14b/tree-q14-budgeted-wide-b1.json) | 738 / 1,278 | 0.577 | 0.577 | 1.577 | 1.577 | 0.577 | 1.577 |
| Qwen3-14B | 4 | [Fixed compact](../transfer-study/qwen14b/tree-q14-budgeted-compact-b4.json) | 720 / 366 | 1.967 | 0.492 | 1.492 | 1.377 | 0.556 | 1.556 |

Let M count newly matched speculative edges, V count verification calls after prefill, and U count tokens actually emitted by those calls. We pool counts before division. For a batch of size B, the exposure is B·V original batch slots over all target passes, including slots whose sequence has already finished. The per-sequence acceptance is M/(B·V). The requested nominal τ adds one target token per scheduled sequence-pass. Measured throughput in tokens per pass is U/(B·V). For these fixed-length runs EOS stopping is disabled and the proposal depth leaves one output position for a target token. Every active sequence-pass therefore contributes exactly one correction, bonus or target-only token. The exact active denominator is U−M. Completed rows emit zero but still count in the B·V denominator. This distinction explains the gap between nominal τ and realized throughput. In the supplementary row-retirement variants B·V still refers to original batch slots and physical active batch sizes may shrink. Prefill supplies the initial token and is excluded from all three counts. The decomposition U = M + corrections + bonuses + target-only tokens holds exactly for every source row.

[Complete counters, denominators and source hashes](final_acceptance.csv) · [Figure 1, vector](final_sequence_acceptance.svg)

## Direct comparisons through Hugging Face `model.generate()`

All three target-only controls use the public Transformers generation loop, the frozen target, greedy decoding, SDPA, and a 32-token fixed output. HF eager uses the model’s default dynamic cache. The static eager control and graph control share one preallocated 512-position cache. The graph adapter replays the same target backbone for width-one decode using generation’s position IDs and attention mask. The output head, token choice and loop run through Transformers in all three. ROM uses the compiled dynamic 16/28 policy and its own tree verifier. Prefill, token selection and Python control flow are timed; model loading, compilation, graph capture and the warm-up group are excluded. Baseline comparison through the shared verifier is reported separately.

There are eight GSM8K and eight HumanEval inputs per model at offsets 48–55 per task. Each group receives all four arms in a balanced rotating order. Each B=1 cell has 16 groups; each B=4 cell has four. All four arms of a group have equal generated token counts. The ROM measurement is shared across the three paired comparisons within a group. The column labeled IQR is between-group variation. Intervals in the CSV use a prompt-group bootstrap stratified by task (20,000 draws) and are especially coarse at B=4. Each nonprefill graph replay is counted; the script verifies 31 replays per 32-token completion.

| Model | B | HF control | HF tok/s | ROM tok/s | Paired speedup [IQR] |
|---|---:|---|---:|---:|---:|
| Qwen3-8B | 1 | HF eager, default cache | 28.08 | 54.23 | 1.935 [1.723, 2.418] |
| Qwen3-8B | 1 | HF eager, static cache | 25.44 | 54.23 | 2.138 [1.900, 2.619] |
| Qwen3-8B | 1 | HF graph, static cache | 32.88 | 54.23 | 1.653 [1.473, 2.029] |
| Qwen3-8B | 4 | HF eager, default cache | 96.20 | 136.01 | 1.435 [1.353, 1.478] |
| Qwen3-8B | 4 | HF eager, static cache | 94.74 | 136.01 | 1.449 [1.372, 1.492] |
| Qwen3-8B | 4 | HF graph, static cache | 109.80 | 136.01 | 1.250 [1.201, 1.271] |
| Llama-3.1-8B | 1 | HF eager, default cache | 35.50 | 65.85 | 1.851 [1.482, 2.089] |
| Llama-3.1-8B | 1 | HF eager, static cache | 32.91 | 65.85 | 2.001 [1.590, 2.255] |
| Llama-3.1-8B | 1 | HF graph, static cache | 35.47 | 65.85 | 1.861 [1.473, 2.097] |
| Llama-3.1-8B | 4 | HF eager, default cache | 123.66 | 141.40 | 1.167 [1.130, 1.202] |
| Llama-3.1-8B | 4 | HF eager, static cache | 111.85 | 141.40 | 1.274 [1.247, 1.315] |
| Llama-3.1-8B | 4 | HF graph, static cache | 119.49 | 141.40 | 1.194 [1.168, 1.230] |
| Qwen3-14B | 1 | HF eager, default cache | 19.74 | 26.31 | 1.331 [1.158, 1.617] |
| Qwen3-14B | 1 | HF eager, static cache | 18.68 | 26.31 | 1.411 [1.222, 1.710] |
| Qwen3-14B | 1 | HF graph, static cache | 19.96 | 26.31 | 1.318 [1.145, 1.606] |
| Qwen3-14B | 4 | HF eager, default cache | 69.86 | 68.31 | 0.982 [0.941, 1.048] |
| Qwen3-14B | 4 | HF eager, static cache | 64.66 | 68.31 | 1.056 [1.024, 1.121] |
| Qwen3-14B | 4 | HF graph, static cache | 68.27 | 68.31 | 0.999 [0.968, 1.061] |


### Static eager and CUDA graph agreement under public generation

Both arms use the same HF generation loop, weights, static cache capacity and prompt. The counts below compare emitted IDs at 32 output positions per prompt.

| Target | B | Identical completions | Identical token positions |
|---|---:|---:|---:|
| Qwen3-8B | 1 | 16/16 | 512/512 |
| Qwen3-8B | 4 | 16/16 | 512/512 |
| Llama-3.1-8B | 1 | 16/16 | 512/512 |
| Llama-3.1-8B | 4 | 16/16 | 512/512 |
| Qwen3-14B | 1 | 16/16 | 512/512 |
| Qwen3-14B | 4 | 16/16 | 512/512 |

[Machine-readable table](final_public_hf.csv) · [Vector figure](final_public_hf.svg) · [Benchmark implementation](../../benchmarks/final_public_hf.py)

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

## Ablation A. Certificate-guided tree allocation

Qwen3-8B in BF16 with SDPA on one NVIDIA A40. All policies decode the same 64 unique raw prompts (32 GSM8K and 32 HumanEval, pinned positions 68–99 per source) at B=1 and B=4. Each prompt produces 32 tokens. The three-way timing block rotates six arm orders after warm-up. The two-way replay block alternates arm order and measures dynamic anew. Each policy shares the target, rank-128 ROM, learned rank router, fixed shortlist of 8,192 tokens, and captured target graphs. Wall time spans prefill and generation after graph capture.

| B | Timing block | Policy | Prompts | Graph slots / row-pass | Live queries / row-pass | Accepted drafts / row-pass | τ | Committed / row-pass | Graph slots / generated token | Tokens/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Three-way | Certified dynamic 16/28 | 64 | 20.184 | 19.889 | 1.168 | 2.168 | 2.168 | 9.02 | 60.06 |
| 1 | Three-way | Certified fixed 28 | 64 | 26.842 | 26.534 | 1.217 | 2.217 | 2.217 | 11.73 | 60.46 |
| 1 | Three-way | Uncertified anchor hash | 64 | 19.539 | 19.218 | 1.138 | 2.138 | 2.138 | 8.85 | 59.61 |
| 1 | Width replay | Certified dynamic 16/28 | 64 | 20.184 | 19.889 | 1.168 | 2.168 | 2.168 | 9.02 | 60.07 |
| 1 | Width replay | Uncertified width replay | 64 | 20.196 | 19.117 | 1.108 | 2.108 | 2.108 | 9.28 | 58.70 |
| 4 | Three-way | Certified dynamic 16/28 | 64 | 24.726 | 16.616 | 0.995 | 1.995 | 1.837 | 13.04 | 150.25 |
| 4 | Three-way | Certified fixed 28 | 64 | 26.788 | 22.182 | 1.041 | 2.041 | 1.879 | 13.81 | 151.91 |
| 4 | Three-way | Uncertified anchor hash | 64 | 20.145 | 16.495 | 0.974 | 1.974 | 1.797 | 10.86 | 150.57 |
| 4 | Width replay | Certified dynamic 16/28 | 64 | 24.726 | 16.616 | 0.995 | 1.995 | 1.837 | 13.04 | 149.93 |
| 4 | Width replay | Uncertified width replay | 64 | 24.746 | 19.774 | 1.016 | 2.016 | 1.851 | 12.95 | 151.13 |

The fixed arm applies the same error-based winner suppression and tail pruning as the dynamic arm with a static cap of 28. Both uncertified arms disable those two operations. The anchor-hash arm uses the leading anchor token to choose caps of 16 or 28 per batch, with a nominal wide share of 38.5%. The hash arm probes the historical B=1 operating point near 20.35 slots. The cap, availability of live nodes, and captured widths together determine scheduled work.

The width-replay control exchanges the two 16-prompt folds within each dataset and batch size. Each fold takes a balanced periodic schedule from the other fold's measured dynamic graph-width histogram. The control caps its candidates and pads its target graph to the same scheduled width on every pass, including the last pass. The graph-width schedule uses only the donor counts, and each arm can take as many passes as its own generation requires. The measured fit in physical slots per row-pass is B=1 20.184 vs 20.196 (0.06% absolute gap) and B=4 24.726 vs 24.746 (0.08% absolute gap). The control matches the scheduled backbone width per pass. The number of passes, live queries, LM-head work and end-to-end time remain measured outcomes.

A row-pass is one of the original batch slots in a target verification call after prefill, including finished rows. Counts are pooled before division. Accepted drafts count matched speculative edges. Nominal τ is one plus accepted drafts per row-pass. Measured commitments count tokens actually emitted by those calls, and the throughput column divides all generated tokens by summed wall time.

| B | Comparator | Dynamic minus comparator graph slots / row-pass | Dynamic minus comparator accepted drafts / row-pass | Dynamic speedup |
|---:|---|---:|---:|---:|
| 1 | Certified fixed 28 | -6.659 [-7.116, -6.197] | -0.048 [-0.093, +0.007] | 0.9943× [0.9752, 1.0194] |
| 1 | Uncertified anchor hash | +0.645 [+0.103, +1.185] | +0.030 [+0.000, +0.067] | 1.0075× [0.9944, 1.0234] |
| 1 | Uncertified width replay | -0.012 [-0.536, +0.518] | +0.060 [+0.009, +0.122] | 1.0263× [1.0039, 1.0552] |
| 4 | Certified fixed 28 | -2.062 [-2.552, -1.603] | -0.045 [-0.063, -0.027] | 0.9898× [0.9796, 0.9997] |
| 4 | Uncertified anchor hash | +4.581 [+3.678, +5.467] | +0.022 [-0.013, +0.061] | 0.9974× [0.9780, 1.0207] |
| 4 | Uncertified width replay | -0.020 [-0.819, +0.748] | -0.020 [-0.046, +0.004] | 0.9911× [0.9777, 1.0046] |

Brackets give paired 95% percentile intervals from 10,000 bootstrap replicates stratified by dataset. Each draw resamples matched batches with replacement and pools exposure counts within each arm. Speedup is the geometric mean of the paired comparator-to-dynamic wall-time ratios. There are 64 paired batches at B=1 and 16 at B=4 per comparison. The intervals describe variation over prompts at one timed repetition per batch and policy.

| B | Fixed vs dynamic | Hash vs dynamic | Width replay vs dynamic | Dynamic across blocks |
|---:|---:|---:|---:|---:|
| 1 | 53/64 | 58/64 | 51/64 | 64/64 |
| 4 | 60/64 | 56/64 | 59/64 | 64/64 |

The last table counts prompts with exactly equal generated token IDs for all 32 positions.

[Three-way counters and tokens](../final-tree/paired.json) · [Width-replay counters, tokens and donor manifest](../final-tree/matched.json) · [Vector figure](final_tree_ablation.svg) · [Raster figure](final_tree_ablation.png)

## Matched-parameter state-space ablation on Qwen3-8B

We fitted token-conditioned residual MLPs on the same 31,461 exact one-step transitions from 384 GSM8K-train and MBPP archive sequences. The POD arm updates the rank-128 state after centering, feature standardization and PCA. The dense arm updates all 4,096 standardized features directly. Each arm shares the frozen 128-channel token embedding input, fit-frequency shortlist of 8,192 token IDs, transition draws, sampled negatives, AdamW configuration and loss form. The primary pair uses 350 updates of 48 transitions with 256 negative draws per update. The objective combines sampled cross-entropy and normalized state MSE.

| State space | State width | MLP hidden units | Trainable parameters | Frozen head coefficients | Head FP32 MiB | Head BF16 MiB |
| --- | --- | --- | --- | --- | --- | --- |
| POD | 128 | 702 | 270,398 | 1,048,576 | 4 | 2 |
| DENSE | 4096 | 32 | 270,368 | 33,554,432 | 128 | 64 |

The trainable counts differ by 30 (0.011%). Head storage is the materialized matrix alone. Both arms use a shared 8,192-element bias, token embedding input, and feature standardization. POD uses an additional 4,096 × 128 frozen basis (2 MiB in FP32). Equal trainable size holds the fitting budget in parameters fixed while changing the MLP bottleneck width. The comparison concerns this architecture and these fits.

For this two-layer residual MLP with a 128-channel token input, the parameter count is P(d,w) = (2d + 129)w + d for state width d and hidden width w. At a common hidden width of 702, the formula gives 5,845,438 dense and 270,398 POD trainable parameters (21.62× as many for dense). This is an architectural parameter calculation. The online comparisons use the fitted widths in the table.

### Online matched drafts

The online cohort uses the pinned suite's zero-based offsets 68–99 in each source, 32 GSM8K test questions and 32 HumanEval tasks from different source splits or benchmarks than the fit archive. All 64 unique IDs were evaluated in both arms at B=1 and B=4. We used the suite's raw prompt format, EOS stops, and a 32-new-token cap. The BF16 target supplies one greedy anchor per active row. An FP32 surrogate proposes four successive tokens, and one five-position target call checks the anchor and draft chain. The matching prefix is committed. Subsequent calls mask rejected KV slots and assign logical position IDs to the new tokens. Arm execution alternates by group.

Across the six arm-by-batch comparisons, 384/384 continuations reached the cap and 0 ended in EOS. EOS IDs were 151643, 151645. The full source file SHA-256 is `b4d83aaa80993971d9f25a45e934d21a44ac2b0375ad3e7350a814179ed53529`. The SHA-256 of the ordered 64-ID JSON array is `cff773780d9437628e8f6b2c16fa71bc898edc364200dfbd510fba5b68b36e0a`.

| B | State space | Verify calls | Active passes | Allocated passes | Matched drafts | Emitted tokens | Drafts / active pass | τ / active pass | Drafts / allocated pass | Nominal τ | Observed tokens / allocated pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | POD | 1746 | 1746 | 1746 | 302 | 2048 | 0.1730 | 1.1730 | 0.1730 | 1.1730 | 1.1730 |
| 1 | DENSE | 1794 | 1794 | 1794 | 254 | 2048 | 0.1416 | 1.1416 | 0.1416 | 1.1416 | 1.1416 |
| 4 | POD | 467 | 1731 | 1868 | 317 | 2048 | 0.1831 | 1.1831 | 0.1697 | 1.1697 | 1.0964 |
| 4 | DENSE | 478 | 1788 | 1912 | 260 | 2048 | 0.1454 | 1.1454 | 0.1360 | 1.1360 | 1.0711 |

Verify calls exclude prefill. Active passes count each unfinished row once per call. Allocated passes include all B lanes for every call, including completed rows held in the batch. Every active pass commits exactly one anchor plus its matched drafts, so τ equals one plus matched drafts per active pass under this denominator. The nominal B-normalized τ is 1 + M/(B×V), where M counts matched drafts and V counts verify calls. Observed committed tokens per allocated pass are U/(B×V), with U counting all emitted tokens after prefill.

| B | POD − dense drafts / active pass | Paired 95% bootstrap interval | GSM8K POD / dense | HumanEval POD / dense |
| --- | --- | --- | --- | --- |
| 1 | +0.0314 | [+0.0146, +0.0487] | 0.1278 / 0.0756 | 0.2220 / 0.2162 |
| 4 | +0.0377 | [+0.0183, +0.0588] | 0.1278 / 0.0836 | 0.2442 / 0.2147 |

The interval resamples paired prompts at B=1 and intact paired groups at B=4 within each source (10,000 draws).

### Native greedy agreement

| B | POD = HF | Dense = HF | POD = dense | Both equal HF | POD / dense drafts on both-equal subset |
| --- | --- | --- | --- | --- | --- |
| 1 | 56/64 | 52/64 | 57/64 | 51/64 | 0.1895 / 0.1558 |
| 4 | 55/64 | 56/64 | 58/64 | 53/64 | 0.1902 / 0.1553 |

Native BF16 Hugging Face outputs agreed between B=1 and B=4 on 51/64 prompts. The online rates measure commits under the packed verifier. The outputs quantify this implementation’s limit for native greedy parity. The native comparison changes query shape, cache layout and masking. The aggregate traces leave the source of its divergences unresolved. Full token IDs are in the raw run. The summary JSON records each first divergent position. The both-equal subset is a post hoc descriptive check.

### A40 shortlist readout latency

| B | Head precision | POD median µs | Dense median µs | Dense / POD |
| --- | --- | --- | --- | --- |
| 1 | float32 | 17.41 | 201.32 | 11.56× |
| 1 | bfloat16 | 14.89 | 105.35 | 7.08× |
| 4 | float32 | 14.53 | 233.22 | 16.06× |
| 4 | bfloat16 | 14.95 | 108.52 | 7.26× |

A CUDA event times 100 bias-inclusive linear applications per block on the actual 8,192-row head weights and synthetic resident inputs. Each median uses 24 blocks per arm with alternating order after 100 untimed calls. FP32 is the online readout precision. BF16 is a separate readout timing. The timer excludes proposal dynamics, argmax, full target projection and KV updates. End-to-end decoding latency would require timing the whole path.

### CPU fitting and margin calibration

| State space | Optimizer s | Calibration median ms | Margin threshold | Held-out problem coverage |
| --- | --- | --- | --- | --- |
| POD | 1.028 | 4.395 | 36.689 | 47/48 |
| DENSE | 2.465 | 67.680 | 36.801 | 45/48 |

The six-thread CPU preparation measured 2.788 s, including shared feature standardization, PCA, encoding, serialization and head materialization. The optimizer timer starts after preparation. The shared frozen full-head reference for 96 archive problems took 1.950 s, including loading/promoting the weights, scoring four states per problem, and taking the top two. Each arm's post-fit time is the median of 12 warmed, interleaved CPU evaluations. It covers teacher-forced rollout on 48 calibration problems, shortlist scoring and the 47th order statistic of the maximum positive margin erosion divided by two per problem. The signed reference margin compares the proposed winner with its strongest rival over the full vocabulary. Coverage uses 48 further archive problems. This scalar calibration is auxiliary to the production certificate and the online chain run.

### Archived first-anchor fit sensitivity

| Updates | Fit seed | POD drafts / anchor | Dense drafts / anchor |
| --- | --- | --- | --- |
| 350 | 90147 | 0.4844 | 0.0938 |
| 350 | 90148 | 0.4688 | 0.0156 |
| 350 | 90149 | 0.5000 | 0.4219 |
| 1400 | 90147 | 0.5625 | 0.3594 |
| 1400 | 90148 | 0.5156 | 0.2188 |
| 1400 | 90149 | 0.6250 | 0.2344 |

Each row replays the first four-step chain on the same 64 archive sequences excluded from fitting (48 calibration-split and 16 test-split). Results agree across B=1 and B=4 in this replay. These are first-anchor counts from a separate archive and the six fits share the same replay sample.

The 533,765-transition production fit used extra shards that retain only reduced coordinates. Equal access to exact states limits the matched comparison to the shared archive. The short-chain test measures representation in this controlled architecture. Full-scale retraining and the production adaptive tree require their own comparison.

The run and first-divergence receipts are in the [raw paired result](../final-dense/online.json) and [verification summary](../final-dense/summary.json). The [fit](../final-dense/paired.json), [calibration](../final-dense/calibration.json), and [sensitivity fits](../final-dense/sensitivity/) contain per-prompt and timing data.

## Coverage of the deployed model-specific certificates

Each row refers to the archived estimator used by the corresponding 16/28-policy timing run. Each model uses 128 fit problems, 48 calibration problems, 48 held-out problems and nominal 90% problem-level coverage. Supported aligned positions share problems and are dependent.

| Target | Problems fully covered | Aligned positions covered | Strict approvals | BF16 disagreements at approvals | Approvals reachable by strict chaining |
|---|---:|---:|---:|---:|---:|
| [Qwen3-8B](tree_certificate_routing/tree_certificate_summary.json) | 47/48 | 287/288 | 4 | 0 | 2 |
| [Llama-3.1-8B](tree_certificate_llama/tree_certificate_summary.json) | 45/48 | 280/283 | 7 | 0 | 1 |
| [Qwen3-14B](tree_certificate_q14_scaled_transfer/tree_certificate_summary.json) | 37/48 | 276/288 | 10 | 0 | 7 |

The formal guarantee assumes exchangeability for a fixed aligned-path protocol. The Qwen3-14B empirical coverage of 37/48 (77.1%) illustrates the uncertainty in transferring a small calibration study. The strict approval column counts individual aligned positions. The reachable column additionally requires every preceding edge to survive a strict chain. Pruning at a high error-to-margin ratio is an empirical scheduling rule and retained paths are always target-verified.

## Downstream quality of the frozen Qwen3-8B target

| Policy | Dataset | Native | ROM-Spec | Δ pp [conservative 95% interval] | Gains / losses | Token-identical |
|---|---|---:|---:|---:|---:|---:|
| Fixed 28-query cap | gsm8k | 1199/1319 (90.90%) | 1210/1319 (91.74%) | +0.83 [-0.65, +2.31] | 23 / 12 | 588/1319 |
| Fixed 28-query cap | humaneval | 140/164 (85.37%) | 140/164 (85.37%) | +0.00 [-2.64, +2.64] | 0 / 0 | 138/164 |
| Dynamic cap and CUDA graph | gsm8k | 1199/1319 (90.90%) | 1206/1319 (91.43%) | +0.53 [-0.97, +2.02] | 21 / 14 | 585/1319 |
| Dynamic cap and CUDA graph | humaneval | 140/164 (85.37%) | 140/164 (85.37%) | +0.00 [-3.82, +3.82] | 1 / 1 | 140/164 |

Each pass/fail pair belongs to one official problem. Under independent problem sampling, each discordance direction has a binomial marginal. We combine two exact 97.5% Clopper–Pearson intervals for the gain and loss probabilities with a union bound and subtract their endpoints. These conservative intervals quantify generalization uncertainty even with zero observed discordances. Scores on the finite benchmarks are exact under the stated evaluator. No prospective noninferiority margin was specified.

[Quality counts and interval endpoints](final_quality.csv) · [Full scoring protocol and prediction hashes](../refined-quality/qwen8b-dynamic-graph/scores.json)

## Figures

![Matched-parameter drafter comparison](final_dense_ablation.svg)

[Matched-parameter drafter comparison, PNG](final_dense_ablation.png)

![Speedup with a common verification loop](final_graph_matrix.svg)

[Speedup with a common verification loop, PNG](final_graph_matrix.png)

![Speedup using the public Hugging Face generation loop](final_public_hf.svg)

[Speedup using the public Hugging Face generation loop, PNG](final_public_hf.png)

![Differences in full-task outcomes](final_quality_change.svg)

[Differences in full-task outcomes, PNG](final_quality_change.png)

![Historical per-sequence accounting](final_sequence_acceptance.svg)

[Historical per-sequence accounting, PNG](final_sequence_acceptance.png)

![Physical-width and acceptance comparison](final_tree_ablation.svg)

[Physical-width and acceptance comparison, PNG](final_tree_ablation.png)

## Reproduction

The raw records linked from each table include prompt IDs or their manifests. The acceptance audit starts from unprofiled paired runs. The quality audit uses sealed full-test outputs. The two baseline matrices use different generation loops and explicit cache protocols. Speedups are paired within a matrix. Ratios across matrices or across historical configurations do not give a controlled estimate of any component. See the source and figure manifest for executable files and evidence hashes.

From the project root, the following commands rebuild the combined baseline tables, acceptance and quality tables, and the final evidence index from sealed data.

```sh
source runtime/env.sh
.venv/bin/python -m benchmarks.final_accounting
.venv/bin/python -m benchmarks.final_graph_report --expanded
.venv/bin/python -m benchmarks.final_public_hf_report
.venv/bin/python -m benchmarks.final_tree_table
.venv/bin/python -m benchmarks.final_tree_text
.venv/bin/python -m benchmarks.final_matrix_text
.venv/bin/python -m benchmarks.final_consolidate
```

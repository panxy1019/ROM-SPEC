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

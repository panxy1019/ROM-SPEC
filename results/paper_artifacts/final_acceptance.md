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

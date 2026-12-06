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

![Qwen3-8B matched representation comparison](final_dense_ablation.png)

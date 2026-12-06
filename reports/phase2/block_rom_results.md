# Block-ROM results

No candidate met the Phase II G1 development gate. All three A40 screens used the Qwen3-8B BF16 development panel with 64 paired prompts, an 8,192-token shortlist and one known target anchor. The prefix counts consecutive correct unknown proposals. Timing covers standalone draft generation and the input projection. [Detailed results](../../phase2/block_results.md) · [Frozen protocol, source and commands](../../phase2/block_protocol.md)

| Comparison | Mean prefix, candidate / control | Paired difference and 95% CI, tokens | Draft latency reduction at batch 1 / 8 |
|---|---:|---:|---:|
| K=4 cold B1 vs matched B0, rank 128, 24k windows | 0.1094 / 0.2578 | −0.1484 [−0.2500, −0.0625] | 63.5% / 71.8% |
| K=4 warm B1-token vs warm B0, rank 128, 120k windows | 0.7891 / 0.8438 | −0.0547 [−0.1406, +0.0313] | 50.8% / 48.5% |
| K=4 warm B1-token vs frozen Phase I B0, same screen | 0.7891 / 0.8750 | −0.0859 [−0.1641, −0.0234] | 47.6% / 46.5% |
| K=2 cold B1 vs matched B0, tied rank 128 and 120k windows | 0.3203 / 0.5469 | −0.2266 [−0.3125, −0.1328] | 40.1% / 50.7% |
| K=2 warm B1 vs warm B0, same screen | 0.6016 / 0.6016 | 0.0000 [0, 0] | 7.8% / 7.5% |
| K=2 warm B1 vs frozen Phase I B0, same screen | 0.6016 / 0.6016 | 0.0000 [0, 0] | 8.5% / 6.8% |

At K=4 the faster shared-first-step candidate missed the −0.10-token lower bound. At K=2 both warm projected variants matched the recurrent controls for every prompt at both anchors. The fastest saved less than 20% of draft time. The genuine two-position cold parallel model cleared the latency threshold and lost correct-prefix length. No arm met the 10% prefix-gain route. These are development comparisons conditional on one fitting seed. Live Block-ROM acceptance, target-round cost and serving goodput were outside the executed screens. [All three raw-derived results and confidence intervals](../../results/raw/P2-block-horizon-report-001/tables.md)

## Horizon and vocabulary controls

The K=2 run completed in 138 seconds on A40. It retained the second K=4 screen's exact 120,000 window IDs and 332,800 draw exposures. Refit cold B1 gained +0.0625 token [0, +0.1328] over its clipped K=4 predictions. Cold ordinary B5 gained +0.1094 [+0.0391, +0.1797]. At K=2 cold B1 versus cold B5 was −0.0156 [−0.0859, +0.0547]. Warm B1 versus warm B5 was +0.0156 [0, +0.0391]. The warm latent loss changed the K=2 prefix by 0.0000 [0, 0] compared with the matched token-only arm. At K=4 it changed the prefix by −0.0078 [−0.0469, +0.0234]. [Matched sampling](../../results/raw/P2-block-horizon-cpu-001/sample_check.json) · [Horizon and ordinary-MTP paired results](../../results/raw/P2-block-horizon-report-001/block_report.json)

B5 uses a shared trunk, separate horizon representations and a learned rank-14 vocabulary factorization trained with token cross-entropy. Deployment packs the factors into one BF16 8,192-by-128 matrix. Cold B1 and B5 each apply the same-size projection to both positions. Their separately instrumented head and argmax stages took 101.5/101.2 and 104.9/100.6 µs at batch 1/8, with 14/15 actual launch calls for the whole drafter in each arm. Warm B5 uses the same frozen first-token projection as warm B1 and a learned head for its single remaining proposal. All warm K=2 arms use two sequential single-position head calls. This controls the vocabulary operation shape within this low-rank comparator. Published MTP also includes designs with independent horizon modules. [Readout implementation](../../phase2/block_model.py) · [CPU readout shape trace](../../results/raw/P2-block-horizon-cpu-001/panel_audit.json) · [MTP architecture](https://arxiv.org/html/2404.19737v1#S2)

## Prompt provenance and stopping

The Phase I selector reproduced the 64 prompt records byte for byte, including its duplicate exclusions. The 32 GSM8K rows follow the first 2,640 positions in the drafter-fit permutation and the 32 MBPP IDs precede the MBPP training range starting at 601. Each anchor contains 128 K=2 target labels. The shortlist covers 124 and 127 labels at offsets 0 and 12 respectively. Neither anchor has an EOS in the two unknown positions. [Prompt and label audit](../../results/raw/P2-block-horizon-cpu-001/panel_audit.json) · [GSM8K source](https://github.com/openai/grade-school-math) · [MBPP source](https://huggingface.co/datasets/google-research-datasets/mbpp)

The offline prefix ends at the first target mismatch. The known anchor is excluded. The opt-in adapter's chain includes that anchor and at most K unknowns. It shortens the live chain when the remaining output limit requires space for correction or bonus, and submits a fixed physical width of K+1 to the inherited target verifier. Target verification owns stopping and KV commit. The adapter passed CPU metadata checks. Every tested candidate fell short of the promotion gate, so no online Block run was launched. [Adapter implementation](../../phase2/block_serving.py) · [CPU verifier receipt](../../results/raw/P2-block-adapter-cpu-001/receipt.json)

## Source and run receipts

| Run | GPU wrapper time | Raw prompt and timing receipt | Protocol and source hashes |
|---|---:|---|---|
| K=4 first screen | 48 s | [summary.json](../../results/raw/P2-block-screen-001/summary.json) | [protocol.json](../../results/raw/P2-block-screen-001/protocol.json) |
| K=4 warm and rank screen | 208 s | [summary.json](../../results/raw/P2-block-screen-002/summary.json) | [protocol.json](../../results/raw/P2-block-screen-002/protocol.json) |
| K=2 matched horizon | 138 s | [summary.json](../../results/raw/P2-block-screen-k2-001/summary.json) | [protocol.json](../../results/raw/P2-block-screen-k2-001/protocol.json) |

The source audit rehashed the actual architecture, optimizer, dataset and metric files for all three runs. The first wrapper logged its registration commit. Three unused adapter files in its inventory arrived in a later commit before training and their hashes resolve separately. [Source commit and SHA-256 audit](../../results/raw/P2-block-horizon-report-001/source_receipt.json)

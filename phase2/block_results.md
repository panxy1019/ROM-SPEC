# Block-ROM development results

The first A40 screen measured a 63.5%/71.8% reduction in B1 standalone draft latency at batch 1/8 relative to the matched recurrent fit. The block also made fewer consecutive correct proposals. Its mean prefix was 0.1094 token compared with 0.2578 for the matched recurrent fit and 0.8750 for the frozen Phase I POD recurrent fit. The paired B1 difference against the matched recurrent fit was −0.1484 token, with 95% CI [−0.2500, −0.0625]. No block checkpoint cleared the integration screen. [Raw A40 run and prompt rows](../results/raw/P2-block-screen-001/summary.json) · [Recomputed tables](../results/raw/P2-block-report-001/block_report.json)

## First screen

Qwen3-8B BF16 evaluation used the same 64 prompt IDs at two offsets, one verified anchor and four unknown proposals. Each new model trained on the same 24,000 unique windows with 64,000 total draw exposures. Both offsets and all 8,192 shortlist entries were shared. A40 wrapper run time was 48 seconds. The intervals are paired across complete prompts, conditional on one fitting seed.

| Drafter | Trainable parameters | Mean prefix at 0 / 12 | Mean prefix | Draft latency B1 / B8, µs per batch | CUPTI kernels B1 / B8 |
|---|---:|---:|---:|---:|---:|
| B0 matched recurrent | 263,296 | 0.1250 / 0.3906 | 0.2578 | 966.8 / 1,304.5 | 57 / 50 |
| B1 parallel | 262,728 | 0.0000 / 0.2188 | 0.1094 | 353.3 / 367.6 | 14 / 15 |
| B2 latent mixer | 262,898 | 0.0000 / 0.2031 | 0.1016 | 576.3 / 632.5 | 22 / 26 |
| B3 parallel plus refine | 263,260 | 0.0156 / 0.2813 | 0.1484 | 660.5 / 681.9 | 26 / 28 |
| B4 sequential 2+2 | 263,150 | 0.0156 / 0.2813 | 0.1484 | 590.9 / 618.9 | 25 / 26 |
| B5 ordinary MTP | 262,578 | 0.0000 / 0.1875 | 0.0938 | 343.6 / 361.3 | 14 / 15 |
| B1-token | 262,728 | 0.0000 / 0.2188 | 0.1094 | 346.2 / 362.0 | 14 / 15 |
| B0 Phase I, frozen | 263,296 | 0.9844 / 0.7656 | 0.8750 | 1,241.9 / 1,287.4 | 57 / 50 |

Full projected vocabulary scoring yielded the same average prefix as the shared shortlist for each projected arm on both anchors. B1 and B1-token gave the same prefix for each prompt. B1-token minus budget-matched ordinary MTP was +0.0156 token with 95% CI [−0.0234, +0.0547]. B5 spent 124,672 of its 262,578 gradient parameters on an independent rank-14 vocabulary factorization. B1 improvement over MTP therefore remains unestablished. The tied longer prefixes of B3 and B4 came with extra head calls. B4's difference versus matched B0 was −0.1094 token, CI [−0.1953, −0.0313]. The historical recurrent fit had much higher first-step accuracy at offset 0. [Frozen data and protocol hashes](../results/raw/P2-block-screen-001/protocol.json) · [Full ablations and cost accounting](../results/raw/P2-block-report-001/block_report.json)

Timing used the fixed shortlist and included the BF16 drafter and FP32 input projection. The full projected vocabulary was evaluated for prefix quality. A CUDA-event pass measured transition and head segments independently. For B1 at batch 8 their medians were 243.6 and 111.2 µs, including event instrumentation overhead. The absolute kernel counts are from a separate CUPTI pass. Draft-only cost per estimated issued token is recomputed as batch draft time divided by batch size times one plus mean prefix. Online acceptance, committed round latency, and goodput are unmeasured for these candidates.

The adapter passed 490 CPU verifier-geometry queries, verified request ordering and checkpoint provenance, and rejects candidates missing the development gates. It inherits the SGLang v1 target verifier. No first-screen block checkpoint received a target verification run. [Adapter CPU receipt](../results/raw/P2-block-adapter-cpu-001/receipt.json) · [Checkpoint round trip](../results/raw/P2-block-adapter-cpu-001/checkpoint_round_trip.json)

## Second screen with a frozen first proposal

The second A40 screen used 120,000 matched window IDs, 332,800 exposures, 2,600 updates and batch 128 at each tested rank. The wrapper occupied the GPU for 208 seconds. At rank 128, all four warm arms used the same frozen Phase I first proposal. Its accuracy was 39.06% at both anchors for every warm arm. The warm parallel and warm ordinary MTP tails then made three unknown proposals in one head pass. The matched recurrent tail made them one at a time. [Raw second screen](../results/raw/P2-block-screen-002/summary.json) · [Recomputed tables for both screens](../results/raw/P2-block-report-002/tables.md)

| Rank | Drafter | Prefix at 0 / 12 | Mean prefix | Draft latency B1 / B8, µs per batch | Draft launches B1 / B8 |
|---:|---|---:|---:|---:|---:|
| 64 | B0 matched recurrent | 0.8125 / 0.4688 | 0.6406 | 952.1 / 1,251.4 | 57 / 50 |
| 64 | B1 parallel | 0.3281 / 0.2969 | 0.3125 | 334.0 / 344.9 | 15 / 15 |
| 64 | B4 2+2 | 0.1719 / 0.3594 | 0.2656 | 601.0 / 637.8 | 26 / 26 |
| 64 | B5 ordinary MTP | 0.0000 / 0.1719 | 0.0859 | 346.5 / 364.9 | 14 / 15 |
| 64 | B1-token | 0.3281 / 0.3750 | 0.3516 | 330.9 / 357.6 | 15 / 15 |
| 128 | B0 matched recurrent | 0.9531 / 0.6406 | 0.7969 | 1,237.5 / 1,199.3 | 57 / 50 |
| 128 | B1 parallel | 0.1250 / 0.4375 | 0.2813 | 325.8 / 348.5 | 14 / 15 |
| 128 | B4 2+2 | 0.2031 / 0.5000 | 0.3516 | 594.4 / 618.8 | 25 / 26 |
| 128 | B5 ordinary MTP | 0.0938 / 0.3750 | 0.2344 | 327.9 / 347.5 | 14 / 15 |
| 128 | B1-token | 0.1094 / 0.4375 | 0.2734 | 342.1 / 343.9 | 14 / 15 |
| 128 | B0 warm recurrent | 1.0000 / 0.6875 | 0.8438 | 1,252.7 / 1,242.7 | 58 / 51 |
| 128 | B1 warm parallel | 0.9063 / 0.6563 | 0.7813 | 616.0 / 645.3 | 28 / 28 |
| 128 | B5 warm ordinary MTP | 0.9531 / 0.5469 | 0.7500 | 648.0 / 674.9 | 28 / 28 |
| 128 | B1-token warm | 0.9063 / 0.6719 | 0.7891 | 616.1 / 640.1 | 28 / 28 |
| 128 | B0 Phase I, frozen | 0.9844 / 0.7656 | 0.8750 | 1,176.8 / 1,195.5 | 57 / 50 |

The highest-prefix parallel arm, B1-token-warm, took 50.8% and 48.5% less draft time at batches 1 and 8 than B0-warm. Its mean paired change was −0.0547 token, CI [−0.1406, +0.0313]. The comparison with the stronger Phase I checkpoint was −0.0859 token, CI [−0.1641, −0.0234]. B1-warm's differences were −0.0625 [−0.1563, +0.0313] and −0.0938 [−0.1719, −0.0234] against the same controls. The lower confidence bounds missed −0.10, so these runs establish neither development noninferiority nor the required quality gain. The cold rank-64 B1-token was −0.2891 [−0.4375, −0.1484] against its same-rank recurrent control. The archived tables retain the full projected vocabulary diagnostic for each projected arm. [Prompt pairs, stage times and launches](../results/raw/P2-block-report-002/block_report.json)

The shared first-token variant improved B1's prefix by +0.5000 token, CI [+0.3359, +0.6563], compared with the cold B1 in the same second run. It adds 263,296 frozen closure parameters and an extra projection/selection pass. Relative to the warm token-only version, B1's latent supervision contributed −0.0078 token, CI [−0.0469, +0.0234]. The warm token-only projected head compared with the budget-matched learned MTP head gained +0.0391 token, CI [−0.0547, +0.1406]. The cold rank-64 comparison of projected CE with B5 was +0.2656 token, CI [+0.1797, +0.3516], for a factored B5 vocabulary head of rank 8. That comparison suggests the projected head can help under this tight fitting budget. It does not establish a general projected-head advantage across shapes. The gradient budgets were 262,954 for B1-warm and 262,886 for B5-warm, with the same frozen closure. B5-warm's separate tail readout stored 4,227,072 BF16 weights/bias bytes including the shared first-step head, compared with 2,113,536 head bytes for the projected warm drafters. [Training support, parameter and storage ledger](../results/raw/P2-block-screen-002/summary.json)

Both K=4 screens condition their intervals on a single fitted seed and use development prompts. K=6 remains at the CPU architecture check stage. The K=2 A40 comparison follows below.

## Tied two-proposal A40 check

Rank 128 and the same 120,000 four-step legal window IDs were used to fit two-proposal models. All eight trained arms used 332,800 draw exposures in the exact order of the second K=4 screen. The GPU wrapper ran for 138 seconds. The archived rank-128 B0 checkpoint supplied the historical control and the frozen first proposal for all warm arms. [Raw K=2 training and scoring receipt](../results/raw/P2-block-screen-k2-001/summary.json) · [Exact window match](../results/raw/P2-block-horizon-cpu-001/sample_check.json) · [All recomputed tables](../results/raw/P2-block-horizon-report-001/tables.md)

| K=2 drafter | Mean correct prefix | Draft latency B1 / B8, µs per batch | Launch calls B1 / B8 |
|---|---:|---:|---:|
| B0 matched recurrent | 0.5469 | 555.2 / 704.5 | 31 / 28 |
| B1 cold parallel | 0.3203 | 332.6 / 347.4 | 14 / 15 |
| B5 cold ordinary MTP | 0.3359 | 340.3 / 345.5 | 14 / 15 |
| B1-token cold | 0.3281 | 331.2 / 346.6 | 14 / 15 |
| B0 warm recurrent | 0.6016 | 678.3 / 693.5 | 31 / 28 |
| B1 warm parallel | 0.6016 | 625.6 / 641.7 | 29 / 27 |
| B5 warm ordinary MTP | 0.5859 | 664.7 / 683.9 | 28 / 27 |
| B1-token warm | 0.6016 | 662.2 / 661.2 | 29 / 27 |
| B0 Phase I, frozen | 0.6016 | 683.6 / 688.4 | 31 / 28 |

The cold B1 cut draft time by 40.1% and 50.7% at batches 1 and 8 versus same-run B0 and lost 0.2266 correct-prefix token [−0.3125, −0.1328]. Comparing cold B1 directly with B5 gave −0.0156 token [−0.0859, +0.0547]. The separately instrumented head plus token selection stage took 101.5/101.2 µs for B1 and 104.9/100.6 µs for B5. Relative to their clipped K=4 fits using the same draw order, the cold B1 gained +0.0625 token [0, +0.1328] and cold B5 gained +0.1094 [+0.0391, +0.1797]. [Paired results and stage timing](../results/raw/P2-block-horizon-report-001/block_report.json)

Warm B1 and B1-token had the same prefix lengths as matched warm B0 and frozen Phase I B0 for all 64 prompts at both anchors. Warm B1's draft time fell 7.8%/7.5% versus warm B0 and 8.5%/6.8% versus frozen B0. Its extra latent loss changed the warm token-only result by 0.0000 [0, 0]. Warm B1 gained +0.0156 [0, +0.0391] versus warm B5. All reported intervals resample prompts and condition on one fitting seed. [Raw prompt and launch receipts](../results/raw/P2-block-screen-k2-001/summary.json)

B5 trains on token cross-entropy. Its shared trunk emits a separate representation for each unknown position and an independently learned rank-14 factorization maps each representation to the fixed shortlist. The deployed head is the product of the two learned matrices, cast to BF16. Cold B5 and cold B1 each run a single 8,192-by-128 vocabulary projection on two queries per request. Warm B5 uses the frozen projected head for the first unknown token and its own folded head for the second. All warm arms need two single-position head calls at K=2, so the comparison isolates the second proposal under that sequential dependency. The isolated timer includes the FP32 input projection, BF16 draft transition and vocabulary/argmax path. It excludes target scheduling and verification. [Head shapes and eval coverage](../results/raw/P2-block-horizon-cpu-001/panel_audit.json) · [Drafter implementation](block_model.py)

Offline scoring stops credit at the first disagreement with the archived target trajectory. The known target anchor contributes zero proposals. The prospective linear verifier consumes up to K candidate rows after the anchor, at a physical width of K+1 for one request. Token-conditioned tails use only their preceding predicted tokens. EOS and output caps are honored by the upstream verifier and scheduler. The opt-in adapter also reserves one new output slot for correction or bonus, so it proposes at most the remaining output budget minus one. CPU geometry and identity checks pass. Actual Block-ROM target acceptance, lifecycle, target round timing and goodput remain unmeasured. [Adapter and stopped-chain logic](block_serving.py) · [CPU verifier geometry](../results/raw/P2-block-adapter-cpu-001/receipt.json)

The K=4 cold candidates lose prefix quality and the best warm K=4 runs miss the paired lower bound. At K=2 the warm candidate meets the prefix tolerance but misses the 20% draft-latency threshold. The cold candidate clears the latency threshold but misses the prefix tolerance. No tested Block arm meets the alternative 10% prefix improvement requirement against the matched and historical recurrent controls. The Block result is therefore G1 unmet on this development cohort. Serving integration remains closed. [Frozen promotion conditions](block_protocol.md) · [Source and raw hash receipts](../results/raw/P2-block-horizon-report-001/source_receipt.json)

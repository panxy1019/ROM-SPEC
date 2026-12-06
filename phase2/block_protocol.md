# Block-ROM development protocol

Each arm starts from a final target hidden state after consuming \(u_t\) and its already verified next token \(u_{t+1}\). It proposes \(K\) unknown tokens \(u_{t+2}\) through \(u_{t+K+1}\). The state after consuming \(u_{t+j}\) supplies the coordinate target for proposal \(j\). A linear verifier would consume \(K+1\) slots including the anchor. Only consecutive correct proposals count toward the accepted prefix. Without EOS or a length cap, the target would issue one new correction or bonus after the accepted prefix.

The 8,192-token shortlist, 64-wide embedding table, nested POD basis and full-state replay come from Phase I. The primary labels are actual BF16 greedy target outputs from the 64 archived development prompts at offsets 0 and 12. The FP32 head re-score on the same BF16 states gives a separate label disagreement diagnostic. All arms use the same frozen POD frame and the same draw IDs per rank, depth, and seed.

For each training example, the model receives only the target-greedy anchor. Some archive rows contain the states of non-greedy tokens. Supervision stops at the first mismatch between the stored path and the target-greedy path. The complete four-step ledger has 533,765 draw IDs and 303,398 paths aligned at all four positions. Cross-entropy ignores labels outside the shortlist and evaluation counts those labels as misses. The latent loss can still use an aligned position outside the shortlist.

| Arm | Model and supervision |
|---|---|
| B0 | Recurrent ridge plus SwiGLU. At each step it consumes its prior argmax. Each loss requires all preceding consumed predictions to agree with the target |
| B1 | Parallel SwiGLU produces all \(K\) POD coordinates, followed by one batched frozen projected head |
| B2 | Learned horizon queries and a slot/channel MLP mix B1-style predictions before the batched projected head |
| B3 | A parallel coarse block and projected head produce token predictions. A residual refinement uses only embeddings of strictly earlier coarse tokens. Coarse and refine losses are averaged. Refine supervision requires the full earlier coarse prefix to match |
| B4 | Two half-blocks. The second uses the first block's final latent and its own predicted token embeddings. Second-block losses require an exactly matching first block |
| B5 | Ordinary parallel low-width multi-token predictor. An independent factored shortlist readout is trained with CE alone and packed at inference. Its output bottleneck and trunk fit the total parameter cap |
| B1-token | The architecture and budget of B1 with token CE alone |
| B0-phase1 | Frozen rank-128 Phase I POD checkpoint evaluated on the same free-draft BF16 protocol |

For projected arms with a latent objective, the loss combines weighted token CE and normalized latent MSE with coefficients 1 and 0.15. Horizon \(j\) has weight \(j^{-1/2}\). B3 proposes all refined tokens, even when the refine stage changes an earlier coarse prediction. The recorded prefix always stops at the first target mismatch. The budget matches the rank-specific recurrent parameter count, rounded to whole hidden units. Joint basis training is a separate Phase II experiment.

## Screening and measurement

The first run uses rank 128, \(K=4\), seed 98171, 24,000 unique window IDs, 500 updates and batch 128. Draws beyond the first 24,000 resample this same subset. A full projected head diagnostic shows the impact of shortlist restriction on the same models. B5 only has a trained shortlist head. The shortlist determines promotion.

Resample 64 complete prompts within mathematics and code for paired 95% intervals. Keep each prompt's two anchor observations together in the aggregate. Measure BF16 eager draft GPU time and wall time on A40, including the FP32 input projection. A separate pass measures CUDA-event stage timings with instrumentation and, if CUPTI registers activity, actual kernel launches. The stage timing groups the vocabulary matrix multiply, argmax and index lookup. The draft-only cost estimate divides by one plus mean free prefix on the archived panel.

Use a paired lower bound of at least −0.10 token and at least 20% draft latency reduction at both batch 1 and 8 for the latency route. The prefix route requires a mean prefix gain of 10% or more, lower bound above zero, and no more than 5% latency growth at both batch sizes. Compare against the matched B0 and the available historical control. A development screen qualifies a candidate for testing through the unchanged target verifier. Full claims also require the multi-seed matrix and actual verifier and serving measurements.

## Related primary work

- DFlash predicts a masked block from the known bonus token in one forward pass and injects fused multi-layer target features into every draft attention layer. B1 shares the parallel block and anchor convention. This screen evaluates a narrow final-state transition with explicit POD supervision. The official reference code and Qwen3-8B draft checkpoint use the MIT license. [DFlash architecture](https://arxiv.org/html/2602.06036v1#S4) · [repository license](https://github.com/z-lab/dflash/blob/main/LICENSE) · [Qwen3-8B draft checkpoint](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16)
- NarrowSpec shrinks DFlash and EAGLE-3 and folds the DFlash output adapter into the borrowed head at load. Low width and head folding overlap directly with the block design. The extra hypotheses here concern rank 64/128, explicit POD dynamics targets and the parameter-controlled B5 comparison. [NarrowSpec method and precision audit](https://arxiv.org/html/2611.23835v1#S2)
- PaPaSpec uses the verifier latents already available at each drafter layer to overlap drafting and verification. It loops layers to use spare computation time. B3 also spends a second step after parallel drafting, in this case on the draft's own top tokens before verification starts. [PaPaSpec method](https://arxiv.org/html/2611.37439v1#S3)
- Contextual Correction scores adjacent transitions between slots' top candidate sets and walks a prefix-first path. B3 also uses proposed tokens for correction, by updating POD coordinates from a cumulative prefix of the first-stage top tokens. [Contextual Correction method](https://arxiv.org/html/2610.12570v1#S4)

The screen uses independently implemented code. The other related drafter checkpoints' compatibility with the frozen A40 environment remains unverified.

## Reproduction

~~~bash
source reproduce/env.sh
CUDA_VISIBLE_DEVICES= "$python" -m phase2.block_checks --archive \
    --output results/raw/P2-block-cpu-001/receipt.json
~~~

Register the GPU screen in the shared dispatcher before running it.

~~~bash
bash reproduce/run.sh gpu P2-block-screen-001 -m phase2.block_train \
    --ranks 128 --horizons 4 --seeds 98171 --steps 500 --batch 128 \
    --window-limit 24000 --full-head --historical-control
~~~

The run's `protocol.json` stores data and source hashes. The summary retains raw draft token IDs, prompt-paired intervals, source and model hashes, the parameter ledger and timing samples. Each model checkpoint references its rank archive. Resume an interrupted model in a new registered job using the original options and `--resume-from` with the earlier output directory. Resume verifies the source, data, configuration and window order before restoring the optimizer.

## Target verifier qualification

The ROMBLOCK plugin takes a screen directory, an arm, rank, horizon and seed. It checks the promoted checkpoint, its projection archive and the frozen token table against their recorded hashes. The loader requires the available recurrent controls to pass their paired comparison before accepting a new contender. It builds a chain at physical width \(K+1\), can shorten the list of live proposals at the request output limit, and invokes the same SGLang v1 target verification, KV release and state commit methods as ROMNEXT. The CPU check covers registration, reordered requests, wrong state ownership, finite-output padding and candidate admission.

~~~bash
source reproduce/sglang-env.sh
CUDA_VISIBLE_DEVICES= "$python" -m phase2.block_serving_checks \
    --output results/raw/P2-block-adapter-cpu-001/receipt.json
~~~

A registered online qualification takes explicit selected screen parameters. For a rank-128, four-proposal B1 candidate that passes the screen the command is

~~~bash
bash reproduce/run.sh gpu P2-block-online-001 -m phase2.block_online \
    --screen results/raw/P2-block-screen-001 --arm B1 --rank 128 --horizon 4 --seed 98171
~~~

The qualifier runs the pinned native BF16 target and selected candidate serially on the same six archived requests. It audits the actual candidate's committed tokens, request-slot ownership, released KV slots and changing batch membership. A target token mismatch preserves the first divergence and blocks promotion for analysis. This is an eager correctness test. Graph shape qualification is a separate run using `--graph`.

## Stronger first-token control

The second screen uses 120,000 sampled window IDs, 2,600 updates, batch 128, and \(K=4\) at ranks 64 and 128. The unchanged targets and startup budget apply to B0, B1, B4, B5 and B1-token. At rank 128, four extra arms share the exact frozen Phase I first-proposal transition and projected head. The first proposal is still an unknown draft token. The warm stage is separate from the already selected target anchor.

B0-warm, B1-warm, B5-warm and B1-token-warm train the remaining three proposals from the warm stage's predicted coordinate and token. They share the same frozen 263,296-parameter first-step closure. Training the tail requires the first prediction to match the target. The recurrent tail also requires its own intermediate guesses to match wherever consumed. B1-warm uses a residual tail latent and the frozen projected head. B5-warm learns an independent tail head while keeping the same frozen projected head for the first proposal. Its additional inference head storage and the two head calls are recorded.

~~~bash
bash reproduce/run.sh gpu P2-block-screen-002 -m phase2.block_train \
    --ranks 64 128 --horizons 4 --seeds 98171 --steps 2600 --batch 128 \
    --window-limit 120000 --arms B0 B1 B4 B5 B1-token \
    --warm-arms B0-warm B1-warm B5-warm B1-token-warm \
    --full-head --historical-control
~~~

In the original screen's raw timing rows the convenience cost per output was divided by the token count per request. The report recomputes it using the aggregate batch token count. Both screens retain the original measured batch latency in microseconds.

## Tied K=2 horizon screen

Truncating archived K=4 outputs to their first two candidates locates the prefix loss. It leaves the original fit and draft timing intact. The comparison uses a freshly trained K=2 fit for the actual two-position shape. It reuses the K=4 rank-128 draw order exactly. The B1 and ordinary B5 cold heads predict and score both positions together. Their warm versions use a matched, frozen first proposal and one conditioned tail proposal. The recurrent controls share the same shortlist and keep both proposals sequential.

~~~bash
source reproduce/env.sh
CUDA_VISIBLE_DEVICES= "$python" -m phase2.block_checks \
    --match-screen results/raw/P2-block-screen-002 \
    --output results/raw/P2-block-horizon-cpu-001/sample_check.json

CUDA_VISIBLE_DEVICES= "$python" -m phase2.block_report \
    results/raw/P2-block-screen-002 --truncate-proposals 2 \
    --output results/raw/P2-block-horizon-cpu-001/receipt.json

bash reproduce/run.sh gpu P2-block-screen-k2-001 -m phase2.block_train \
    --ranks 128 --horizons 2 --window-horizon 4 --seeds 98171 \
    --steps 2600 --batch 128 --window-limit 120000 \
    --arms B0 B1 B5 B1-token --warm-arms B0-warm B1-warm B5-warm B1-token-warm \
    --historical-control --full-head --timing-batches 1 8
~~~

Only registered A40 jobs may run. A screen can record the single-seed result against the development margin. Online qualification uses at least three matched seeds and the frozen checkpoint gate.

The prompt and preverification readout shape audit replays the Phase I selector on CPU and verifies the actual tensor dimensions at batch 1 and 8.

~~~bash
source reproduce/env.sh
CUDA_VISIBLE_DEVICES= "$python" -m phase2.block_checks --panel-head \
    --output results/raw/P2-block-horizon-cpu-001/panel_audit.json
~~~

Rebuild the combined tables from the three completed runs.

~~~bash
source reproduce/env.sh
CUDA_VISIBLE_DEVICES= "$python" -m phase2.block_report \
    results/raw/P2-block-screen-001 results/raw/P2-block-screen-002 \
    results/raw/P2-block-screen-k2-001 --truncate-proposals 2 \
    --window-reference results/raw/P2-block-screen-002 \
    --output results/raw/P2-block-horizon-report-001/block_report.json \
    --markdown results/raw/P2-block-horizon-report-001/tables.md
~~~

The report tests that the tied fits have identical draw-order hashes and compatible target prefixes before computing the paired horizon comparison. The frozen recurrent control must reproduce the exact first two proposals. The clipped-prefix analysis retains the parent timing as context, and only the actual K=2 fit supplies K=2 timing and promotion data.

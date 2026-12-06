# Phase II joint representation and dynamics

The frozen development panel has 32 GSM8K and 32 MBPP prompts. Reuse the Phase I +0 and +12 anchors and their six prediction positions. The +1 and +13 analyses retain the same prompts, use the available immediate predecessor, and cover five prediction positions. Compare each supplemental anchor separately. The existing +0 and +12 archives begin at the anchor and have no preceding hidden row.

## Inputs and reference

- Use the 31,845 original fit states and four BF16 replay shards with 130,288, 130,136, 131,377, and 130,855 rows. The joint bank has 554,501 states of width 4,096, 5,184 contiguous trajectories, and 533,765 four-step legal starts. Check the replay and Phase I window ledger hashes before selecting starts. The frozen window SHA-256 is 4ab5f8581ed7ec44ffbdb68254c74c132a6786b273ca18b28d6c1a31d984ba3e.
- Recorded training continuations mix greedy and teacher-forced input. Of 549,317 consecutive transitions within trajectories, 451,269 consume the previous archived winner. Train on the actual consumed inputs and score against the target winner on each corresponding prefix. Target winner means the archived BF16 output for training. The full replay receipts verify every archived winner and projected hidden row against its source.
- Preserve the frozen 8,192-token shortlist, 64-dimensional token lookup and target head. Use FP32 for the mechanism fits and scoring on final-normalized archived BF16 states. O1 also measures the full projected target vocabulary when requested. The signed margin decomposition uses the same archived FP32 winner and runner-up. It uses full-head rows even when either ID is outside the shortlist. The KL diagnostic compares distributions renormalized to the shortlist.
- O1, O2 and O3 use the archived same-prefix FP32 winner. O3 reads archived consumed tokens by definition. O4 returns the number of consecutive correct subsequent predictions after one target-provided token. It feeds predictions back only while the BF16 trajectory agrees, and stops at a mismatch or EOS. The separately recorded FP32 feedback probe is right-censored when a matching prediction would leave the archived path. Its raw prefix length is the number of matches observed before censoring. At legacy anchors there are two interior BF16/FP32 route differences at +0 and one at +12.
- On these windows, compare O4 through the first failure. Retain its per-depth probability of surviving and its mean correct prefix. Retain the paired per-prompt raw results for every diagnostic. Bootstrap 10,000 paired prompt resamples stratified by task within each anchor, conditional on the fitted seeds. A one-seed screen measures development uncertainty conditional on that fit.

## Model comparisons

| Arm | Coordinates | Transition | Main comparison |
|---|---|---|---|
| M0 | Archived Phase I POD | Archived ridge and SwiGLU | Historical source |
| M1 | Archived Phase I learned encoder and decoder | Archived ridge and SwiGLU | Reproduce the projection versus rollout gap |
| M2 | Frozen POD at rank 128 | Matched ridge and SwiGLU with the new objective | Isolate the objective under fixed coordinates |
| M3 | Tied joint coordinates from POD at rank 128 | Matched ridge and SwiGLU | Compare M2 against end-to-end learning |
| M4 | Tied joint coordinates from the learned map at rank 128 | Matched ridge and SwiGLU | Compare learned versus POD initialization |
| M5 | Frozen POD at rank 128 | SwiGLU without a ridge term | Same inputs, output head and trainable closure count as M2 |
| M5J | Tied joint coordinates from POD at rank 128 | SwiGLU without a ridge term | Same trainable count and head construction as M3 |
| M7 | Tied joint coordinates from POD at rank 128 | Matched ridge and width-adjusted SwiGLU with previous-state input | Compare against M3 with 32 added history coordinates |
| M7R96 | Tied joint coordinates from POD at rank 96 | Matched ridge and width-adjusted SwiGLU with previous-state input | Compare against M3 at 128 online state scalars |

M0 also records the archived pure-closure and output-metric controls. The frozen ridge fit in each new comparison uses only the deduplicated transitions in the shared sampled windows. Its parameters and setup time are recorded separately from closure parameters and fit time. The Phase I basis initialization was fitted on the full training bank. M4 starts at the closest rank-128 orthogonal projector to the Phase I oblique map in Frobenius norm, computed in the encoder/decoder span. Its initial shortlist O1 is recorded to measure the effect of the tie constraint.

For a tied basis U and fixed per-coordinate scale S, encode with U/S and reconstruct with U·S. The projected head is the frozen target head multiplied by the scaled decoder. Joint models project the basis gradient to the tangent space and retract after each optimizer update with sign-preserving QR. Inference can precompute the projected affine readout. Evaluation records the Gram error, encoder condition and per-coordinate calibration RMS.

History uses 32 leading latent coordinates from the previous same-trajectory state with a presence flag. There are 528,581 legal windows with a preceding archive row. Teacher resets use the corresponding observed predecessor. Multistep rollout carries the previous state from its own predicted path. The first step receives an unavailable history flag at +0 and +12. Online branch-local state and commit/rollback are still required for any serving qualification.

## Budget and losses

The focused screen uses 16,384 distinct starts, batch 128, 500 updates, and seed 98171 for model initialization. A CPU generator with data seed 338202 permutes the common legal starts. Each arm sees the same complete selected pass before sampling with replacement. The runner saves the selected IDs, full ordered draws, hashes, counts and exposure totals. Full-bank confirmation uses all 533,765 starts and three seeds with 2,600 updates at batch 224. The Phase I rank-128 source receipt gives 2,600 for this dynamics comparison. The 5,200-update budget in the Phase II plan refers to the separate Phase I external Dense control.

Loss components are normalized observation CE (0.25), one-step latent MSE (0.15), rollout CE (1.0), rollout latent MSE (0.15), and reconstructive MSE (0.05). CE is divided by ln(8192). Start and end raw normalized components, gradient norms, and shortlist label coverage are recorded. Later positions use weights proportional to 1/sqrt(k). Latent regression targets are detached. Setup computes a common centered-state variance denominator from the first 4,096 selected draws. The fixed coordinate scale normalizes the latent regression space. Future teacher inputs enter the explicit one-step reset and actual on-trajectory conditioning only. No divergent path uses a label from the original path.

The shortlist CE denominator counts covered labels and their depth weights. Target labels outside the shortlist remain in reconstruction, latent losses, coverage and correctness denominators. The initial screen uses CE with genuine greedy labels. Every arm uses the same frozen input lookup. The nominal closure budget is 263,296 trainable parameters. Same-rank history width reduces closure size by 428 parameters and adds 32 state scalars plus a presence flag. The runner reports total trainable parameters, ridge parameters, embedding elements, projected-head size and peak CUDA allocations for individual fits.

Use +0 and +12 O4 for promotion. A screen candidate should exceed the stronger matched low-dimensional baselines by at least 10% at both anchors and maintain a useful paired interval before spending a three-seed full-bank slot. Actual target-verified O5 acceptance and runtime cost are required for serving qualification. The independent free-head arm M6 and live history state management are follow-ons if the focused results support them.

## Reproduction

```bash
cd /data/panxy/rom-spec/research/icml_phase2
source reproduce/env.sh
"$python" -m phase2.dynamics reproduce --device cpu \
    --out results/raw/P2-M1-phase1-reproduction-001 --full-vocab
bash reproduce/run.sh gpu P2-M1-joint-screen-001 -m phase2.dynamics train \
    --device cuda:0 --seeds 98171 --windows 16384 --updates 500 --batch 128 \
    --arms M2 M3 M4 M5 M7 --full-vocab
```

Each fresh dynamics-fit result directory holds hashes, the exact draw order for training, checkpoints, loss progress, summary JSON, and the per-position Parquet. Source hashes and the Phase I comparison are validated at launch. Separate per-position fields preserve shortlisted labels, target margin and quartile, token frequency from the training ledger in training runs, context length, task domain, and EOS. A failed arm keeps its error, partial progress and available artifacts while other arms continue.

## Second screen after the cold-fit result

All six complete cold fits in `P2-M1-joint-screen-001` are retained. On seed 98171, the best cold +0 O4 was 0.344 (M5J) and the best cold +12 O4 was 0.688 (M7). The returned legacy M0 reference was 1.375 and 0.859 at the same two anchors. M3 improved O1 from 29.95% to 42.45% at +0 and from 42.45% to 54.17% at +12 against M2. Its O4 values were 0.203 and 0.656, respectively. The +1 history-presence comparison M7 versus M3 was +0.156 tokens [−0.031, +0.375], and the +13 difference was 0.000 [−0.078, +0.063].

Use 131,072 genuine starts, 2,048 updates, batch 128, the same horizon and one seed for a bounded second screen. Every arm sees the same 262,144 ordered exposures. The selected prefix of 16,384 draws aligns with the first cold-fit pool. Warm arms start from the identical fully trained M0 basis, affine and closure, and each warm arm must reproduce every saved Phase I O3 development prefix count at both legacy anchors before continuation. All arms reset their AdamW state. The continued-training controls and warm candidates have the same additional data and optimizer budget.

| Arm | Initialization and profile | Direct comparison |
|---|---|---|
| M3 | Fresh closure, POD-initialized trainable tied coordinates, balanced loss | First M3 against the larger exposure budget |
| M2L | Warm fixed POD, historical per-depth CE and 0.15 latent weighting | Strong continued-training reference |
| M2W | Warm fixed POD, balanced objective | M2L for the balanced objective |
| M3W | Warm trainable tied POD, balanced objective | M2W for joint coordinates and M3 for shared exposure with a different closure starting point |
| M2P | Warm fixed POD, rollout-weighted objective | M2W and M2L for the objective |
| M3P | Warm trainable tied POD, rollout-weighted objective | M3W for the objective and M2P for joint coordinates |
| M6P | Warm fixed POD, rollout-weighted objective and free shortlist head correction | M3P for comparable trainable and exact projected-head scoring size |
| H0P | Warm fixed POD, rollout-weighted, current-state residual | M2P for the effect of additional feature-conditioned capacity |
| H1P | Warm fixed POD, rollout-weighted, previous-state residual | H0P for previous state under identical closure and input availability |

Rollout-weighted means observation CE weight 0.0625, rollout CE weight 1, each latent term weight 0.15 / ln(8192), and reconstruction weight 0.05. This brings the rollout CE-to-latent ratio to its Phase I value. The original scale and per-depth averaging are retained in M2L. Compare matched objective profiles under the same weights before interpreting an advantage.

M6P learns an unrestricted rank-63 product in shortlist logit space, initially zero. The correction adds 524,160 trainable parameters alongside the 263,296-weight closure, compared with 524,288 basis parameters alongside the same closure in M3P. Fold it into the deployed 8,192×128 head once. For the full-vocabulary diagnostic, rows outside the frozen shortlist use the unmodified projected target head. The signed O0 winner/runner-up margin is decomposed into projection, dynamics and head-adjustment terms.

The two history arms use identical 33→16→128 bias-free residual adapters and 265,872 trainable closure parameters. Both adapters start at zero and apply the same predecessor availability mask, so H0P receives the current 32 coordinates only when H1P has an available predecessor. H1P requires an extra 32 persisted state scalars. H0P shares the additional arithmetic but reads the current state. For same-state-budget continuation, a GRUCell with rank 96 plus 32 memory scalars would process the 96 current coordinates and 64 token features, with base closure width reduced to cover the GRU trainable count. Use a current-only control with the same latent budget to interpret a gain. Request a GRU screen if the matched genuine-history comparison indicates useful previous-state information.

```bash
bash reproduce/run.sh gpu P2-M1-joint-followup-001 -m phase2.dynamics train \
    --device cuda:0 --seeds 98171 --windows 131072 --updates 2048 --batch 128 \
    --arms M2L M2W M3 M3W M2P M3P M6P H0P H1P --full-vocab
```

## Conditional archived-neighbor diagnostic

Use the fixed seed 72231. Select 16,384 reference starts and 2,048 query starts with an observed predecessor, and split by archived trajectory. Match the actual next consumed token exactly. Keep queries with at least eight reference neighbors, then compare picking the closest current normalized state with reranking those eight by current distance squared plus 0.25 times preceding-state distance squared. The preceding distance uses 32 coordinates. Record successor latent and frozen projected-logit RMSE and paired 95% intervals resampled by query trajectory.

There were 1,352 matchable queries from 741 trajectories. The preceding-state rerank changed the neighbor in 551 POD and 554 learned-map queries. It changed downstream projected-logit RMSE by +0.002 [−0.060, +0.063] with POD and +0.081 [+0.019, +0.140] with the learned map. This measures the particular distance rule on the training archive. Learned history is tested independently by H1P against H0P.

```bash
source reproduce/env.sh
"$python" -m phase2.dynamics_neighbor_probe --out results/raw/P2-M1-history-dispersion-001
```

## Matched targeted exposure test

The larger uniform pool includes 462 distinct four-step greedy windows at the recorded trajectory start and 659 at offset +12. All four consumed tokens in a selected window must match the corresponding BF16 target winners. There are 1,831 and 2,711 such legal starts in the full bank. The reweighted exposure addresses early rollout distribution, using exact observed target paths.

Compare two 2,048-update, batch-128 M3P warm fits with the same frozen M0 checkpoint, projection, frozen lookup, objective and 131,072 unique starts. The uniform control reuses the prior ordered starts exactly. Both arms keep the entire first pass. Of the 131,072 repeated draws, retain 114,688 uniform repeats at identical positions and replace 8,192 positions per targeted offset with seed 810213. This produces 9,095 and 9,396 target-confirmed exposures at offsets 0 and 12, compared with 951 and 1,291 in the uniform arm. Both retain 262,144 total exposures. The exclusion audit recovered zero development IDs or normalized prompt overlaps. Archive offsets approximate generation anchor timing. They are training-trajectory positions.

The repeat scheduler and both fit/report paths passed CPU checks. The primary estimand is the paired difference in O4 prefix versus the uniform M3P control. Report also against exact M0 and equal-update M2L/P on the frozen +0 and +12 development anchors. Require the new uniform control to recover each prior primary-anchor prefix vector. Retain raw outputs if the control differs. The same 10% two-anchor mechanism gate applies for promotion. The estimated real A40 lock is 1.5–3 minutes after GPU admission.

```bash
source reproduce/env.sh
"$python" -m phase2.dynamics_stratified --audit-only \
    --out results/raw/P2-M1-targeted-replay-audit-002
bash reproduce/run.sh gpu P2-M1-targeted-replay-001 -m phase2.dynamics_stratified
```

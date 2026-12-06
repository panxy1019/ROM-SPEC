# Joint dynamics results

The six-arm cold screen and the nine-arm larger-budget screen completed on one A40. In those two screens, the strongest new +0 O4 prefix was 1.141 tokens (M3P and H1P), versus 1.375 from Phase I POD-ROM M0. At +12, H1P reached 0.906, equal to the continued fixed-basis control. No new arm reached the preregistered 10% relative gain at both anchors even at the point-estimate level. G1 remains unmet.

Targeted replay later raised the prefix over the matched uniform fit by +15.1% at +0 and +10.7% at +12. Both conditional intervals included zero. The strongest-control comparisons still fell short of the two-anchor criterion.

Both screens reused the frozen 64-prompt panel, seed 98171 for initialization, and data seed 338202. The cold matrix sampled 16,384 distinct starts over 500 updates × 128. The second matrix sampled 131,072 starts over 2,048 updates × 128. Its first 16,384 selected starts exactly match the cold subset and each arm used the same ordered 262,144 exposures. Phase I fitted across 533,765 legal starts, 2,600 updates × 224 per dynamics seed, and three independent seeds. On the same fit seed, the frozen M0 benchmark scores 1.375 / 0.859 at +0 / +12. Its three-seed mean is 1.177 / 0.813.

| Run | Updates × batch per new arm | Distinct / exposures | A40 lock seconds | Fit seconds summed across new arms |
|---|---:|---:|---:|---:|
| cold | 500 × 128 | 16,384 / 64,000 | 79 | 24.47 |
| warm | 2,048 × 128 | 131,072 / 262,144 | 206 | 150.52 |

| Arm | Rank | Closure trainable | Basis / head trainable | Total trainable | Online state scalars | +0 / +12 O1 | +0 / +12 O4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold M2 | 128 | 263,296 | 0 / 0 | 263,296 | 128 | 29.95% / 42.45% | 0.172 / 0.484 |
| cold M3 | 128 | 263,296 | 524,288 / 0 | 787,584 | 128 | 42.45% / 54.17% | 0.203 / 0.656 |
| cold M4 | 128 | 263,296 | 524,288 / 0 | 787,584 | 128 | 52.60% / 59.90% | 0.094 / 0.641 |
| cold M5 | 128 | 263,296 | 0 / 0 | 263,296 | 128 | 29.95% / 42.45% | 0.250 / 0.344 |
| cold M5J | 128 | 263,296 | 524,288 / 0 | 787,584 | 128 | 45.57% / 57.03% | 0.344 / 0.406 |
| cold M7 | 128 | 262,868 | 524,288 / 0 | 787,156 | 160 | 42.19% / 54.17% | 0.109 / 0.688 |
| warm M2L | 128 | 263,296 | 0 / 0 | 263,296 | 128 | 29.95% / 42.45% | 1.078 / 0.906 |
| warm M2W | 128 | 263,296 | 0 / 0 | 263,296 | 128 | 29.95% / 42.45% | 0.656 / 0.766 |
| warm M3 | 128 | 263,296 | 524,288 / 0 | 787,584 | 128 | 50.52% / 60.68% | 0.906 / 0.859 |
| warm M3W | 128 | 263,296 | 524,288 / 0 | 787,584 | 128 | 50.52% / 59.11% | 1.000 / 0.859 |
| warm M2P | 128 | 263,296 | 0 / 0 | 263,296 | 128 | 29.95% / 42.45% | 1.078 / 0.906 |
| warm M3P | 128 | 263,296 | 524,288 / 0 | 787,584 | 128 | 45.83% / 54.69% | 1.141 / 0.875 |
| warm M6P | 128 | 263,296 | 0 / 524,160 | 787,456 | 128 | 45.57% / 51.04% | 1.062 / 0.797 |
| warm H0P | 128 | 265,872 | 0 / 0 | 265,872 | 128 | 29.95% / 42.45% | 1.078 / 0.906 |
| warm H1P | 128 | 265,872 | 0 / 0 | 265,872 | 160 | 29.95% / 42.45% | 1.141 / 0.906 |

The closure counts exclude the 24,704 frozen ridge scalars, the common frozen 9,723,904-value token lookup and frozen head storage. Rank 128 heads contain 1,048,576 coefficients plus 8,192 offsets. H0P and H1P have the same extra arithmetic and a shared availability bit. Their 128 versus 160 reported state scalars exclude that bit. Runtime overhead was not measured for these models.

## Matched comparisons

| Matrix | Candidate / control | Anchor | Prefix | Control prefix | Paired tokens [95% CI] | Relative |
|---|---|---:|---:|---:|---:|---:|
| cold | M3 / M0 | +0 | 0.203 | 1.375 | -1.172 [-1.625, -0.734] | -85.2% |
| cold | M3 / M0 | +12 | 0.656 | 0.859 | -0.203 [-0.422, -0.016] | -23.6% |
| cold | M3 / M2 | +0 | 0.203 | 0.172 | +0.031 [+0.000, +0.094] | +18.2% |
| cold | M3 / M2 | +12 | 0.656 | 0.484 | +0.172 [-0.016, +0.375] | +35.5% |
| cold | M5 / M2 | +0 | 0.250 | 0.172 | +0.078 [-0.031, +0.172] | +45.5% |
| cold | M5 / M2 | +12 | 0.344 | 0.484 | -0.141 [-0.297, +0.000] | -29.0% |
| cold | M5J / M0 | +0 | 0.344 | 1.375 | -1.031 [-1.422, -0.656] | -75.0% |
| cold | M5J / M0 | +12 | 0.406 | 0.859 | -0.453 [-0.766, -0.172] | -52.7% |
| cold | M5J / M3 | +0 | 0.344 | 0.203 | +0.141 [-0.031, +0.312] | +69.2% |
| cold | M5J / M3 | +12 | 0.406 | 0.656 | -0.250 [-0.453, -0.062] | -38.1% |
| cold | M7 / M3 | +0 | 0.109 | 0.203 | -0.094 [-0.188, -0.016] | -46.2% |
| cold | M7 / M3 | +12 | 0.688 | 0.656 | +0.031 [-0.125, +0.188] | +4.8% |
| larger | M3 / cold M3 | +0 | 0.906 | 0.203 | +0.703 [+0.391, +1.062] | +346.2% |
| larger | M3 / cold M3 | +12 | 0.859 | 0.656 | +0.203 [+0.031, +0.422] | +31.0% |
| larger | M3W / M3 | +0 | 1.000 | 0.906 | +0.094 [-0.078, +0.328] | +10.3% |
| larger | M3W / M3 | +12 | 0.859 | 0.859 | +0.000 [-0.234, +0.234] | +0.0% |
| larger | M2W / M2L | +0 | 0.656 | 1.078 | -0.422 [-0.766, -0.109] | -39.1% |
| larger | M2W / M2L | +12 | 0.766 | 0.906 | -0.141 [-0.344, +0.000] | -15.5% |
| larger | M3W / M2W | +0 | 1.000 | 0.656 | +0.344 [+0.062, +0.656] | +52.4% |
| larger | M3W / M2W | +12 | 0.859 | 0.766 | +0.094 [-0.062, +0.297] | +12.2% |
| larger | M3P / M3W | +0 | 1.141 | 1.000 | +0.141 [+0.000, +0.344] | +14.1% |
| larger | M3P / M3W | +12 | 0.875 | 0.859 | +0.016 [-0.188, +0.234] | +1.8% |
| larger | M2P / M2W | +0 | 1.078 | 0.656 | +0.422 [+0.109, +0.766] | +64.3% |
| larger | M2P / M2W | +12 | 0.906 | 0.766 | +0.141 [+0.000, +0.344] | +18.4% |
| larger | M3P / M2P | +0 | 1.141 | 1.078 | +0.062 [-0.078, +0.234] | +5.8% |
| larger | M3P / M2P | +12 | 0.875 | 0.906 | -0.031 [-0.141, +0.047] | -3.4% |
| larger | M6P / M3P | +0 | 1.062 | 1.141 | -0.078 [-0.328, +0.094] | -6.8% |
| larger | M6P / M3P | +12 | 0.797 | 0.875 | -0.078 [-0.359, +0.156] | -8.9% |
| larger | H1P / H0P | +0 | 1.141 | 1.078 | +0.062 [+0.000, +0.188] | +5.8% |
| larger | H1P / H0P | +1 | 1.203 | 1.172 | +0.031 [+0.000, +0.094] | +2.7% |
| larger | H1P / H0P | +12 | 0.906 | 0.906 | +0.000 [+0.000, +0.000] | +0.0% |
| larger | H1P / H0P | +13 | 0.875 | 0.812 | +0.062 [+0.000, +0.172] | +7.7% |

| Candidate | Anchor | Strongest control | Candidate prefix | Control prefix | Paired tokens [95% CI] | Relative |
|---|---:|---|---:|---:|---:|---:|
| M3 | +0 | M0 | 0.906 | 1.375 | -0.469 [-0.781, -0.203] | -34.1% |
| M3 | +12 | M2L | 0.859 | 0.906 | -0.047 [-0.172, +0.078] | -5.2% |
| M3W | +0 | M0 | 1.000 | 1.375 | -0.375 [-0.656, -0.141] | -27.3% |
| M3W | +12 | M2L | 0.859 | 0.906 | -0.047 [-0.297, +0.203] | -5.2% |
| M3P | +0 | M0 | 1.141 | 1.375 | -0.234 [-0.453, -0.062] | -17.0% |
| M3P | +12 | M2L | 0.875 | 0.906 | -0.031 [-0.141, +0.062] | -3.4% |
| M6P | +0 | M0 | 1.062 | 1.375 | -0.312 [-0.609, -0.062] | -22.7% |
| M6P | +12 | M2L | 0.797 | 0.906 | -0.109 [-0.375, +0.109] | -12.1% |
| H1P | +0 | M0 | 1.141 | 1.375 | -0.234 [-0.469, -0.047] | -17.0% |
| H1P | +12 | M2L | 0.906 | 0.906 | +0.000 [-0.047, +0.047] | +0.0% |

The larger cold M3 run recovered +0.703 and +0.203 tokens over the first M3 at the two anchors. More distinct windows and more updates changed together. With the same larger pool, warm M3W added +0.094 and 0.000 tokens over cold M3. M3W beat the balanced frozen-POD continuation at +0, where the balanced objective had already weakened that control. With rollout weighting, joint M3P added +0.062 tokens at +0 and lost 0.031 at +12 against the identically initialized fixed-basis M2P.

M5 and M2 hold the frozen encoder, head, token lookup, trainable closure architecture and update budget fixed. Dropping ridge removes the frozen affine cost and changes the initial transition. M5J and M3 additionally match the trainable tied-coordinate count. Their heads may differ after end-to-end training. M6P allocates almost the same trainable count as M3P (128 fewer parameters) to a rank-63 free shortlist head update. It folds into the same online head shape and changes the readout rather than the encoder.

Cold M7 matches rank and the frozen head contract against cold M3, with 428 fewer trainable closure parameters and 32 extra stored history scalars. H1P versus H0P holds trainable count, warm checkpoint, available input mask, scoring head, update budget and residual arithmetic fixed. It isolates using the actual previous 32 coordinates in place of the current 32 coordinates, with extra persisted state for H1P. Availability is 0/64 at the initial +0/+12 state and 64/64 at +1/+13. After an accepted draft step the candidate carries its own preceding state along the active prefix. The +12 history contrast is exactly zero on every paired prompt.

The equal-state rank-96 plus 32 history route passed a four-update, 16-window CPU integrity smoke. It has no meaningful fitted comparison to the 128-state POD model. The multi-rank, longer-history, compact GRU, intermediate-layer and online commit/rollback comparisons remain open. Neither the cold nor warm rank-128 screen qualifies a reduced-rank or serving claim.

## At-risk sample sizes

| Arm | Anchor | Initial prompt-fits | Still at risk by depth | Surviving by depth | Mean prefix |
|---|---:|---:|---|---|---:|
| M0 | +0 | 64 | 64/26/15/13/12/11 | 26/15/13/12/11/11 | 1.375 |
| M2L | +0 | 64 | 64/25/14/8/8/7 | 25/14/8/8/7/7 | 1.078 |
| M3P | +0 | 64 | 64/25/14/10/10/8 | 25/14/10/10/8/6 | 1.141 |
| M6P | +0 | 64 | 64/26/13/8/8/7 | 26/13/8/8/7/6 | 1.062 |
| H0P | +0 | 64 | 64/25/14/8/8/7 | 25/14/8/8/7/7 | 1.078 |
| H1P | +0 | 64 | 64/25/14/9/9/8 | 25/14/9/9/8/8 | 1.141 |
| M0 | +12 | 64 | 64/25/13/8/3/3 | 25/13/8/3/3/3 | 0.859 |
| M2L | +12 | 64 | 64/26/14/8/4/3 | 26/14/8/4/3/3 | 0.906 |
| M3P | +12 | 64 | 64/27/13/7/3/3 | 27/13/7/3/3/3 | 0.875 |
| M6P | +12 | 64 | 64/26/13/7/2/2 | 26/13/7/2/2/1 | 0.797 |
| H0P | +12 | 64 | 64/26/14/8/4/3 | 26/14/8/4/3/3 | 0.906 |
| H1P | +12 | 64 | 64/26/14/8/4/3 | 26/14/8/4/3/3 | 0.906 |

| Arm | Anchor | Initial prompt-fits | Still at risk by depth | Surviving by depth | Mean prefix |
|---|---:|---:|---|---|---:|
| H0P | +1 | 64 | 64/23/16/14/11 | 23/16/14/11/11 | 1.172 |
| H1P | +1 | 64 | 64/24/17/14/11 | 24/17/14/11/11 | 1.203 |
| H0P | +13 | 64 | 64/29/10/5/4 | 29/10/5/4/4 | 0.812 |
| H1P | +13 | 64 | 64/30/11/6/5 | 30/11/6/5/4 | 0.875 |

The discovery-cohort paired intervals condition on one fit seed and 64 distinct prompts. At several depths there are only a handful of surviving prompts. The mean prefix includes all initial prompts. No new three-seed full-bank arm or target-verified O5 serving comparison was run.

## Bounded alternative

The generic four-step objective allocates similar weight to all archived starts, yet +0 is where the gap persists and the hardest decisions carry most of the acceptance difference. Nearby archived sequence offsets are only proxies for the deployment anchor because the training pool includes teacher-forced continuations. Count a greedy window only when all four consumed tokens match the corresponding preceding BF16 target winners.

| Pool | Starts or draws | Offset 0 | Offset 0 four-step greedy | Offset 12 | Offset 12 four-step greedy |
|---|---:|---:|---:|---:|---:|
| All legal starts | 533,765 | 5,184 | 1,831 | 5,182 | 2,711 |
| Cold distinct starts | 16,384 | 158 | 65 | 141 | 69 |
| Warm distinct starts | 131,072 | 1,269 | 462 | 1,253 | 659 |
| Warm draw exposures | 262,144 | 2,600 | 951 | 2,471 | 1,291 |

The CPU-validated targeted replay keeps the full first pass and 114,688 uniform repeat positions in both arms. It substitutes 8,192 repeat positions per offset, resulting in 9,095 and 9,396 target-confirmed exposures against 951 and 1,291 under uniform replay. The arms keep all 131,072 distinct windows, 262,144 exposures, 2,048 updates, rank 128, the M3P objective and the same warm M0 checkpoint. No development prompt occurs in the fit sources by ID or normalized text.

The GPU experiment compares O4 against the identical uniform warm M3P arm and the exact M0 and equal-update M2L/P controls. It adds no online inference work. The two warm M3P fits are estimated at 36 s combined. The measured setup and diagnostics imply a 1.5–3 minute A40 lock budget. A useful +0 and +12 result requires at least 1.513 and 0.997 tokens against the observed strongest controls. Those targets exceed the best larger-screen fits by 0.372 and 0.091 tokens, respectively.

A history winner would need one previously committed target row per request and independent temporary candidate-branch state. After verification, update from the penultimate accepted target row when at least two were accepted, or from the earlier verified state when only one was accepted. Qualification must use target verification and exercise reordering, preemption, cache reuse and rollback.

The paired A40 replay completed in 75 s. The uniform replay reproduced every prior M3P O4 prefix at the two primary anchors, on the same seed.

| Candidate | Control | Anchor | Candidate prefix | Control prefix | Paired tokens [95% CI] | Relative |
|---|---|---:|---:|---:|---:|---:|
| M3P stratified | M0 | +0 | 1.312 | 1.375 | -0.062 [-0.438, +0.328] | -4.5% |
| M3P stratified | M0 | +12 | 0.969 | 0.859 | +0.109 [-0.062, +0.281] | +12.7% |
| M3P stratified | M2L | +0 | 1.312 | 1.078 | +0.234 [-0.062, +0.562] | +21.7% |
| M3P stratified | M2L | +12 | 0.969 | 0.906 | +0.062 [-0.109, +0.234] | +6.9% |
| M3P stratified | M2P | +0 | 1.312 | 1.078 | +0.234 [-0.062, +0.562] | +21.7% |
| M3P stratified | M2P | +12 | 0.969 | 0.906 | +0.062 [-0.109, +0.250] | +6.9% |
| M3P stratified | M3P_uniform | +0 | 1.312 | 1.141 | +0.172 [-0.094, +0.484] | +15.1% |
| M3P stratified | M3P_uniform | +12 | 0.969 | 0.875 | +0.094 [-0.078, +0.281] | +10.7% |

The added exposure fell short of the two-anchor offline point threshold.
The gains over uniform replay were concentrated in GSM8K. The +0 paired task means were +0.344 GSM8K and +0.000 MBPP tokens. The +12 means were +0.219 and -0.031, respectively.
This one-seed development contrast keeps the same serving architecture.

| Arm | Anchor | Initial prompt-fits | Still at risk by depth | Surviving by depth | Mean prefix |
|---|---:|---:|---|---|---:|
| M3P_uniform | +0 | 64 | 64/25/14/10/10/8 | 25/14/10/10/8/6 | 1.141 |
| M3P_stratified | +0 | 64 | 64/28/17/12/12/8 | 28/17/12/12/8/7 | 1.312 |
| M3P_uniform | +12 | 64 | 64/27/13/7/3/3 | 27/13/7/3/3/3 | 0.875 |
| M3P_stratified | +12 | 64 | 64/29/16/8/5/3 | 29/16/8/5/3/1 | 0.969 |

## Source files

| Input | SHA-256 |
|---|---|
| `results/raw/E3-Q8-development-split-001/development_cohort.json` | `31b2b5baa1f5de5a5a96581fe1f170a87b1827458f3c090e34bcd05e23d210b6` |
| `results/raw/E4-E5-Q8-full-bank-001/summary.json` | `a7c658e9aecd6c7d145736ace0b41a44a6337525fe8d909cd1b35cf4af490351` |
| `results/raw/P2-M1-targeted-replay-audit-002/summary.json` | `10328a2c815c3877c9520f85560368483e78aecc48c9dfdedb4dfe29ee69e099` |
| `results/raw/P2-M1-targeted-replay-001/summary.json` | `694008430b33faa88229ddda234862137b86455a3ecde39b28cfe7b50f41035d` |
| `results/raw/P2-M1-targeted-replay-001/oracle_error_decomposition.parquet` | `1e0146bed08cf77a84842e52d36651e8fa60ea8f19e60b4e883faa505c806b32` |
| `results/raw/P2-M1-targeted-replay-001/ordered_replay_starts.pt` | `ced6535556ef271cef03b29707ff1b15e2f811b1df92a5cf09e2625ae0c9b17e` |
| `results/raw/P2-M1-joint-screen-001/summary.json` | `127d120936f2f77c5d634c5b78e8c96797292b683a238c387d69c573e2ff35ba` |
| `results/raw/P2-M1-joint-screen-001/oracle_error_decomposition.parquet` | `da342f3d1b7d0ed30f43828ed457c41b7b9bfc1d7dfe17b840e05355861c25d6` |
| `results/raw/P2-M1-joint-screen-001/sampled_starts-98171.pt` | `598bf87f7b1ac785b3802665c1c78e27f6ec9a65aec23945ca4fd973e84c64ce` |
| `results/raw/P2-M1-joint-followup-001/summary.json` | `c00277dc420d04677ed93388095a111c581b1c3730226ccc6efd3cbb7ff550ba` |
| `results/raw/P2-M1-joint-followup-001/oracle_error_decomposition.parquet` | `747c4b08286a986afeb86e503d3d9cdd8b0ac02578edba2dbea3014473bf94e5` |
| `results/raw/P2-M1-joint-followup-001/sampled_starts-98171.pt` | `7447dd90e08fa46705734bbb0c36bf87d58b79f939e55c911b99fc1623d1c4c9` |
| `results/raw/P2-M1-joint-comparison-001/comparison.json` | `2809050bd615ebebde55868627892e3af2eff28c6a57f2942436541454fbfc15` |

Additional inputs and exact output hashes are in `dynamics_evidence.json` beside these reports.

# Representation and rollout gap

The archived rank-128 learned map raised exact-coordinate top-1 at +0 from 29.95% to 67.45%. Only 2.26 percentage points of advantage remained after one teacher-forced step, and aligned multistep top-1 fell from 36.81% to 35.24%. Its correct rollout prefix shortened by 0.411 tokens (paired 95% CI −0.703 to −0.156). The effect concentrates in the GSM8K prompts.

The sample is the frozen 64-prompt development panel, 32 GSM8K and 32 MBPP. At +0 and +12, each prompt contributes six prediction positions. At +1 and +13, each supplies five positions and a verified immediate predecessor. Twelve archived checkpoints across three seeds reproduced the exact Phase I O1 scores and every O3 prompt prefix. The 95% intervals resample prompts within domain, conditional on the fit seeds.

| Anchor | Model | O1 shortlist / full | O2 top-1 | O3 top-1 | O3 normalized latent RMSE | O3 absolute target-margin error | Opposite projection/dynamic signs in O3 |
|---|---|---:|---:|---:|---:|---:|---:|
| +0 | M0 | 29.95% / 29.95% | 39.76% | 36.81% | 1.071 | 3.711 | 69.1% |
| +0 | M1 | 67.45% / 68.40% | 42.01% | 35.24% | 0.933 | 3.926 | 58.8% |
| +12 | M0 | 42.45% / 42.45% | 37.33% | 30.30% | 1.046 | 5.242 | 70.5% |
| +12 | M1 | 76.22% / 76.04% | 40.10% | 33.07% | 0.911 | 5.133 | 58.3% |

The O3 error in the fixed target-winner versus target-runner margin equals the signed projection error plus the signed dynamics error. At +0, those terms more often oppose in POD, and POD has lower total margin error despite larger normalized latent error. This supports partial compensation by its learned closure on the archived trajectories. A smaller latent error can still misorder the winner.

| Mode | Anchor | M1 prefix | M0 prefix | Paired tokens [95% CI] | Relative | GSM8K / MBPP tokens |
|---|---:|---:|---:|---:|---:|---:|
| O4 | +0 | 0.766 | 1.177 | -0.411 [-0.703, -0.156] | -35.0% | -0.927 / +0.104 |
| O4 | +12 | 0.839 | 0.812 | +0.026 [-0.078, +0.125] | +3.2% | +0.010 / +0.042 |
| O3 | +0 | 0.750 | 1.161 | -0.411 [-0.703, -0.156] | -35.4% | -0.927 / +0.104 |
| O3 | +12 | 0.839 | 0.807 | +0.031 [-0.073, +0.130] | +3.9% | +0.010 / +0.052 |

## Depth and label accounting

O0 uses the full FP32 readout on the frozen BF16 target states. O1 scores exact coordinates. O2 resets to each actual state before one step. O3 advances predicted state through the archived tokens. Those three modes use the same-prefix O0 winner. O4 supplies the first already-verified anchor token and then feeds back real draft decisions until the first mismatch or EOS on the BF16 trajectory. The FP32-feedback probe censors continuation if a correct prediction would leave the BF16 archive. The archive contains two interior FP32/BF16 route differences at +0 and one at +12.

O4 survival at depth k divides the surviving count by the initial prompt-fit count. The at-risk count includes only prompts with a valid earlier prefix and no preceding EOS. Multiple seeds share the same 64 prompts.

| Arm | Anchor | Initial prompt-fits | Still at risk by depth | Surviving by depth | Mean prefix |
|---|---:|---:|---|---|---:|
| M0 | +0 | 192 | 192/72/39/32/31/28 | 72/39/32/31/28/24 | 1.177 |
| M1 | +0 | 192 | 192/61/24/19/18/14 | 61/24/19/18/14/11 | 0.766 |
| M0 | +12 | 192 | 192/71/38/21/10/8 | 71/38/21/10/8/8 | 0.812 |
| M1 | +12 | 192 | 192/76/43/18/8/8 | 76/43/18/8/8/8 | 0.839 |

| Anchor | Model | Target shortlist recall | O3 top-1 by target margin quartile low to high |
|---|---|---:|---|
| +0 | M0 | 96.35% | 23.6% / 22.6% / 42.0% / 59.0% |
| +0 | M1 | 96.35% | 24.0% / 21.9% / 41.7% / 53.5% |
| +12 | M0 | 96.88% | 15.3% / 25.3% / 35.4% / 45.1% |
| +12 | M1 | 96.88% | 15.6% / 29.5% / 39.6% / 47.6% |

The raw Parquet records CE when the target is shortlisted, KL after renormalizing both distributions to the shortlist, top-5, context length, task domain, margin, chosen tokens, EOS and the active-prefix mask. An out-of-shortlist winner still counts in the correctness denominator. Base-bank training winner frequencies are present in the Phase II screen Parquet files.

## History diagnostic

The archived training bank has 554,501 BF16 states with width 4,096 and 533,765 legal four-step starts. An immediate predecessor is present for 528,581 starts. The training ledger includes 549,317 within-trajectory edges and 451,269 consume the preceding archived greedy winner.

The distance probe sampled 2,048 query starts and 16,384 reference starts from disjoint trajectories. It found 1,352 queries across 741 trajectories with at least eight neighbors sharing the next consumed token. Adding 32 previous coordinates to rerank those neighbors gives the paired successor logit RMSE differences below.

| Basis | Current-only RMSE | With previous state | Change [trajectory bootstrap 95% CI] |
|---|---:|---:|---:|
| POD | 2.709 | 2.711 | +0.002 [-0.060, +0.063] |
| LearnedLinear | 3.109 | 3.190 | +0.081 [+0.019, +0.140] |

The nearest-neighbor result concerns this fixed distance on the training archive. The trained history comparison uses a matched additional capacity control and is reported with the larger-budget fits.

The historical archive supports six depths at +0/+12 and five at +1/+13. Depths seven and eight and offsets +4, +32 and +128 require additional archived target states. The initial Phase I 25.5%/41.9% and 42.4%/33.6% observations came from a separate anchor protocol.

## Source files

| Input | SHA-256 |
|---|---|
| `results/raw/E3-Q8-development-split-001/development_cohort.json` | `31b2b5baa1f5de5a5a96581fe1f170a87b1827458f3c090e34bcd05e23d210b6` |
| `results/raw/E4-E5-Q8-full-bank-001/summary.json` | `a7c658e9aecd6c7d145736ace0b41a44a6337525fe8d909cd1b35cf4af490351` |
| `results/raw/P2-M1-phase1-reproduction-001/summary.json` | `2ade95e14fc4948b58afec1db92e73dce43f9c654d588b8db71d6e71bd70a243` |
| `results/raw/P2-M1-phase1-reproduction-001/oracle_error_decomposition.parquet` | `323a88014850e6309eeaabc18a157ac04dbcce177aa0426c72864a4c215ce9a6` |
| `results/raw/P2-M1-history-dispersion-001/summary.json` | `a3a68ce16302481bac4317e3f0de5a67811a935707467578cda86f1692d47c7b` |
| `results/raw/P2-M1-history-dispersion-001/candidate_neighbors.parquet` | `ccf37556ae8fdde9739eff8305b85da9e2c94bb1d428386e22e108ab2aff18c2` |

Additional inputs and exact output hashes are in `dynamics_evidence.json` beside these reports.

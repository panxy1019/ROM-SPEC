# ROM-Spec accuracy and margin gating

## Deterministic condition

Fix a prefix, its positions and mask, and the arithmetic used by the reference decoder. Write its full-vocabulary logits as $\ell^\star$ and the ROM logits as $\widehat\ell$. Let $a$ be the ROM winner and $\gamma=\widehat\ell_a-\max_{b\ne a}\widehat\ell_b$. For any genuine error bound $\varepsilon\geq\|\ell^\star-\widehat\ell\|_\infty$,

$$
\ell^\star_a-\ell^\star_b \;\geq\; \widehat\ell_a-\widehat\ell_b-2\varepsilon
\;\geq\; \gamma-2\varepsilon .
$$

Thus $\gamma>2\varepsilon$ gives the same unique greedy winner. Equality can leave a tie. A block proof proceeds by induction on preceding accepted tokens with the same committed cache, logical positions, attention mask, and tie rule. Once the proposal differs from the reference prefix, reference hidden rows from later positions no longer supply a valid error measurement for that proposal. The target verifier still makes every commit. [Transformers cache explanation](https://huggingface.co/docs/transformers/main/cache_explanation)

For a frozen target head $W$ and affine reconstruction $\hat h=\mu+D z$, the real-arithmetic logit error is bounded by

$$
\left(\max_i\|W_i\|_2\right)
\big(\|h^\star-\mu-D z^\star\|_2+\|D\|_2\|z^\star-z\|_2\big),
$$

where $z^\star$ encodes the true state. The first term measures truncation and the second measures dynamics. If along a matched prefix the exact coordinates obey $z^\star_{j+1}=F(z^\star_j,u_j)+r_j$ and $F$ is $L_j$-Lipschitz in its state for the shared input token $u_j$, the next coordinate error is at most $L_j$ times the current error plus $\|r_j\|$. In ridge dynamics $L_j$ can be taken as the spectral norm of the state coefficient block. An actual bound still needs the closure residuals and projection errors over the relevant prefix. POD energy does not establish a vocabulary margin guarantee.

The **projection oracle** encodes the exact recorded hidden state, reconstructs through the retained coordinates, and takes the projected full-head argmax. Its agreement with recorded teacher IDs isolates readout losses that arise even with exact retained coordinates. The oracle is a diagnostic ceiling for this exact-coordinate readout. A learned state can incidentally correct an oracle mistake and can also introduce additional mistakes. The horizon table reports the oracle across all sampled reference rows and compares it with dynamics on the same matched-prefix subset.

A shortlist margin compares only retained token rows. To extend the deterministic argument to the full vocabulary, each omitted token needs an upper bound below the proposed winner's lower bound. Fit-frequency and prompt-context shortlists provide no such bound. The state gate requires the full head.

## Prospective error estimate

The new experiment prespecifies the final-layer rank-128 ridge for each target. It uses the whole-problem IDs in the collection manifest to enforce disjoint fit, calibration, and held-out sets. A seeded selection keeps one anchor per generated problem with eight stored rows and a known next token that the reference trajectory actually consumed. Later matches are checked during the free rollout. The score includes the first wrong ROM token because its input prefix still agrees, then stops including rows after a mismatch or an unaligned reference input.

The scale model $s(\phi)$ is positive. Ridge regression fits log realized error on split 0 using only signals the drafter can compute before verification. The five features are log horizon, log of one plus the top-two margin, log of one plus latent RMS, a rescaled top logit, and a horizon–margin interaction. An evaluated horizon must have eight finite, matched fit problems to support a finite prediction. The known anchor bypasses the gate.

For each calibration problem $i$, let $S_i$ be the maximum of $E_{ij}/s(\phi_{ij})$ across its supported matched-prefix positions. Here $E_{ij}$ is the measured full-vocabulary $\ell_\infty$ error of the logits used to draft against the FP32 projection of the frozen target head at the recorded hidden row. Let $n$ be the number of calibration problems. Use the one-based order statistic $q=S_{(\lceil(n+1)(1-\alpha)\rceil)}$, or $+\infty$ if the rank exceeds $n$. At inference, the estimate is $q s(\phi)$ at a supported horizon and $+\infty$ otherwise.

If a new eligible problem and the calibration problems have exchangeable scores under this fixed protocol, the rank argument gives marginal coverage at least $1-\alpha$ for the supported matched-prefix errors jointly within that one rollout. Dependence among positions within a problem is handled by the maximum. The guarantee is marginal across problems. Coverage conditional on a particular margin, horizon, problem type, or predicted approval requires additional assumptions or calibration. The held-out corpus measurements are empirical and do not establish exchangeability for deployment prompts or tree branches. [Angelopoulos and Bates, split conformal prediction](https://arxiv.org/abs/2107.07511)

The held-out margin plot reports actual ROM-winner agreement with the recorded teacher at a matched prefix. The shaded $\varepsilon/\gamma<0.5$ bin is where a finite estimate would pass the strict rule. Labels give positions and distinct problems. Intervals are 95% percentile bootstrap intervals that resample whole held-out problems, and they are omitted with fewer than two represented problems. Zero-width intervals can occur when every represented outcome agrees or every outcome disagrees. They describe the observed resamples and leave uncertainty about unseen problems. The error plot reports matched and finite estimate counts per horizon. An unavailable estimate stays infinite and is excluded from finite-error percentiles. The CSV also distinguishes position-level gate passes from those reachable before the first halt.

## Held-out results

All three targets used 128 fit problems, 48 calibration problems, and 48 held-out problems, with order statistic 45 for nominal 90% coverage. Coverage below counts a problem only if all its supported matched-prefix errors were covered. The comparison column evaluates the oracle and dynamics on the same positions.

| Target | Covered problems | Oracle top-1, all reference rows | Oracle vs rollout at matched positions | Gate approvals beyond anchor |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | 44/48 | 260/384 | 54 vs 24 of 72 | 0 |
| Llama-3.1-8B | 45/48 | 240/384 | 48 vs 25 of 73 | 0 |
| Qwen3-14B | 42/48 | 253/384 | 52 vs 25 of 73 | 0 |

Finite estimates extended to horizons 2–4 for both Qwen models and 2–5 for Llama, with the exact anchor counted as horizon 1. Among scored held-out positions, estimates were finite for 69/72, 73/73, and 71/73 respectively. Actual ungated agreement and projection-oracle agreement show useful ranking signal, while zero gate approvals make the observed gate error rate uninformative. The 42/48 coverage count for Qwen3-14B illustrates the sampling variation and protocol limits of this empirical check.

## Native precision and sampling

Calibration measures a specific FP32 head reference and reports recorded BF16 teacher agreement separately. A deterministic claim for a native GPU execution would need bounds for the reference-to-native target difference and the CPU-to-deployed ROM difference. Batched and singleton kernels can round differently even when their exact computations agree. Near a tie, those differences can change the winner. Keeping a FP32 ROM head and using the same target verifier are necessary controls for the experiment. [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

Greedy agreement identifies an argmax. A stochastic sampler depends on the full normalized distribution, which can change even if the argmax stays fixed. Exact speculative sampling can propose from $q$ and accept token $a$ with probability $\min(1,p(a)/q(a))$, then draw from the normalized positive part of $p-q$ after a rejection. That argument concerns the actual proposal and target distributions, including any temperature or truncation policy. A top-two margin gate by itself does not preserve the sampling law. [Leviathan, Kalman, and Matias](https://proceedings.mlr.press/v202/leviathan23a.html)

## Reproduce and use

```sh
source runtime/env.sh
CUDA_VISIBLE_DEVICES= .venv/bin/python -m benchmarks.state_certificate --threads 4
```

The tables are `results/paper_artifacts/certificate_bins.csv` and `results/paper_artifacts/certificate_horizons.csv`. The summary JSON records problem counts, calibration ranks, and empirical coverage. SVG and PNG exports show agreement by predicted ratio, rollout error, and the projection oracle.

```python
from src.certificate import StateCertificate

cert = StateCertificate.load("artifacts/qwen-ridge-state-cert.pt", device=device)
draft = rom.rollout(
    state, 8, first_token=known_token_ids, adaptive=True, state_certificate=cert
)
```

The adaptive call preserves the first rejected proposal and its second choice for target verification. Its `estimated_errors` contains the prospective estimates for reached slots. The original horizon-based diagnostic and the fixed compiled rollout remain available. The state gate was tested on CPU.

## Directional gap erosion

For a particular draft winner y, let γ be its smallest predicted lead over the other vocabulary entries and δ be its smallest lead under the frozen FP32 target head on an aligned target hidden state. Define ε = max(0, γ − δ)/2. Then δ ≥ γ − 2ε. The sufficient strict condition γ > 2ε forces δ > 0 and preserves the winner. Each pairwise error in the lead is the difference of two logit errors, so this ε is bounded above by the full-vocabulary infinity error. This directional quantity can be much smaller if the large errors occur on irrelevant vocabulary entries or cancel between the leader and important competitors.

The directional version fits the same observable feature model and calibrates the largest normalized erosion over supported reachable positions per problem. It uses one independently seeded anchor per problem. With exchangeable calibration and test problems the conformal rank provides marginal coverage for the problem-level maximum relative to the stated FP32 reference. The archived CPU report measures agreement against the recorded BF16 greedy teacher and includes coverage shortfalls and wrong approvals. Neither finite validation nor the ratio transfers a guarantee across native BF16 kernels with different query widths. Live runs still verify the draft with the frozen target.

The executable experiment is `.venv/bin/python -m benchmarks.state_certificate --error-kind gap-erosion`. Specify a distinct `--output` directory. The all-target ridge comparison and the scaled Qwen comparison are in `results/paper_artifacts/gap_ridge` and `results/paper_artifacts/gap_scaled`. The scaled comparison keeps the base fits, the problem-level calibration split and evaluation separate.

## Calibration on the correct lane of a draft tree

At each depth there is at most one lane with exactly the committed target prefix. For the Markov ROM, advancing on these consumed tokens gives the same latent state independently of the tree's other proposals in real arithmetic. Calibration follows the recorded target tokens at each depth and keeps an error observation only while those consumed tokens agree with the stored target decisions. A second-ranked proposal can therefore belong to the calibrated lane. In contrast, a top-one-only rollout loses its reference at its first predicted mismatch.

The fixed shortlist affects which token wins and the observed predicted margin γ. The reference margin δ compares that same candidate with every competitor in the full frozen FP32 head, including omitted vocabulary entries. The calibration target remains the positive loss of margin divided by two. The eight-thousand-token shortlist is sealed by its token-ID digest, the source ROM by its archive digest, and the finite horizon by its calibration configuration.

For each declared calibration recipe, the largest conformal score across eligible depths is one observation per problem. The conservative order statistic controls the probability of exceeding the estimated error anywhere in the supported aligned trajectory under problem exchangeability. This event is defined independently of what the beam eventually expands. On this event a node with γ > 2ε has the correct FP32 winner, so removing its runner-up preserves the correct next edge if the node survives beam selection. A secondary ratio cutoff can leave both children in the verification tree while omitting their speculative descendants. This changes verification work and attainable draft length. Every emitted token still follows the target verification path.

The implementation supports both multiplicative scales and additive residuals. Rank-routing models learn the empirical frequencies of the first candidate, the second candidate and the remaining vocabulary using the fit split only. Those probabilities rank tree paths and do not enter the coverage proof. Target score parity is measured separately with the fixed task evaluator and hardware configuration.

## Target-query cap

A separate tree policy accumulates log proposal probabilities along a candidate path. It distributes the fitted probability of rank three or lower over those projected logits and uses the certificate to omit nonwinning edges at certified nodes. The probability assigned to a node is the product of its conditional edge probabilities. It is at most its parent's probability.

For a fixed generated pool and an equal query cost per node, the estimated matched length is the sum of the retained nonroot node probabilities. Each node on the accepted path contributes one token. Sorting nodes by decreasing probability with ancestors ordered first at ties yields a prefix-closed tree. Taking the first $C-1$ nodes gives the largest estimated matched length within a cap of $C$ queries including the anchor. The claim is conditional on the generated pool, the fitted probabilities and equal per-node cost. The probability fit guides workload allocation. The target verifier still determines the emitted path and the committed KV slots.

Global reranking by monotone path probability follows a construction also used by [EAGLE-2](https://aclanthology.org/2024.emnlp-main.422/). [Sequoia](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ea1f5f0878d43ff4fb8bf64ef4a2326c-Abstract.html) separately optimizes tree structure with hardware-dependent verification costs.

## Certificate-guided physical query width

The runtime first generates a fixed-shape pool with the directional certificate. At the high-ratio cutoff \(\hat\varepsilon_k/\hat\gamma_k>24\), expansion can stop while the current candidate stays available to the verifier. The first four steps protect the leading path. The statistic \(f\) is the fraction of finite certificate checks that trigger this tail rule.

For a candidate cap \(C\) including the anchor, let \(n_C\) be the number of retained children and \(p_i\) the ordered path probabilities. The calibrated 16/28-query policy selects 16 if \(f\geq 0.15\) and
\[
\frac{1 + \sum_{i=1}^{n_{16}} p_i}{1 + 0.006 n_{16}}
\;\geq\;
\frac{1 + \sum_{i=1}^{n_{28}} p_i}{1 + 0.006 n_{28}}.
\]
The denominator is a cost proxy used for selection. Actual cost and speed are recorded by the interleaved GPU benchmark. A nested prefix of the same sorted, ancestor-ordered pool keeps all parents of every retained node. The exact target commitment argument applies to either width. The calibration event, and its assumptions, are the same as for fixed width.

## Removing completed rows from a target batch

Target attention and all projected layers act independently across batch rows. When a row has completed, restricting the remaining rows therefore commutes with exact target verification. The live rows retain their logical positions, packed ancestor masks and layerwise KV slots. The runtime copies the selected cache rows between preallocated physical batch sizes, then commits the path identified by the exact target. The shared staging address can stay beyond an earlier completed row without exposing stale cells to attention. An optional wider tree for the last live row changes which speculative descendants are presented for verification. Certificate estimation and all target commitments follow the same rule.

## Candidate-set bound

Let \(S_c\) be the first \(c\) tokens in the ranked ROM shortlist and let \(w\) be its first token. The draft gap for this set is \(\widehat{\gamma}_c=\widehat{\ell}_w-\widehat{\ell}_{(c+1)}\). Compare it with \(\delta_c=\ell_w-\max_{t\notin S_c}\ell_t\) from the full target head. Defining \(E_c=(\widehat{\gamma}_c-\delta_c)_+/2\) gives \(\delta_c\geq\widehat{\gamma}_c-2E_c\). On a calibrated coverage event with \(E_c\leq\widehat{\varepsilon}_c\), the strict ratio rule \(\widehat{\varepsilon}_c/\widehat{\gamma}_c<1/2\) places every target maximizer inside \(S_c\). Competitors outside the shortlist enter the same reference maximum.

A calibration score that takes the maximum across all supported horizons and candidate-set sizes delivers a joint problem-level event under the same exchangeability assumption. Within this event the decoder can choose the smallest certified candidate set at a node on the correct prefix. The held-out pilot for set sizes one, two and four is in results/paper_artifacts/candidate_set_certificate.

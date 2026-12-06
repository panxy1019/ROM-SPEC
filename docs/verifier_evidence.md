# ROM-Spec verifier evidence

## Runtime and checkpoint

`runtime/env.sh` selects the experiment runtime. The CPU validation logs record PyTorch 2.11.0+cu126 and Transformers 5.14.1. Qwen3-14B's eight BF16 weight shards passed the published SHA-256 checks. The headers and index identify 443 BF16 tensors across the 40-layer model. [CPU runtime log](../runtime/check_stochastic.log) · [Checkpoint manifest](../models/Qwen3-14B/.source-manifest.json) · [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-14B)

## Beam verification

With `tree=True`, an archive opts into the wider tree through `tree_beam`, `tree_depth`, and `tree_branch_margin`. A width of 4 and depth of 6 allows at most 25 target queries per row in one verification pass. The ROM scores extensions with cumulative log probability over the projected vocabulary. The target masks siblings, assigns rotary positions by ancestry depth, and packs only the consumed nodes on the selected path into the committed KV cache.

A controlled CPU fixture made the initial runner-up win through multiple descendants. The checks covered B1 with 2 lanes and B4 with 4 and 8 lanes, eager and SDPA attention, scheduled row-token counts, and FP32 and BF16 ROM archive round trips. The original singleton, chain, and one-alternate tree also passed the greedy CPU oracles. [Beam check](../runtime/check_beam_archive.log) · [Greedy oracle log](../runtime/check_stochastic.log)

The live Qwen3-8B BF16 beam4 pilot on NVIDIA A40 used K=6, a float32 rank-128 ROM, and a fit-frequency shortlist of 4096 token IDs unioned with input tokens. [Pilot report](../results/paired-beam4.json)

| Batch | Exact sequences | Exact tokens |
| --- | ---: | ---: |
| B1 | 14/16 | 690/768 |
| B4 | 14/16 | 736/768 |

The report records first divergences on `HumanEval/23` at step 7 for B1, `gsm8k/test/656` at step 32 for B4. Step indices are zero-based.


## Sampling and state-dependent gating

The CPU sampling oracle coupled singleton, chain, one-alternate tree, and beam tree generations at B1 and B4 using shared logical-position uniforms. It covered independently terminating EOS rows and a selected alternate with descendants. The distribution argument and the finite-grid and floating-point limitations are described separately. [Stochastic verifier](stochastic_verifier.md) · [CPU coupling log](../runtime/check_stochastic.log)

The state-dependent gate uses a full-vocabulary FP32 ROM and accepts a draft extension when its margin exceeds twice its estimated error. The adaptive single-alternate tree retains the first failed slot's runner-up for exact verification. CPU tests covered distinct candidate limits, B1/B4 control flow, and the live and frozen paired CLI paths. The Qwen3-14B state certificate supports slots 1–3, so the smoke uses K=3. [Certificate checks](../runtime/check_certificate_verify.log) · [Calibration summary](../results/paper_artifacts/certificate_summary.json)

The frozen source files retained these SHA-256 hashes.

```text
52d201c5df371c265135160c6673ccfa9676ef014f37e71b3bdac435f317ed51  runtime/predeclared/verify.py
ddb069a585783cc97d37ce741ffb3617208e1cd4e7b91f7cfcd229996869ecd6  runtime/predeclared/rom.py
```

## Locked Qwen3-14B controls

Both controls used Qwen3-14B BF16 on NVIDIA A40 under `flock runtime/gpu.lock`. The paired report records PyTorch 2.11.0+cu126 and Transformers 5.14.1.

| Control | Exact sequences | Exact tokens | Evidence |
| --- | ---: | ---: | --- |
| Coupled stochastic singleton and width-4 beam | 4/4 | 64/64 | [Report](../results/stochastic-q14-smoke.json) |
| Greedy singleton and adaptive state-certificate tree | 4/4 | 64/64 | [Report](../results/q14-state-certificate-smoke.json) |

The stochastic control used seed 20261202, two pinned GSM8K prompts, and two pinned HumanEval prompts. It followed 12 matching draft tokens with a depth-6 beam. [GPU log](../runtime/stochastic-q14-smoke.log)

The certificate control used four pinned GSM8K prompts and a 151,936-entry FP32 ROM head at K=3. It matched 7 draft tokens and committed 7 bonuses. The ROM and singleton arms each used 15 verification calls for the batch. [GPU log](../runtime/q14-state-certificate-smoke.log)

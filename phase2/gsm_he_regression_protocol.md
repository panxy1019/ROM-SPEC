# Full historical GSM8K and HumanEval regression through SGLang

Run this regression when G2 passes or when the result is needed for a specific quality decision. The full official historical suite measures the selected deployments on a familiar cohort. The independently selected IFEval workload supplies a separate quality endpoint.

The CPU preparation reproduced the exact prompt text and token hashes from both archived Phase I arms for all 1,319 GSM8K and 164 HumanEval IDs. The project uses Qwen3-8B BF16, the original no-thinking chat template, temperature zero, EOS IDs 151645 and 151643, and a 1,024-token generation cap. Both deployments receive the same 94 ordered batches, with 16 requests per full group. Response text for scoring is reconstructed from the generated IDs using the original decoder. The final EOS counts as a generated token.

Pass the two selected, completed Phase II load run IDs to preflight. The runner inherits their exact SGLang command, worker, attention and sampling backends, CUDA Graph choices, runtime switches, and GPU limits. It changes the loopback port and uses one common context large enough for every original prompt and cap. The maximum prompt is 433 tokens. The pinned worker needs two extra positions for its two length guards. EAGLE reserves the larger of top-k × steps and the physical draft width, so Q4 EAGLE-3 needs 1,461. A ROM/Native/DFlash pair needs 1,459. The client verifies runtime capacity and real graph replay when graph use is selected. An unexpected EOS, shorter length cap, changed input token count, failed request, or missing official ID prevents a complete result.

The archived benchmark interface is retained in the scoring files. The `target` alias identifies the selected control and the `rom` alias identifies the candidate. Each receipt explicitly names its deployment, so an EAGLE-3 or DFlash control remains labeled as that deployment in the results.

## Historical workload and reservation estimate

| Archived arm | Benchmark | Official requests | Prompt tokens | Generated tokens | EOS / length cap | Measured decode batch seconds |
|---|---|---:|---:|---:|---:|---:|
| Native target | GSM8K | 1,319 | 138,901 | 355,655 | 1,316 / 3 | 3,120.48 |
| Native target | HumanEval | 164 | 28,901 | 33,810 | 164 / 0 | 359.85 |
| Dynamic graph ROM v0 | GSM8K | 1,319 | 138,901 | 355,745 | 1,317 / 2 | 3,010.74 |
| Dynamic graph ROM v0 | HumanEval | 164 | 28,901 | 33,771 | 164 / 0 | 415.71 |

The two histories total 778,981 output tokens and about 115.1 minutes of measured decode batches. The native and ROM counts come from the exact sealed prediction files and match their score receipts. Planning from 150–300 output tok/s gives roughly 43–87 A40 minutes for both new SGLang arms plus startup. Different task output lengths and tail requests within each batch can change actual performance. This regression measures quality under the paired generation protocol.

The archived ROM record includes 19 one-second telemetry files with 3,840 samples and 3,244 nonzero-utilization samples. Busy median GPU utilization was 98% and peak device memory was 26,488 MiB. Those archives record utilization and memory, with no GPU clock fields. The CPU-verified example SGLang deployment receipts are on NVIDIA A40, driver 550.54.15, with observed startup SM and memory clocks at 1,740/7,250 MHz. Preflight embeds the selected deployments' actual pre/post clock rows and SHA-256 values along with the historical telemetry hashes. Each future registered GPU run retains its own paired wrapper snapshots.

The SGLang source pin is 0.5.12 at 127b9e3283f7c2a43234b852ff5c9f1796d53624. The verified client environment uses CPython 3.11.13, PyTorch 2.11.0+cu126 and Transformers 5.14.1. Original scoring uses the existing Python 3.12.12 environment and PyEryx 0.16.4 Wasmtime WASI. A CPU preflight runs the checksum-pinned canonical solution for HumanEval/0 through the original scorer. The scorer exposes no user host paths, network, or host callbacks. Candidate execution uses a 1.5-second call timeout, a 15-second per-suite deadline and a 128 MiB limit. The verified runtime cache is copied to an isolated temporary directory.

## Commands

Run from the Phase II worktree. The first command below is the CPU-qualified pairing and demonstrates the entrypoint. Replace the two load run IDs with the actual selected deployments before running the conditional regression. Use fresh output IDs. Register the two GPU and the final CPU run IDs centrally before invoking the wrapper.

```bash
source reproduce/env.sh
"$python" -m phase2.gsm_he_regression preflight \
    --control P2-R2-graph-eagle3-v2-s1-001 \
    --candidate P2-R2-graph-rom8-s1-001 \
    --out results/raw/P2-Q-gsm-he-preflight-001

"$python" -m phase2.gsm_he_regression_checks results/raw/P2-Q-gsm-he-preflight-001 \
    --receipt results/raw/P2-Q-gsm-he-preflight-001/cpu_checks.json

bash reproduce/run.sh gpu P2-Q-gsm-he-control-001 -m phase2.gsm_he_regression generate \
    --arm target --preflight results/raw/P2-Q-gsm-he-preflight-001

bash reproduce/run.sh gpu P2-Q-gsm-he-candidate-001 -m phase2.gsm_he_regression generate \
    --arm rom --preflight results/raw/P2-Q-gsm-he-preflight-001

bash reproduce/run.sh cpu P2-Q-gsm-he-score-001 -m phase2.gsm_he_regression_scoring \
    --preflight results/raw/P2-Q-gsm-he-preflight-001 \
    --control results/raw/P2-Q-gsm-he-control-001 \
    --candidate results/raw/P2-Q-gsm-he-candidate-001
```

Each GPU arm opens one dedicated local server and journals complete batches. Server readiness has an eight-minute bound and each full-batch HTTP response has a four-minute timeout. A failed arm preserves its completed batches and a failure receipt. A fresh registered run can copy its completed prefix using the same `generate` arguments plus `--resume results/raw/<inactive-prior-arm>`. The CPU scoring run uses only checksum-sealed predictions from both completed arms.

The CPU stage reuses the original GSM8K exact-rational and HumanEval WASI scorers. It reports per-task pass counts, prompt-paired gains and losses, exact output token agreement, the existing 20,000-resample paired interval, the original per-endpoint conservative lower bound, and a one-sided familywise exact lower bound over the two benchmarks at the −2 pp margin. The paired completion and stop ledgers remain available for every official ID. With 164 HumanEval prompts, zero discordance alone gives a conservative lower bound of about −2.22 pp per endpoint and −2.64 pp with the two-endpoint adjustment. This limits what an equal-score historical rerun can establish for the quality gate.

CPU proof is in `results/raw/P2-Q-gsm-he-cpu-preflight-005/`. It verifies the complete data identity, graph deployment fingerprints, expected contexts, EOS and cap semantics, full arm receipt rejection after modification, WASI witness, and the historical paired outcomes. Full SGLang generation and paired scoring for this new benchmark have not been dispatched.

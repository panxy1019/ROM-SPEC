# ROM-Spec A40 evaluation

## ICML next-stage snapshot

Use the independent repository at `/data/panxy/rom-spec/research/icml_next`.
`EXPERIMENT_REGISTRY.yaml` records fresh run IDs and commands, and
`EXPERIMENT_LOG.md` records outcomes. Each run wrapper stores the actual
command, code commit and resource status before it executes. GPU runs
acquire the same A40 lock as v0.

The new Qwen3-8B representation and width diagnostics use the development
cohort in `E3-Q8-development-split-001`, with native token provenance.
Their exact fit and comparison recipes are in `configs/`. Use the
archived outcomes to regenerate the paired tables and vector chart.
The manuscript development note in `reports/development_results.tex`
is compilable from the repository root after the figure in
`E5-Q8-representation-report-002` is available.

For SGLang qualification, the release/weight audits, private Python
dependencies, Ubuntu libraries, and CUDA and host compiler receipts are
recorded under the E1 runs. `reproduce/sglang-env.sh` is the serving-only
environment. The standard research environment remains available via
`reproduce/env.sh`. The private toolchain provides a verified C++20 path
for the SM86 RoPE extension using the existing CUDA driver. The
runtime exposes that compiler after the Torch and kernel imports.
The serving bootstrap selects the wheel's published
compiled RMSNorm path for all serving arms. Model HTTP endpoints bind
to loopback. Raw request/allocator traces and load tests use separate
run IDs. The protocol in `configs/serving_development_protocol.md`
defines the warmups, arrival traces and SLO goodput.

## Original v0 workflow

The original timing and downstream plan is at `runtime/predeclared/policy.json`. It pins the checkpoints and source files used by the primary comparison. The full GSM8K test split contains 1,319 tasks. HumanEval contains 164 tasks and uses pinned tests in a WASI sandbox. Both frozen arms render the same chat prompt, use greedy BF16 target inference and score completions under the same rubric. Task-level losslessness is assessed from both sealed prediction files and paired outcomes.

Run commands from `/data/panxy/rom-spec` after `source runtime/env.sh`. The original driver writes checkpoints to `results/predeclared/` and uses the project GPU lock. To render its latest sealed results, run:

```bash
export PYTHONPATH=/data/panxy/deim-anderson-20261202/runtime/science:$PYTHONPATH
.venv/bin/python -m benchmarks.report_rom
.venv/bin/python -m benchmarks.audit_targets
.venv/bin/python -m benchmarks.report_exploration
.venv/bin/python -m benchmarks.ledger
```

The Qwen3-8B tree certificate calibrates the scaled ROM using disjoint problem splits and a fixed 8,192-token shortlist. Its error target compares the shortlist winner with every token in the frozen FP32 head. The selected branch cutoff uses fit and calibration observations. The held-out report and GPU timing use different inputs. Exact verification runs once per planned tree and follows only the selected target path.

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python -m benchmarks.tree_calibration \
    --rom artifacts/qwen-scaled.pt --mode multiplicative \
    --archive artifacts/qwen-scaled-tree-cert-rank-routing.pt \
    --output results/paper_artifacts/tree_certificate_routing
CUDA_VISIBLE_DEVICES= .venv/bin/python -m benchmarks.select_tree_policy --rank-routing --wide-search \
    --certificate artifacts/qwen-scaled-tree-cert-rank-routing.pt \
    --output results/paper_artifacts/tree_certificate_routing
CUDA_VISIBLE_DEVICES= .venv/bin/python -m benchmarks.check_tree_certificate
```

The tree-policy output exposes each tested cutoff, protected depth, mean matched draft length, and planned query count. Logs and raw paired outputs preserve every timed run and indicate whether it finished. `runtime/certified-tree-study.sh` runs the ungated, strict-winner and cutoff-based variants after the pinned task study. `runtime/graph-tree-study.sh` tests compact and wide captured target shapes after checking cache reuse with an independent oracle. Both wait for the preceding live job and use `runtime/gpu.lock` for GPU execution.

The primary speed statistic is the median of interleaved paired wall-time ratios. It includes prefill, drafting, the projected head, target verification and cache management. Warmup and CUDA graph construction are recorded separately. Accepted draft counts exclude the guaranteed anchor, correction and bonus. Both batch totals and per-row averages are available. See `THEORY.md` for the sufficient margin condition and the assumptions behind problem-level coverage.

The query-capped full quality comparison uses the original sealed native predictions and records the exact decoder settings from the compiled timing arm. Its resumable entry point is `bash runtime/refined-quality.sh --timing /data/panxy/rom-spec/results/certified-tree/<sealed-timing-file>.json`. The paired capacity pilots use 12 and 28 target queries and are defined in `runtime/budgeted-tree-study.sh`. Run `bash runtime/recheck-qwen-budgeted.sh` for the original-cohort comparison. The sealed full-quality run uses the 28-query policy in `results/certified-tree/tree-budgeted-wide-b1.json`. Run the independent oracle and render the speed audit and conditional offline planning study with the following commands.

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python -m benchmarks.check_budgeted_tree
CUDA_VISIBLE_DEVICES= .venv/bin/python -m benchmarks.draft_potential
CUDA_VISIBLE_DEVICES= .venv/bin/python -m benchmarks.plan_budgeted_tree
.venv/bin/python -m benchmarks.report_draft_capacity
.venv/bin/python -m benchmarks.report_certified_tree
.venv/bin/python -m benchmarks.audit_refinement --figures
```

The Llama replication uses `runtime/transfer-certified-tree.sh` with its own ROM checkpoint, held-out states and certificate. The recurrent-closure pilot has a separate archive and reports matched lengths on the same aligned windows as the scaled Markov control.

The consolidated certificate and timing report is `results/paper_artifacts/rom_certified_refinement.md`. Its timing table identifies prompt offsets and links to the full paired records. The companion timing CSV records target graph mode, batch-summed acceptance and per-row acceptance. For Llama, `bash runtime/llama-graph-b1-refinement.sh` compares ROM-only graph replay with graph replay in both arms. The B=4 comparison is `bash runtime/llama-compact-holdout.sh`.

The 16/28-query policy uses a compiled candidate pool and certificate tail activity to select its scheduled target width. The policy manifest is `artifacts/qwen-adaptive-budget-cap16.json`. The corresponding eager and graph timings are run by `runtime/qwen-dynamic-budget.sh` and `runtime/qwen-dynamic-graph.sh`. The full graph comparison uses the sealed native predictions, the same policy and capture widths, and 1,536 KV slots for the frozen 1,024-token downstream budget.

```bash
bash runtime/refined-quality.sh \
  --timing results/certified-tree/tree-budgeted-dynamic16-28-graph-original-b1.json \
  --graph-quality-capacity 1536 \
  --output results/refined-quality/qwen8b-dynamic-graph
```

## Next-stage research snapshot

Work in the independent \`research/icml_next\` repository. The
\`ROM-Spec-v0\` tag pins the previous manuscript and evaluation inputs.
The active research goal, promotion criteria, and controls are recorded in
\`RESEARCH_GOAL.md\`. Each run in \`EXPERIMENT_REGISTRY.yaml\` has an
immutable \`results/raw/<run-id>\` receipt. Register a fresh run ID for a
repetition and retain the original output for comparison.

The frozen SGLang v0.5.12 source, original public checkpoint receipts, and
host-specific compiler setup are described in \`reports/serving_qualification.md\`
and under \`assets/serving\`. Load the engine with \`reproduce/sglang-env.sh\`.
The common serving workload, its fixed SLO, and the narrower fixed-cap
probe are specified in \`configs/serving_development_protocol.md\`.
The client records input and trace fingerprints, request timing, and
entire token continuations in each run. It runs locally against the
engine's HTTP interface. The stage profiler synchronizes on every
diagnostic boundary and records graph replay padding separately from
allocated verification slots.

The \`next_sglang_load_report\` module checks the complete request pairing,
compares same-family native arrivals, and exports serving tables, vector
figures, and a first-divergence audit. The \`next_sglang_state_audit\` joins
observed cache lineage to actual allocator events. The
\`next_sglang_load_prefix\` module recomputes exact observed prefixes in
BF16 and FP32. Graph probes and open-loop comparisons use distinct run
IDs. The A40 reservation ledger includes model loading and teardown.

## ROM-Spec v4 (Phase V)

Run the Phase V commands from the worktree at
`/data/panxy/rom-spec/research/rom_spec_v4`. The entry points under
`reproduce/` load the shared target environment through `reproduce/env.sh`.
Each registered run writes the exact command, code revision, status, wall time
and results in `results/raw/<run-id>/`. The runner reserves the A40 for GPU
jobs. Keep the original run directories and register a new ID for any repeat.

The sealed D20 data entry point is `P5-R4-full-d20-index-001/shared_data_index.json`
under `results/raw/`. Its cohorts identify the source Native trajectories,
the projected C2 arrays and the two teacher archives. With those archives in
place, `bash reproduce/phase5-full-d20.sh index` builds the D20 index.
The `fit independent`, `fit parallel` and `fit recursive` subcommands reproduce the corresponding
matched development fits from the recorded starting weights. The sealed
`P5-R5-complete-evidence-001/phase5_evidence.json` gives each selected deployment's
live flags, weight digests and exact serving receipts under `routes`. It also
records the measured quality bounds and the frozen BF16 target files.

D50 retains those exact D20 cohorts and adds 12 teacher shards from
`P5-R6-D50-corpus-001/corpus.jsonl`. The source recipe, corpus recipe and
teacher commands are registered in `EXPERIMENT_REGISTRY.yaml`. With the
sealed corpus and D20 prerequisites available, run these entry points from
separate shells or in the following order. The evaluation scripts wait for
their prerequisites. In separate shells the natural-arrival and 512-token
runs can enter the single-GPU queue as soon as development selection passes.

```bash
bash reproduce/phase5-d50-eagle.sh all
bash reproduce/run.sh cpu P5-R6-eagle-scaling-curves-001 -m phase5.learning_curves --stage scaling
bash reproduce/phase5-d50-acceptance.sh
bash reproduce/phase5-d50-late-eval.sh
bash reproduce/phase5-d50-natural.sh
bash reproduce/phase5-d50-evidence.sh
bash reproduce/phase5-true-long.sh
```

The pointwise confirmatory comparisons, long-output evidence and open-loop
comparisons have separate receipts under `results/raw/`.

| Receipt | Measurement |
| --- | --- |
| `P5-R6-eagle-scaling-acceptance-001/scaling_acceptance.json` | Same-prefix acceptance on the sealed 512-request cohort with source-document bootstrap |
| `P5-R6-eagle-scaling-curves-001/learning_curves.pdf` | Development learning curves from the two completed optimizer runs and their fixed late-offset cohort |
| `P5-R6-eagle-scaling-evidence-001/scaling_evidence.json` | Equal-update D20 and D50 training, selected weights, 512-token paired serving, work per verifier slot and development learning curves |
| `P5-R6-eagle-natural-pair-001/scaling_natural_comparison.json` | Same-shape D20 and D50 service on the frozen natural-EOS arrivals, with strong references, 1 s TTFT and 80 ms TPOT |
| `P5-R8-eos1024-pair-001/paired_horizons.json` | B4 on 32 source-disjoint requests whose archived Native continuations reached 1,024 tokens, with EOS enabled |
| `P5-R8-eos1024-first-divergence-001/first_divergence.json` | Frozen BF16 target replay at the first differing token on the common prefix, with full-vocabulary FP32 head readout |
| `P5-R6-eagle-d20-cache-002/cache_attribution.json` | Live cache and NVML at matching Q4 and Q6, with separate throughput ratios to the development-selected official EAGLE and full DSpark |
| `P5-R5-slo-attribution-001/slo_attribution.json` | First-token and per-token latency misses on the matched D20 natural-EOS requests, weighted by the reference output length |
| `P5-R7-recent-natural-pair-001/openloop_comparison.json` | Static, full-head and recent-vocabulary DSpark under the same natural arrival blocks |

Throughput uses complete client wall time. Compare SLO goodput using paired
arrival blocks and the quality contract recorded with each case. The long
fixed-output results record a separate subset that reaches the horizon
before Native EOS. Regenerate the separate Native-selected panel with the
registered `P5-R8-eos1024-panel-001` command before that replay.
The scaling learning curves describe development data.
The independent acceptance report supplies the held-out results.

### Phase V release verification

The A40 runs use the archived SGLang v0.5.12 overlay at
/data/panxy/rom-spec/research/rom_spec_v2/external/sglang-v0.5.12-dspark.
The backport README pins the upstream source commit and records the tracked
patch and plugin install. Phase V deployment and graph hooks are in the
current worktree. The shared environment recorded Python 3.11.13, PyTorch
2.11.0+cu126, Transformers 5.14.1, Triton 3.6.0 and driver 550.54.15.
To fingerprint the archived overlay, run this in its python directory.

~~~bash
find . -type f \( -name '*.py' -o -name '*.toml' \) -print0 \
  | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
~~~

The release fingerprint is
6743c8c093d958ef453c90c213f2373a4cc892e3aba017b6a42a5b778f7f396d.
The D20 evidence lists the runtime flags and files for each of the three
frozen deployments. The D50 scaling evidence lists both student checkpoint
paths and checksums. Use the registered R8 first-divergence command after
the EOS run to reproduce the numerical witness.

Run the following from the worktree root to check the archived release.

~~~bash
sha256sum -c <<'SUMS'
661d99403f60951c6e1a6baef44c68119349eb67fb7756336a96664bcf2b2790  results/raw/P5-R5-complete-evidence-001/phase5_evidence.json
05b0ef0a550cc19b37ced0d5a94a2ce7f1643a9f4780a45c8dbe04a42454e371  results/raw/P5-R5-complete-evidence-001/learning_curves.pdf
a3ea9ccdbb10a985106e26bdee24165487fd9ba690c74301483bfe195b31d6f3  results/raw/P5-R5-quality-finalists-001/finalist_quality.json
86e689373bb66d55d725eaa7e38621bde0a97a09f98a1a688497788790e8cc43  results/raw/P5-R6-D50-index-002/shared_data_index.json
a3748b2d5af8b7ca02f268b4d5bc9babee7ea1c9f149c1b317a12fd650fd3a47  results/raw/P5-R6-eagle-scaling-acceptance-001/scaling_acceptance.json
dea34ba6b7276cbd20078723dc0a5e16a8e2b745b51edc3f84ecf65cc20294cc  results/raw/P5-R6-eagle-scaling-curves-001/learning_curves.pdf
1e4e66724acb16b5029ae1d6a495f2ff6834225084434b093f6f52631f35c820  results/raw/P5-R6-eagle-scaling-evidence-001/scaling_evidence.json
7b96951dd1210c6045a66cc2d4fa185cfc1440861134bc8643afb0e5b90980ec  results/raw/P5-R6-eagle-natural-pair-001/scaling_natural_comparison.json
1a9793068f80f4a6c55fe29b6a682ab45b73c06f7da73528e7d5cf8a77299142  results/raw/P5-R6-eagle-scaling-long-pair-001/paired_horizons.json
eaa61a8dc4ff262d0df457701ca767274ae6e54959e492be26d6c3d5c604829c  results/raw/P5-R8-eos1024-pair-001/paired_horizons.json
57de7cefdba571ae0fb5de99276d073535660c4513217f69d6e197d4fb6b8c9c  results/raw/P5-R8-eos1024-first-divergence-001/first_divergence.json
SUMS
~~~

The D20 verifier can rebuild evidence from the sealed observed receipts.
For exact historical figure metadata, use the figure generator at the code
revision written with that run. The final verification reproduced the
scientific JSON and curve observations with the current code. It also
reproduced the D50 scaling, natural-arrival and both long-output JSON
reports byte for byte. See the [Phase V findings](reports/rom_spec_v4_results.md).

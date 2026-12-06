# ROM-Spec research artifacts

This repository archives the ROM-Spec speculative-decoding research from the initial benchmarks through Phase V. Phase V compares independent C2, POD-DSpark and POD-EAGLE-3 on a frozen BF16 Qwen3-8B target in SGLang.

The [Phase V report](reports/rom_spec_v4_results.md) records the final PARTIAL verdict. POD initialization improved matched-budget prediction, while DSpark led the measured end-to-end continuous-batching workloads.

## Browse the evidence

- [Method and experimental results](reports/rom_spec_v4_results.md), [experiment journal](EXPERIMENT_LOG.md), and [run registry](EXPERIMENT_REGISTRY.yaml).
- [ICML manuscript PDF](results/paper_artifacts/icml_latex/main.pdf), [LaTeX source bundle](results/paper_artifacts/icml_latex/rom_spec_icml_source.zip), and [consolidated paper tables](results/paper_artifacts/final_paper_tables.md).
- [Reproduction commands and environment](REPRODUCE.md), [D20 training index](results/raw/P5-R4-full-d20-index-001/shared_data_index.json.gz), and [D50 training index](results/raw/P5-R6-D50-index-002/shared_data_index.json.gz).
- [Long-output measurements](results/raw/P5-R8-eos1024-pair-001/paired_horizons.json) and [continuous batching measurements](results/raw/P5-R6-eagle-natural-pair-001/scaling_natural_comparison.json).

## Download the run archives

See the [versioned release](https://github.com/panxy1019/ROM-SPEC/releases/tag/rom-spec-v4-research) and the [archive checksums](SHA256SUMS).

| Archive | Contents |
| --- | --- |
| [rom-spec-phase1-results.tar.gz](https://github.com/panxy1019/ROM-SPEC/releases/download/rom-spec-v4-research/rom-spec-phase1-results.tar.gz) | Phase I source, benchmarking receipts and paper artifacts (1,361 files) |
| [rom-spec-icml-next-results.tar.gz](https://github.com/panxy1019/ROM-SPEC/releases/download/rom-spec-v4-research/rom-spec-icml-next-results.tar.gz) | Timing and paper-upgrade source, logs and per-run evidence (998 files) |
| [rom-spec-phase2-results.tar.gz](https://github.com/panxy1019/ROM-SPEC/releases/download/rom-spec-v4-research/rom-spec-phase2-results.tar.gz) | Phase II source, SGLang profiling, oracle diagnostics and tests (1,853 files) |
| [rom-spec-v2-results.tar.gz](https://github.com/panxy1019/ROM-SPEC/releases/download/rom-spec-v4-research/rom-spec-v2-results.tar.gz) | Context-conditioned source and experiments (1,037 files) |
| [rom-spec-v3-results.tar.gz](https://github.com/panxy1019/ROM-SPEC/releases/download/rom-spec-v4-research/rom-spec-v3-results.tar.gz) | Attention and KV-cache source and experiments (1,729 files) |
| [rom-spec-v4-results.tar.gz](https://github.com/panxy1019/ROM-SPEC/releases/download/rom-spec-v4-research/rom-spec-v4-results.tar.gz) | Three-route Phase V raw benchmarks, training indices and run receipts (4,458 files) |

Extract the v4 archive from the checkout root to restore the original paths under `results/raw`. Prior phase archives contain independent snapshots. Their `SOURCE_COMMIT.txt` files give the original research revisions.

The public data entry points are training indices, source receipts and corpus generation scripts. Corpus indexes contain request and source IDs with token digests. Upstream input dumps, model weights and intermediate feature and teacher tensor caches are held in the research environment.

The [publication inventory](PUBLICATION_CONTENTS.json) records file counts and publication transformations. File labels, target revisions and benchmark settings are preserved in the run records.

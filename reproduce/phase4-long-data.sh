#!/usr/bin/env bash
# Extra independent groups aimed at positions that the primary D1 length caps undersupply.
set -euo pipefail
cd "$(dirname "$0")/.."
base=results/raw/P4-R0-D1-corpus-001/corpus.jsonl
corpus=results/raw/P4-R2-D1L-corpus-001/corpus.jsonl
long=results/raw/P4-R2-D1L-generate-001/trajectories.jsonl
basis=results/raw/P4-R1-D1-bank-core-001/basis.pt
bash reproduce/run.sh cpu P4-R2-D1L-corpus-001 -m phase4.corpus --supplement-from "$base" --supplement-per-domain 400
bash reproduce/run.sh gpu P4-R2-D1L-generate-001 -m phase4.generate "$corpus" --train-to 1600
bash reproduce/run.sh gpu P4-R2-D1L-bank-001 -m phase4.teacher_bank "$long" --basis "$basis"
bash reproduce/run.sh cpu P4-R2-D1L-exposure-001 -m phase4.corpus_receipt "$long"

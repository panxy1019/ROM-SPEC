#!/usr/bin/env bash
# Supplement the existing shared archives with real late labels on unchanged observed training prefixes.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
corpus=P5-R4-D20-late-corpus-001
generation=P5-R4-D20-late-generate-001
shared=P5-R4-D20-late-dspark-001
bash reproduce/run.sh cpu "$corpus" -m phase5.late_trajectories
bash reproduce/run.sh gpu "$generation" -m phase4.generate "$raw/$corpus/corpus.jsonl" \
    --train-from 0 --train-to 256 --context-length 9216
inputs="$raw/$generation/trajectories.jsonl"
bash reproduce/run.sh gpu "$shared" -m phase5.teacher_capture "$inputs" \
    --capture-only --train-count 0 --dev-count 0 --training-extra 2 --token-budget 12288 \
    --context-basis "$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt"
bash reproduce/run.sh gpu P5-R4-D20-late-eagle-001 -m phase5.eagle_capture "$inputs" \
    --capture-only --shared "$raw/$shared" --token-budget 12288
bash reproduce/run.sh gpu P5-R4-D20-late-projected-001 -m phase4.teacher_bank "$inputs" \
    --basis "$raw/P4-R1-D1-bank-core-001/basis.pt" --prompt-history 2048 \
    --token-budget 12288 --batch 16 --shard-prompts 96

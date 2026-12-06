#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "$0")/.."
case "$#" in 0) ;;
  *) exit 2 ;;
esac
overlay=external/sglang-v0.5.12-dspark
candidate=results/raw/P3-R2-context-fit-4511/model/B3.pt
for ((i=0;i<120;i++)); do
    status=$(cat results/raw/P3-R0-dspark-eager-001/status 2>/dev/null) || status=planned
    case "$status" in passed|failed*|blocked*) break ;; esac
    sleep 12
done
bash reproduce/run.sh gpu P3-R4-profile-q6-001 -m phase3.serving_profile \
  --out results/raw/P3-R4-profile-q6-001 --overlay "$overlay"
bash reproduce/run.sh gpu P3-R4-profile-b3-001 -m phase3.serving_profile \
  --out results/raw/P3-R4-profile-b3-001 --overlay "$overlay" --checkpoint "$candidate"
ROM_V2_SGLANG_SOURCE="$(realpath "$overlay")" ROM_V2_CHECKPOINT="$(realpath "$candidate")" \
  bash reproduce/run.sh gpu P3-R4-lifecycle-b3-001 -m phase2.oracle_lifecycle \
  P2-R2-rom6-cumulative-n1-001 --selection results/raw/P2-R3-serving-selection-001/serving_selection.json

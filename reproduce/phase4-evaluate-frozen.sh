#!/usr/bin/env bash
# Once model and geometry are frozen, measure all formal endpoints on immutable panels.
set -euo pipefail
source "$(dirname "$0")/env.sh"
selection=results/raw/P4-R4-deployment-selection-001
attention_boot=results/raw/P4-R2-v3-AR2-compare-001/status
waiting() {
    local file=$1
    while [[ ! -f "$file" ]] || [[ "$(cat "$file")" != passed ]]; do
        if [[ -f "$file" ]] && grep -Eq 'failed_|blocked_|invalid' "$file"; then
            printf 'Prerequisite %s needs attention\n' "$file" >&2
            return 1
        fi
        sleep 12
    done
}
waiting "$selection/status"
waiting "$attention_boot"
core=results/raw/P4-R1-D1-bank-core-001
rest=results/raw/P4-R1-D1-bank-rest-001
rank=results/raw/P4-R4-dev-weights-001/dev_weight_selection.json
natural=results/raw/P3-R3-holdout-002/phase3_natural_arrivals.json
mapfile -t choices < <("$python" - "$selection/deployment_selection.json" "$rank" <<'PY'
import json
import sys
from benchmarks.paired_rom import file_digest
choice=json.load(open(sys.argv[1]))["selected"]
rows={r["label"]:r for r in json.load(open(sys.argv[2]))["ranking"]}
active=rows[choice["label"]]
assert file_digest(choice["checkpoint"])==choice["sha256"]==active["sha256"]
print(choice["checkpoint"])
print(*choice["tree"])
print(f"v3={choice['checkpoint']}")
suffix="Long" if "Long" in active["label"] else ""
c2=f"C2r{active['rank']}{suffix}"
for arm in ("Q6","A0FT","B3",c2 if c2 in rows else "C2r256",f"A4r{active['rank']}{suffix}","C3r256"):
    if arm in rows:
        row=rows[arm]
        assert file_digest(row["path"])==row["sha256"]
        print(f"{arm}={row['path']}")
PY
)
[[ "${#choices[@]}" -ge 8 ]] || exit 4
checkpoint="${choices[0]}"
read -r depth lanes q <<< "${choices[1]}"
shape="${depth}x${lanes}x${q}"
bash reproduce/run.sh gpu P4-R5-confirm-001 -m phase4.qualify --split confirm \
    --bank "$core" "$rest" --basis "$core/basis.pt" --candidate v3 --checkpoints "${choices[@]:2}" \
    --shapes "$shape" --oracle --ablations
bash reproduce/run.sh gpu P4-R5-live-profile-001 -m phase3.serving_profile --widths 1 4 16 \
    --out results/raw/P4-R5-live-profile-001 --overlay external/sglang-v0.5.12-dspark \
    --v3-checkpoint "$checkpoint" --v3-tree "$depth" "$lanes" "$q"
bash reproduce/run.sh gpu P4-R5-cache-recompute-001 -m phase4.cache_cost \
    "$selection/deployment_selection.json" --bank "$core" --basis "$core/basis.pt"
bash reproduce/run.sh gpu P4-R5-stopping-001 -m phase4.stopping --overlay external/sglang-v0.5.12-dspark \
    --v3-checkpoint "$checkpoint" --v3-tree "$depth" "$lanes" "$q"
bash reproduce/phase4-serving-final.sh "$checkpoint" "$depth" "$lanes" "$q"
declare -a fixed=() natural_results=() mixed=() horizon=()
for arm in native rom rom_ft dflash eagle3 dspark v3; do
    serve="results/raw/P4-R5-serve-$arm-001"
    fixed+=("$arm=$serve/fixed")
    natural_results+=("$arm=$serve/natural")
    mixed+=("$arm=$serve/mixed")
    horizon+=("$arm=results/raw/P4-R5-long-$arm-001")
done
bash reproduce/run.sh cpu P4-R5-fixed-comparison-001 -m phase3.serve_compare report \
    --protocol fixed --candidate v3 "${fixed[@]}"
bash reproduce/run.sh cpu P4-R5-natural-comparison-001 -m phase3.serve_compare report \
    --protocol natural --candidate v3 --traces "$natural" "${natural_results[@]}"
bash reproduce/run.sh cpu P4-R5-mixed-comparison-001 -m phase3.serve_compare report \
    --protocol mixed --candidate v3 --traces results/raw/P4-R3-mixed-panel-001/mixed_arrivals.json "${mixed[@]}"
bash reproduce/run.sh cpu P4-R5-ifeval-001 -m phase3.ifeval_score \
    --candidate v3 --traces "$natural" "${natural_results[@]}"
bash reproduce/run.sh cpu P4-R5-horizon-comparison-001 -m phase4.horizon_report \
    --candidate v3 "${horizon[@]}"
bash reproduce/run.sh gpu P4-R5-decision-witness-002 -m phase4.first_divergence \
    results/raw/P4-R5-long-v3-001 results/raw/P4-R5-long-native-001 --checkpoint "$checkpoint"

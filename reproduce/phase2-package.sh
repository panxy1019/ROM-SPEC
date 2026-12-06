#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source reproduce/env.sh
release=results/phase2-release
manifest=reproduce/phase2-evidence-files.txt
test -s reports/phase2/FINAL_GO_NO_GO.md
git diff --quiet -- phase2 benchmarks src reproduce configs reports/phase2 EXPERIMENT_REGISTRY.yaml
git diff --cached --quiet -- phase2 benchmarks src reproduce configs reports/phase2 EXPERIMENT_REGISTRY.yaml
mkdir -p "$release"
"$python" -m phase2.experiment_index --output "$release/experiment_index.json"
"$python" -c 'import json,sys; x=json.load(open(sys.argv[1])); sys.exit("Active experiment IDs: "+repr(x["active"]) if x["active"] else 0)' "$release/experiment_index.json"
mapfile -t evidence < "$manifest"
"$python" -m phase2.package_evidence --out "$release/rom_spec_phase2.zip" --evidence "${evidence[@]}"
(
    cd "$release"
    sha256sum rom_spec_phase2.zip > rom_spec_phase2.zip.sha256
    sha256sum -c rom_spec_phase2.zip.sha256
)

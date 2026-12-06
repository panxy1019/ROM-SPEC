#!/usr/bin/env bash
# Optional diagnostic on the separate upstream engine, outside the main matrix.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
fa3_id="${1:-P3-O1-native-fa3-001}"
bash reproduce/run.sh gpu "$fa3_id" -c \
  'import os; os.execvp("bash", ["bash", "-c", "source reproduce/phase3-native-dspark-env.sh && exec \"$python\" -m phase3.native_fa3_probe"])'
bash reproduce/run.sh gpu P3-O1-native-static-sps-001 -m phase3.native_dspark_trial static --calibrate
bash reproduce/run.sh gpu P3-O1-native-compact-sps-001 -m phase3.native_dspark_trial compact --calibrate \
  --sps results/raw/P3-O1-native-static-sps-001/sps.json
bash reproduce/run.sh gpu P3-O1-native-compact-001 -m phase3.native_dspark_trial compact \
  --sps results/raw/P3-O1-native-compact-sps-001/sps.json

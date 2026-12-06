#!/usr/bin/env bash
# Record one immutable run under the independent snapshot.
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
resource=$1
run=$2
shift 2
[[ "$run" =~ ^[A-Za-z0-9_-]+$ ]]
grep -qFx "  - id: $run" EXPERIMENT_REGISTRY.yaml
out="$research/results/raw/$run"
if [[ -v ROM_PHASE2_RESUME_WAITING && "$ROM_PHASE2_RESUME_WAITING" == 1 ]]; then
    [[ "$resource" == gpu && "$(cat "$out/status")" == waiting_for_a40 ]]
    [[ ! -e "$out/code_commit.txt" && ! -e "$out/wall_seconds" ]]
    cmp -s "$out/command.txt" <(printf '%q ' "$python" "$@"; printf '\n')
    printf '%s\n' "$(date -u +%FT%TZ)" >> "$out/wait_migrations.txt"
else
    mkdir "$out"
    git rev-parse HEAD > "$out/registered_code_commit.txt"
    printf '%q ' "$python" "$@" > "$out/command.txt"
    printf '\n' >> "$out/command.txt"
fi
exec > >(tee -a "$out/run.log") 2>&1
export ROM_NEXT_RUN="$out"

note() {
    printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$run" "$1" | tee -a "$research/EXPERIMENT_LOG.md"
    printf '%s\n' "$1" > "$out/status.new"
    mv "$out/status.new" "$out/status"
}
note planned
if [[ "$resource" == gpu ]]; then
    export CUDA_VISIBLE_DEVICES=0
    exec 8>>"$project/runtime/gpu.lock"
    note waiting_for_a40
    "$python" reproduce/phase5_gpu_queue.py 8
    # The project lock covers its own jobs. A separate project may occupy the same GPU.
    for grace in 1 2 3; do
        [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || break
        sleep 2
    done
    if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
        note blocked_gpu_in_use
        exit 75
    fi
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv > "$out/gpu_before.csv"
elif [[ "$resource" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=
else
    note invalidated_resource
    exit 2
fi
git rev-parse HEAD > "$out/code_commit.txt"
start=$(date +%s)
note running
rc=0
"$python" -u "$@" || rc=$?
printf '%s\n' "$(( $(date +%s) - start ))" > "$out/wall_seconds"
if [[ "$resource" == gpu ]]; then
    nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,temperature.gpu --format=csv > "$out/gpu_after.csv"
fi
if [[ "$rc" == 0 ]]; then
    note passed
else
    note "failed_exit_$rc"
fi
exit "$rc"

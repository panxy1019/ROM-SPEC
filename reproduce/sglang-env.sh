#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export ROM_SGLANG_ROOT="$research/assets/serving/sglang-v0.5.12"
sgl_deps="$ROM_SGLANG_ROOT/deps"
for receipt in deps-verified.json deps-local.json; do
    record="$ROM_SGLANG_ROOT/$receipt"
    if [[ -f "$record" ]]; then
        installed=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifact_root"])' "$record")
        if [[ -d "$installed" ]]; then sgl_deps="$installed"; fi
    fi
done
export LD_LIBRARY_PATH="$ROM_SGLANG_ROOT/ubuntu-focal/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sgl_extra=""
for record in "$ROM_SGLANG_ROOT"/secondary-imports/*.json; do
    if [[ ! -f "$record" ]]; then continue; fi
    path=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifact_root"])' "$record")
    if [[ -d "$path" ]]; then sgl_extra="$sgl_extra:$path"; fi
done
sgl_local=/tmp/rom-spec-icml-next-sglang
sgl_source="${ROM_V2_SGLANG_SOURCE:-$ROM_SGLANG_ROOT/source}"
test -d "$sgl_source/python/sglang"
export PYTHONPATH="$sgl_source/python:$sgl_deps:$ROM_SGLANG_ROOT/site$sgl_extra:$PYTHONPATH"
export PYTHONFAULTHANDLER=1
export PIP_CACHE_DIR="$research/assets/cache/pip"
export FLASHINFER_WORKSPACE_BASE="$research/assets/cache/flashinfer"
export SGLANG_ENABLE_GRPC=0
# ServerArgs validates the gRPC port even with the companion service disabled.
export SGLANG_GRPC_PORT=45731
export PYTHONPATH="$research/reproduce/plugins:$PYTHONPATH"
if [[ ${ROM_NEXT_LOAD_SERVING_PLUGIN:-0} == 1 ]]; then
    export SGLANG_PLUGINS=rom_serving_compat,rom_spec_icml
else
    export SGLANG_PLUGINS=rom_serving_compat
fi
if [[ -n "${ROM_NEXT_LIFECYCLE:-}" ]]; then
    export SGLANG_PLUGINS="$SGLANG_PLUGINS,rom_lifecycle"
fi
if [[ -n "${ROM_NEXT_SERVING_PROFILE:-}" ]]; then
    export SGLANG_PLUGINS="$SGLANG_PLUGINS,rom_profile"
fi
if [[ -n "${ROM_PHASE2_PLUGINS:-}" ]]; then
    export SGLANG_PLUGINS="$SGLANG_PLUGINS,$ROM_PHASE2_PLUGINS"
fi
if [[ -f "$sgl_local/cuda-focal/verified.json" ]]; then
    export ROM_NEXT_CUDA_RECEIPT="$sgl_local/cuda-focal/verified.json"
fi

if [[ "${ROM_V2_DSPARK_STATIC:-0}" == 1 ]]; then
    export PYTHONPATH="$research/reproduce/dspark_backport:$PYTHONPATH"
    export SGLANG_PLUGINS="$SGLANG_PLUGINS,rom_dspark_backport"
    export SGLANG_EXTERNAL_MODEL_PACKAGE=dspark_backport
    export SGLANG_RAGGED_VERIFY_MODE=static
fi

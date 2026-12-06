#!/usr/bin/env bash
# Separate, plugin-free upstream v0.5.16 probe. Never source for the main matrix.
source "$(dirname -- "${BASH_SOURCE[0]}")/sglang-env.sh"
native="$research/external/native-sglang-v0.5.16"
site="$research/external/native-dspark-site"
test -d "$native/python/sglang" && test -d "$site"
if [[ -s "${ROM_NEXT_CUDA_RECEIPT:-}" ]]; then
    cuda_home=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_home"])' "$ROM_NEXT_CUDA_RECEIPT")
    if [[ -x "$cuda_home/bin/nvcc" ]]; then
        export CUDA_HOME="$cuda_home"
        export PATH="$CUDA_HOME/bin:$PATH"
    fi
fi
export PYTHONPATH="$research/reproduce/native_diagnostic_preload:$native/python:$site:$PYTHONPATH"
export ROM_PHASE3_NATIVE_ARROW_PRELOAD=1
export SGLANG_PLUGINS=rom_phase3_no_plugins
if [[ -x /data/limuqing-vllm-venv/bin/ninja ]]; then
    export PATH="/data/limuqing-vllm-venv/bin:$PATH"
fi
unset SGLANG_EXTERNAL_MODEL_PACKAGE
export SGLANG_USE_SGL_FA3_KERNEL=1
# Do not shadow CUDA 12.6 runtime/cooperative-groups headers with wheel CUDA 12.4.
cublas_include="$project/.venv/lib/python3.11/site-packages/nvidia/cublas/include"
if [[ -f "$cublas_include/cublasLt.h" ]]; then
    export CPATH="$cublas_include${CPATH:+:$CPATH}"
fi
curand_include="$project/.venv/lib/python3.11/site-packages/nvidia/curand/include"
if [[ -f "$curand_include/curand_kernel.h" ]]; then
    export CPATH="$curand_include${CPATH:+:$CPATH}"
fi
# Existing focal GCC 10 supports C++20 without the system GCC 11 glibc mismatch.
host_cxx=/tmp/rom-spec-icml-next-sglang/gcc-focal/compiler/usr/bin/g++-10
if [[ -x "$host_cxx" ]]; then
    export CXX="$host_cxx"
    export CUDAHOSTCXX="$host_cxx"
    export NVCC_PREPEND_FLAGS="-ccbin=$host_cxx${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"
fi
export FLASHINFER_WORKSPACE_BASE="$research/assets/cache/flashinfer-phase3-native"
# Native HTTP-only diagnostic must not inherit the Phase II gRPC placeholder.
unset SGLANG_GRPC_PORT SGLANG_ENABLE_GRPC

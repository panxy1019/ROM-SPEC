#!/usr/bin/env bash
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
research=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$research"
export PYTHONPATH="/data/limuqing-vllm-venv/lib/python3.11/site-packages"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HOME="$research/assets/huggingface" XDG_CACHE_HOME="$research/assets/cache"
export TORCHINDUCTOR_CACHE_DIR="$project/runtime/inductor" TRITON_CACHE_DIR="$project/runtime/triton"
export TMPDIR="$research/assets/tmp"
mkdir -p "$TMPDIR" "$research/runtime/tmp"
python="$project/.venv/bin/python"

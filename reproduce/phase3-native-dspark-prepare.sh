#!/usr/bin/env bash
# Use exact public wheels in an isolated local site; do not touch the paired runtime.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source reproduce/env.sh
wheelhouse="$research/external/native-dspark-wheelhouse"
site=/tmp/rom-spec-phase3-native-site-v0516
scratch=/tmp/rom-spec-phase3-native-pip-v0516
pypi=(apache_tvm_ffi-0.1.11-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
      flashinfer_python-0.6.14-py3-none-any.whl transformers-5.12.1-py3-none-any.whl)
wheel=sglang_kernel-0.4.5+cu129-cp310-abi3-manylinux2014_x86_64.whl
cd "$wheelhouse"
for ((i=0;i<125;i++)); do
    [[ ! -s "$wheel" ]] || break
    sleep 8
done
test -s "$wheel"
sha256sum -c <<'EOF'
aa09af4599121558f813e7089caa9d4ff43e7a31b3794c0e48523085484484f6  sglang_kernel-0.4.5+cu129-cp310-abi3-manylinux2014_x86_64.whl
87f84e7c2393fadac340fd179a631a697effe54d7317b2543e0930452a0a673d  apache_tvm_ffi-0.1.11-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
d124369346a3d48eac67e31c42f7a3c813bcc0abc10e2e36db413b7b3dfd97df  flashinfer_python-0.6.14-py3-none-any.whl
2a5e109d2021265df7098ffbb738295acaf5ad256f12cbc586db2ea4dcbb1a8a  transformers-5.12.1-py3-none-any.whl
EOF
mkdir -p "$site" "$scratch"
TMPDIR="$scratch" "$python" -m pip install --no-deps --no-index --no-compile \
    --disable-pip-version-check --target "$site" "${pypi[@]}" "$wheel"
cd "$research"
if [[ ! -e external/native-dspark-site ]]; then ln -s "$site" external/native-dspark-site; fi
bash reproduce/phase3-native-dspark-qualification.sh

# SGLang v0.5.12 static DSpark backport

Apply `sglang-v0.5.12-dspark.patch` to an isolated Phase III copy of SGLang commit `127b9e3283f7c2a43234b852ff5c9f1796d53624`. The patch adds hooks to the existing DFlash worker for the draft query width, runner setup, and proposal. The plugin registers the `DSPARK` algorithm and uses the unchanged target verifier and KV commit. The model evaluates all seven bidirectional draft positions, starts the vanilla Markov walk from the known anchor, and submits the anchor plus seven candidates to the full-vocabulary target verifier. CUDA Graph captures both the proposal and the target verify forward. The greedy restriction matches the Phase III quality contract. [Native DSpark model and proposal source](https://github.com/sgl-project/sglang/tree/fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1/python/sglang/srt/speculative/dspark_components)

The backport shares the frozen target embedding and LM head as upstream SGLang does. Before the first GPU run, check they match the official draft tensors bit-for-bit. The primary weight digest and config checks are in the reference runner. The backport loads both required Markov tensors and uses all draft positions. Static verify uses the full block every round, as in the upstream static mode. Workload-adaptive confidence scheduling and the newer overlap worker are outside this configuration. Report its results as `DSPARK static / v0.5.12 backport`.

## Prepare and launch

`sglang_source` refers to the isolated v0.5.12 source copy. `backport` refers to this directory on the GPU host. Start in the known Phase II SGLang environment for CUDA, inherited packages, and glibc, with separate output and artifact paths for Phase III.

```bash
git -C "$sglang_source" apply --check "$backport/sglang-v0.5.12-dspark.patch"
git -C "$sglang_source" apply "$backport/sglang-v0.5.12-dspark.patch"

export PYTHONPATH="$sglang_source/python:$backport:$PYTHONPATH"
export SGLANG_PLUGINS=rom_serving_compat,rom_dspark_backport
export SGLANG_EXTERNAL_MODEL_PACKAGE=dspark_backport
export SGLANG_RAGGED_VERIFY_MODE=static

"$python" "$backport/check_shared_weights.py" --target "$target" --draft "$draft"
"$python" -c 'from sglang.srt.plugins import load_plugins; load_plugins(); from sglang.srt.speculative.spec_info import SpeculativeAlgorithm; from sglang.srt.models.registry import ModelRegistry; assert SpeculativeAlgorithm.from_string("DSPARK").is_dflash(); assert "Qwen3DSparkModel" in ModelRegistry.get_supported_archs()'

"$python" -m sglang.launch_server \
  --model-path "$target" --speculative-draft-model-path "$draft" \
  --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 \
  --device cuda --dtype bfloat16 --attention-backend triton \
  --speculative-draft-attention-backend triton --sampling-backend pytorch \
  --context-length 2048 --mem-fraction-static 0.60 --max-running-requests 16 \
  --disable-radix-cache --disable-piecewise-cuda-graph \
  --cuda-graph-max-bs 16 --cuda-graph-bs 1 2 4 8 16 \
  --host 127.0.0.1 --port "$port"
```

Use the frozen tokenized Phase II inputs and temperature 0. Verify that target forwards use CUDA Graph, then replay the same small panel with `--disable-cuda-graph` and compare outputs and acceptance counts. Compare both with the isolated same-source native AR arm. Keep any same-prefix BF16 near-tie diagnostics with the run receipt before using the speed measurements.

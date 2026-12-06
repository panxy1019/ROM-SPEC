## Direct comparisons through Hugging Face `model.generate()`

All three target-only controls use the public Transformers generation loop, the frozen target, greedy decoding, SDPA, and a 32-token fixed output. HF eager uses the model’s default dynamic cache. The static eager control and graph control share one preallocated 512-position cache. The graph adapter replays the same target backbone for width-one decode using generation’s position IDs and attention mask. The output head, token choice and loop run through Transformers in all three. ROM uses the compiled dynamic 16/28 policy and its own tree verifier. Prefill, token selection and Python control flow are timed; model loading, compilation, graph capture and the warm-up group are excluded. Baseline comparison through the shared verifier is reported separately.

There are eight GSM8K and eight HumanEval inputs per model at offsets 48–55 per task. Each group receives all four arms in a balanced rotating order. Each B=1 cell has 16 groups; each B=4 cell has four. All four arms of a group have equal generated token counts. The ROM measurement is shared across the three paired comparisons within a group. The column labeled IQR is between-group variation. Intervals in the CSV use a prompt-group bootstrap stratified by task (20,000 draws) and are especially coarse at B=4. Each nonprefill graph replay is counted; the script verifies 31 replays per 32-token completion.

| Model | B | HF control | HF tok/s | ROM tok/s | Paired speedup [IQR] |
|---|---:|---|---:|---:|---:|
| Qwen3-8B | 1 | HF eager, default cache | 28.08 | 54.23 | 1.935 [1.723, 2.418] |
| Qwen3-8B | 1 | HF eager, static cache | 25.44 | 54.23 | 2.138 [1.900, 2.619] |
| Qwen3-8B | 1 | HF graph, static cache | 32.88 | 54.23 | 1.653 [1.473, 2.029] |
| Qwen3-8B | 4 | HF eager, default cache | 96.20 | 136.01 | 1.435 [1.353, 1.478] |
| Qwen3-8B | 4 | HF eager, static cache | 94.74 | 136.01 | 1.449 [1.372, 1.492] |
| Qwen3-8B | 4 | HF graph, static cache | 109.80 | 136.01 | 1.250 [1.201, 1.271] |
| Llama-3.1-8B | 1 | HF eager, default cache | 35.50 | 65.85 | 1.851 [1.482, 2.089] |
| Llama-3.1-8B | 1 | HF eager, static cache | 32.91 | 65.85 | 2.001 [1.590, 2.255] |
| Llama-3.1-8B | 1 | HF graph, static cache | 35.47 | 65.85 | 1.861 [1.473, 2.097] |
| Llama-3.1-8B | 4 | HF eager, default cache | 123.66 | 141.40 | 1.167 [1.130, 1.202] |
| Llama-3.1-8B | 4 | HF eager, static cache | 111.85 | 141.40 | 1.274 [1.247, 1.315] |
| Llama-3.1-8B | 4 | HF graph, static cache | 119.49 | 141.40 | 1.194 [1.168, 1.230] |
| Qwen3-14B | 1 | HF eager, default cache | 19.74 | 26.31 | 1.331 [1.158, 1.617] |
| Qwen3-14B | 1 | HF eager, static cache | 18.68 | 26.31 | 1.411 [1.222, 1.710] |
| Qwen3-14B | 1 | HF graph, static cache | 19.96 | 26.31 | 1.318 [1.145, 1.606] |
| Qwen3-14B | 4 | HF eager, default cache | 69.86 | 68.31 | 0.982 [0.941, 1.048] |
| Qwen3-14B | 4 | HF eager, static cache | 64.66 | 68.31 | 1.056 [1.024, 1.121] |
| Qwen3-14B | 4 | HF graph, static cache | 68.27 | 68.31 | 0.999 [0.968, 1.061] |


### Static eager and CUDA graph agreement under public generation

Both arms use the same HF generation loop, weights, static cache capacity and prompt. The counts below compare emitted IDs at 32 output positions per prompt.

| Target | B | Identical completions | Identical token positions |
|---|---:|---:|---:|
| Qwen3-8B | 1 | 16/16 | 512/512 |
| Qwen3-8B | 4 | 16/16 | 512/512 |
| Llama-3.1-8B | 1 | 16/16 | 512/512 |
| Llama-3.1-8B | 4 | 16/16 | 512/512 |
| Qwen3-14B | 1 | 16/16 | 512/512 |
| Qwen3-14B | 4 | 16/16 | 512/512 |

[Machine-readable table](final_public_hf.csv) · [Vector figure](final_public_hf.svg) · [Benchmark implementation](../../benchmarks/final_public_hf.py)

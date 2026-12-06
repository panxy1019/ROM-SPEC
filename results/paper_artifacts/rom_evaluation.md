# Predeclared ROM evaluation

The ROM uses a rank-128 basis on final-layer states, SwiGLU dynamics, a float32 full vocabulary head, K=4, tree verification, and an adaptive numeric margin of 0.25. The margin is an empirical heuristic. The target verifies each committed token.

The paired timing uses 12 prompts per domain, 48 fixed generated tokens, and 2 AB/BA repeats. Downstream uses B=16 with independent EOS stopping and a 1024-token GSM8K and 1024-token HumanEval budget.

NVIDIA board busy percentages are sampled across locked subprocesses, including model load and warmup. Decoder row-slot fill uses active and scheduled slots. Kernel-level SM warp occupancy is unavailable.

## Paired performance

| Model | Dataset | B | Prompts | Speedup median [Q1,Q3] | Target tok/s | ROM tok/s | Exact tokens | Exact sequences | Match / emitted | Draft incl head / target step median [Q1,Q3] | Target / ROM peak GiB | Verify slot fill target / ROM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | GSM8K | 1 | 12 | 1.149 [1.104, 1.193] | 25.3 | 29.1 | 878/1152 | 16/24 | 198/1152 | 0.049 [0.048, 0.050] | 15.42 / 15.42 | 1.000 / 1.000 |
| Qwen3-8B | GSM8K + HumanEval | 1 | 24 | 1.149 [1.087, 1.196] | 25.3 | 29.0 | 1940/2304 | 38/48 | 396/2304 | 0.049 [0.049, 0.050] | 15.46 / 15.46 | 1.000 / 1.000 |
| Qwen3-8B | HumanEval | 1 | 12 | 1.150 [1.057, 1.202] | 25.4 | 28.9 | 1062/1152 | 22/24 | 198/1152 | 0.049 [0.049, 0.049] | 15.46 / 15.46 | 1.000 / 1.000 |
| Qwen3-8B | MT-Bench | 1 | 12 | 1.041 [1.023, 1.068] | 25.3 | 26.5 | 2040/2304 | 40/48 | 208/2304 | 0.050 [0.050, 0.050] | 15.43 / 15.43 | 1.000 / 1.000 |
| Qwen3-8B | GSM8K | 4 | 12 | 1.008 [0.970, 1.030] | 97.6 | 97.6 | 882/1152 | 16/24 | 184/1152 | 0.098 [0.098, 0.099] | 15.54 / 15.54 | 1.000 / 0.850 |
| Qwen3-8B | GSM8K + HumanEval | 4 | 24 | 0.986 [0.957, 1.038] | 97.0 | 96.6 | 1852/2304 | 34/48 | 382/2304 | 0.098 [0.098, 0.099] | 15.71 / 15.71 | 1.000 / 0.857 |
| Qwen3-8B | HumanEval | 4 | 12 | 0.964 [0.950, 1.048] | 96.3 | 95.6 | 970/1152 | 18/24 | 198/1152 | 0.100 [0.099, 0.101] | 15.71 / 15.71 | 1.000 / 0.864 |
| Qwen3-8B | MT-Bench | 4 | 12 | 0.924 [0.921, 0.944] | 97.8 | 91.2 | 2000/2304 | 34/48 | 212/2304 | 0.099 [0.098, 0.100] | 15.59 / 15.59 | 1.000 / 0.873 |
| Meta-Llama-3.1-8B-Instruct | GSM8K | 1 | 12 | 1.127 [1.023, 1.338] | 33.9 | 40.0 | 944/1152 | 16/24 | 252/1152 | 0.067 [0.065, 0.069] | 15.10 / 15.10 | 1.000 / 1.000 |
| Meta-Llama-3.1-8B-Instruct | GSM8K + HumanEval | 1 | 24 | 1.163 [1.029, 1.338] | 33.8 | 40.2 | 2016/2304 | 34/48 | 518/2304 | 0.064 [0.064, 0.066] | 15.14 / 15.14 | 1.000 / 1.000 |
| Meta-Llama-3.1-8B-Instruct | HumanEval | 1 | 12 | 1.165 [1.128, 1.317] | 33.7 | 40.3 | 1072/1152 | 18/24 | 266/1152 | 0.064 [0.064, 0.064] | 15.14 / 15.14 | 1.000 / 1.000 |
| Meta-Llama-3.1-8B-Instruct | MT-Bench | 1 | 12 | 0.981 [0.951, 1.007] | 33.8 | 33.1 | 2148/2304 | 38/48 | 140/2304 | 0.064 [0.064, 0.065] | 15.12 / 15.12 | 1.000 / 1.000 |
| Meta-Llama-3.1-8B-Instruct | GSM8K | 4 | 12 | 0.905 [0.896, 0.925] | 123.6 | 112.5 | 998/1152 | 20/24 | 240/1152 | 0.120 [0.120, 0.121] | 15.22 / 15.22 | 1.000 / 0.793 |
| Meta-Llama-3.1-8B-Instruct | GSM8K + HumanEval | 4 | 24 | 0.943 [0.906, 0.977] | 120.6 | 114.4 | 2026/2304 | 40/48 | 512/2304 | 0.121 [0.120, 0.123] | 15.36 / 15.36 | 1.000 / 0.819 |
| Meta-Llama-3.1-8B-Instruct | HumanEval | 4 | 12 | 0.978 [0.958, 1.025] | 117.8 | 116.4 | 1028/1152 | 20/24 | 272/1152 | 0.122 [0.121, 0.123] | 15.36 / 15.36 | 1.000 / 0.847 |
| Meta-Llama-3.1-8B-Instruct | MT-Bench | 4 | 12 | 0.874 [0.860, 0.884] | 122.2 | 106.8 | 2120/2304 | 38/48 | 136/2304 | 0.123 [0.122, 0.125] | 15.28 / 15.28 | 1.000 / 0.917 |
| Qwen3-14B | GSM8K | 1 | 12 | 1.166 [1.104, 1.203] | 19.2 | 22.2 | 882/1152 | 18/24 | 210/1152 | 0.036 [0.036, 0.037] | 27.68 / 27.68 | 1.000 / 1.000 |
| Qwen3-14B | GSM8K + HumanEval | 1 | 24 | 1.166 [1.099, 1.223] | 19.1 | 22.3 | 2034/2304 | 42/48 | 436/2304 | 0.038 [0.037, 0.038] | 27.73 / 27.73 | 1.000 / 1.000 |
| Qwen3-14B | HumanEval | 1 | 12 | 1.176 [1.099, 1.264] | 19.0 | 22.4 | 1152/1152 | 24/24 | 226/1152 | 0.038 [0.038, 0.038] | 27.73 / 27.73 | 1.000 / 1.000 |
| Qwen3-14B | MT-Bench | 1 | 12 | 1.030 [0.991, 1.057] | 19.1 | 19.6 | 2166/2304 | 32/48 | 168/2304 | 0.035 [0.035, 0.036] | 27.69 / 27.69 | 1.000 / 1.000 |
| Qwen3-14B | GSM8K | 4 | 12 | 0.928 [0.927, 0.973] | 70.0 | 66.4 | 844/1152 | 14/24 | 220/1152 | 0.071 [0.070, 0.072] | 27.82 / 27.84 | 1.000 / 0.810 |
| Qwen3-14B | GSM8K + HumanEval | 4 | 24 | 0.930 [0.927, 0.989] | 68.3 | 64.7 | 1996/2304 | 38/48 | 446/2304 | 0.071 [0.069, 0.073] | 28.03 / 28.03 | 1.000 / 0.814 |
| Qwen3-14B | HumanEval | 4 | 12 | 0.932 [0.924, 0.975] | 66.7 | 63.1 | 1152/1152 | 24/24 | 226/1152 | 0.070 [0.069, 0.071] | 28.03 / 28.03 | 1.000 / 0.818 |
| Qwen3-14B | MT-Bench | 4 | 12 | 0.912 [0.910, 0.913] | 70.5 | 63.9 | 1926/2304 | 30/48 | 166/2304 | 0.072 [0.071, 0.073] | 27.87 / 27.87 | 1.000 / 0.877 |

Paired target peaks include the resident ROM. The JSON includes the estimated target-only peaks.

## Full downstream quality

| Model | Dataset | B | Arm | Passed / total | Exact sequences across arms | Emitted tokens | Matched drafts | Hit token budget | Verify slot fill |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | GSM8K | 16 | target | 1199/1319 | 591/1319 | 355655 | 0 | 3 | 0.545 |
| Qwen3-8B | GSM8K | 16 | rom | 1203/1319 | 591/1319 | 353533 | 113295 | 1 | 0.487 |
| Qwen3-8B | HumanEval | 16 | target | 140/164 | 138/164 | 33810 | 0 | 0 | 0.500 |
| Qwen3-8B | HumanEval | 16 | rom | 141/164 | 138/164 | 33894 | 8369 | 0 | 0.426 |

## Secondary GSM8K format sensitivity

The predeclared secondary rules apply only to responses that the frozen primary rubric could not parse. The primary scores above remain under their original rubric.

| Model | Arm | Primary-unparseable | Recovery | Wrong | Abstention |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | target | 38 | 23 | 1 | 14 |
| Qwen3-8B | rom | 40 | 25 | 2 | 13 |

## Board utilization

| Locked job | Samples | GPU busy % median [Q1,Q3] | Memory busy % median [Q1,Q3] |
| --- | ---: | ---: | ---: |
| native-llama8b | 53 | 97.000 [96.000, 97.000] | 93.000 [80.000, 94.000] |
| native-qwen8b | 61 | 96.000 [94.000, 97.000] | 86.000 [84.000, 87.000] |
| paired-llama8b-b1 | 378 | 93.000 [91.000, 96.000] | 88.000 [86.000, 93.000] |
| paired-llama8b-b4 | 133 | 91.000 [88.000, 96.000] | 80.000 [78.000, 92.000] |
| paired-qwen14b-b1 | 667 | 96.000 [94.000, 97.000] | 94.000 [92.000, 98.000] |
| paired-qwen14b-b4 | 236 | 93.000 [92.000, 97.000] | 88.000 [85.000, 97.000] |
| paired-qwen8b-b1 | 407 | 79.000 [78.000, 79.000] | 69.000 [68.000, 70.000] |
| paired-qwen8b-b4 | 168 | 84.000 [82.000, 85.000] | 70.000 [67.000, 73.000] |
| quality-llama8b-target | 3516 | 98.000 [98.000, 98.000] | 100.000 [98.000, 100.000] |
| quality-qwen8b-rom | 3320 | 95.000 [93.000, 95.000] | 90.000 [87.000, 91.000] |
| quality-qwen8b-target | 3978 | 98.000 [98.000, 99.000] | 97.000 [95.000, 98.000] |

## Native static-cache controls

- Qwen3-8B matched 8/8 sequences, with 8 native EOS stops.
- Meta-Llama-3.1-8B-Instruct matched 8/8 sequences, with 8 native EOS stops.

## Pending reports

- /data/panxy/rom-spec/results/predeclared/quality-llama8b/scores.json

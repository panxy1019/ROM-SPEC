# Controlled length and input-context serving

The two selected Qwen3-8B deployments use exactly the same prompts and physical GPU resource limits. Each row has two atomic ingress groups. Throughput includes prefill and output drain. The controlled contexts repeat the original prompt tokens to the specified length.

| Experiment | B | Context | Fixed output | ROM tok/s | DFlash tok/s | Paired ratio | Realized u ROM / control | Exact seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| long | 1 | Original | 128 | 59.12 | 91.20 | 0.648 | 1.647 / 3.061 | 100.0% |
| long | 1 | Original | 512 | 53.65 | 135.86 | 0.418 | 1.509 / 4.572 | 50.0% |
| long | 1 | Original | 1024 | 53.97 | 163.52 | 0.344 | 1.550 / 5.583 | 50.0% |
| long | 4 | Original | 128 | 214.45 | 281.26 | 0.762 | 1.690 / 2.864 | 62.5% |
| long | 4 | Original | 512 | 179.43 | 312.60 | 0.582 | 1.538 / 3.607 | 12.5% |
| long | 4 | Original | 1024 | 168.10 | 370.22 | 0.467 | 1.499 / 4.252 | 0.0% |
| long | 16 | Original | 128 | 616.32 | 732.82 | 0.840 | 1.687 / 2.771 | 62.5% |
| long | 16 | Original | 512 | 568.40 | 837.59 | 0.681 | 1.632 / 3.419 | 12.5% |
| long | 16 | Original | 1024 | 508.71 | 805.93 | 0.632 | 1.587 / 3.750 | 9.4% |
| context | 1 | 512 | 128 | 50.20 | 196.23 | 0.256 | 1.486 / 7.704 | 100.0% |
| context | 1 | 2048 | 128 | 38.22 | 133.85 | 0.285 | 1.509 / 7.704 | 100.0% |
| context | 1 | 8192 | 128 | 20.73 | 47.02 | 0.442 | 1.517 / 6.517 | 100.0% |
| context | 4 | 512 | 128 | 131.84 | 532.68 | 0.249 | 1.347 / 7.650 | 100.0% |
| context | 4 | 2048 | 128 | 96.17 | 255.33 | 0.377 | 1.404 / 7.876 | 100.0% |
| context | 4 | 8192 | 128 | 38.95 | 59.63 | 0.655 | 1.403 / 5.822 | 100.0% |

The length controls use fixed outputs with EOS ignored. NVML peaks and raw input/output token lists are kept in the measurements. The open-loop throughput and SLO claims use independent natural requests.

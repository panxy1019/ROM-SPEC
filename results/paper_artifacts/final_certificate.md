## Coverage of the deployed model-specific certificates

Each row refers to the archived estimator used by the corresponding 16/28-policy timing run. Each model uses 128 fit problems, 48 calibration problems, 48 held-out problems and nominal 90% problem-level coverage. Supported aligned positions share problems and are dependent.

| Target | Problems fully covered | Aligned positions covered | Strict approvals | BF16 disagreements at approvals | Approvals reachable by strict chaining |
|---|---:|---:|---:|---:|---:|
| [Qwen3-8B](tree_certificate_routing/tree_certificate_summary.json) | 47/48 | 287/288 | 4 | 0 | 2 |
| [Llama-3.1-8B](tree_certificate_llama/tree_certificate_summary.json) | 45/48 | 280/283 | 7 | 0 | 1 |
| [Qwen3-14B](tree_certificate_q14_scaled_transfer/tree_certificate_summary.json) | 37/48 | 276/288 | 10 | 0 | 7 |

The formal guarantee assumes exchangeability for a fixed aligned-path protocol. The Qwen3-14B empirical coverage of 37/48 (77.1%) illustrates the uncertainty in transferring a small calibration study. The strict approval column counts individual aligned positions. The reachable column additionally requires every preceding edge to survive a strict chain. Pruning at a high error-to-margin ratio is an empirical scheduling rule and retained paths are always target-verified.

# Original Q8 companion comparison

| Workload | Offered req/s | Q6 goodput | Original Q8 goodput | Paired median Q6/Q8 | 95% paired interval |
|---|---:|---:|---:|---:|---:|
| fixed | 2.962 | 219.43 | 215.39 | 1.019 | [1.015, 1.024] |
| fixed | 4.739 | 325.75 | 312.96 | 1.041 | [1.021, 1.044] |
| fixed | 6.516 | 413.28 | 354.76 | 1.145 | [1.084, 1.324] |
| natural | 1.481 | 246.64 | 221.28 | 1.071 | [1.040, 1.115] |
| natural | 2.962 | 144.35 | 113.16 | 1.286 | [1.178, 1.706] |
| natural | 4.739 | 98.24 | 75.46 | 1.302 | [1.237, 1.431] |
| natural | 6.516 | 119.46 | 100.17 | 1.217 | [1.075, 1.249] |
| natural | 7.701 | 125.82 | 82.00 | 1.250 | [1.230, 1.670] |

Fixed pairs use the same original prompts and arrival times. Natural pairs use the identical sealed panels and ignore the extra quality-only trace for performance. The original Q8 configuration is an independent companion control for the optimization and does not enter the final choice of the strongest peer engine.

## Strict IFEval companion

Q6 passes 170/256 and original Q8 passes 171/256. Q6 gains/losses 0/1 on the same independent requests. The paired point difference is -0.39 pp and the ancillary one-sided 95% lower bound is -2.16 pp. The primary four-arm G4 analysis is unchanged.

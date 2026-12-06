# Matched best-to-best SGLang serving

The selected configurations were frozen on development traffic. The original fixed-output comparison repeats nine matched traces on the same A40 and pinned BF16 target. The separate natural endpoint uses independent IFEval panels.

| Offered req/s | Deployment | Raw tokens/s | SLO tokens/s | P95 TTFT s | P95 TPOT ms | Realized u |
|---:|---|---:|---:|---:|---:|---:|
| 2.962 | P2-R3-fixed-native-001 | 211.74 | 211.74 | 0.079 | 28.37 | NA |
| 2.962 | P2-R3-fixed-dflash-001 | 226.30 | 226.30 | 0.068 | 22.27 | 2.593 |
| 2.962 | P2-R3-fixed-eagle3-001 | 219.58 | 219.58 | 0.096 | 27.83 | 1.679 |
| 2.962 | P2-R3-fixed-rom-001 | 219.43 | 219.43 | 0.063 | 26.27 | 1.634 |
| 4.739 | P2-R3-fixed-native-001 | 312.97 | 312.97 | 0.082 | 30.49 | NA |
| 4.739 | P2-R3-fixed-dflash-001 | 346.45 | 346.45 | 0.073 | 25.87 | 2.555 |
| 4.739 | P2-R3-fixed-eagle3-001 | 329.22 | 329.22 | 0.102 | 31.01 | 1.686 |
| 4.739 | P2-R3-fixed-rom-001 | 325.75 | 325.75 | 0.065 | 29.82 | 1.640 |
| 6.516 | P2-R3-fixed-native-001 | 395.37 | 395.37 | 0.774 | 31.43 | NA |
| 6.516 | P2-R3-fixed-dflash-001 | 452.63 | 452.63 | 0.083 | 27.94 | 2.584 |
| 6.516 | P2-R3-fixed-eagle3-001 | 422.98 | 422.98 | 0.403 | 32.65 | 1.684 |
| 6.516 | P2-R3-fixed-rom-001 | 413.28 | 413.28 | 0.424 | 32.60 | 1.643 |

| Offered req/s | Fastest measured control | Paired median ROM / control | Paired IQR | 95% paired interval |
|---:|---|---:|---:|---:|
| 2.962 | dflash | 0.976 | [0.973, 0.976] | [0.970, 0.976] |
| 4.739 | dflash | 0.948 | [0.944, 0.957] | [0.940, 0.966] |
| 6.516 | dflash | 0.928 | [0.917, 0.944] | [0.906, 0.960] |

The interval resamples complete paired arrival traces and selects the strongest measured family within each draw. The fixed replay includes the original tuning seed. The natural endpoint has distinct prompt panels and arrival seeds. The natural comparison states its output-length distribution, finish reasons and quality evidence independently.

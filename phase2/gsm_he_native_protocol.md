# Native Graph companion historical quality regression

This comparison uses the frozen Native Graph + overlap deployment from
P2-R2-graph-native-s1-001. It reuses the Q6 ROM predictions from P2-Q-gsm-he-candidate-001,
not historical Phase I predictions or a new Q6 generation. The original DFlash/Q6
preflight, runs, artifacts and scorer are unchanged.

Preflight rebuilds the 1,319 GSM8K and 164 HumanEval prompts from the archived official
IDs, original chat template and target tokenizer. It requires byte equality with the
original requests in all 94 batches. It also requires the same BF16 target, temperature
zero, natural EOS IDs 151645 and 151643, 1,024-token cap, and 1,459-token context. Only the
control recipe can differ. Preflight streams SHA-256 over all five target shards and the
Q6 checkpoint, then seals their file identities, the dispatch recipes, the recorded
SGLang runtime fingerprints, and the original scorer and WASI image. The existing
canonical HumanEval witness runs unchanged.

Only Native runs on the GPU. CPU scoring verifies both complete generations, exact prompt
identities, cap and stop behavior, launch and prediction receipts, same runtime source
bytes in the registered job revisions, and the original passed DFlash/Q6 scoring
manifest and prediction copy. The reuse check fails if a checkpoint was modified after an
arm launched. It assumes the original standalone Q6 run succeeds under its registered ID.
This is historical regression evidence, not an independent quality gate. Familywise
adjustment in this report covers its two benchmarks, not the separate Native and DFlash
comparisons together.

## Reproduction

Register the three new run IDs before using the standard runner. Run from the Phase II
worktree. Schedule the CPU weight audit away from timed GPU runs to avoid storage
contention.

```bash
panel=results/raw/P2-Q-gsm-he-native-preflight-001
control=results/raw/P2-Q-gsm-he-native-control-001

bash reproduce/run.sh cpu P2-Q-gsm-he-native-preflight-001 \
  -m phase2.gsm_he_native_regression preflight

source reproduce/env.sh
"$python" -m phase2.gsm_he_regression_checks "$panel" --receipt "$panel/cpu_checks.json"
"$python" -m phase2.gsm_he_native_checks "$panel" --receipt "$panel/native_cpu_checks.json"

bash reproduce/run.sh gpu P2-Q-gsm-he-native-control-001 \
  -m phase2.gsm_he_native_regression generate --preflight "$panel"

# Run after both Native generation and the original DFlash/Q6 CPU score pass.
bash reproduce/run.sh cpu P2-Q-gsm-he-native-score-001 \
  -m phase2.gsm_he_native_regression score --preflight "$panel" --control "$control"
```

The new score directory holds the copied, verified predictions, the `manifest.json` and
`scores.json` from the canonical protocol, and `quality_paired_regression.json` with
effect sizes, paired intervals, passed/failed noninferiority bounds and source hashes.

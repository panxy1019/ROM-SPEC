# SGLang recorded-draft and perfect-draft diagnostics

These experiments use the Phase I Qwen3-8B BF16 target, pinned SGLang, Triton attention, greedy sampling, fixed output lengths, and eager execution on the A40. The opt-in ROMORACLE plugin keeps the Phase I ROM weights, beam, and position and mask builder. The server processes the usual scheduler batches, runs real target prefill and verification, and allocates, prunes, and commits page-size-one KV via SGLang's NgramVerifyInput. The target returns the same hidden states and the worker encodes the retained state in all arms. The oracle intercepts draft selection only.

## Fixed work

For each seed, batch size and group, submit an atomic pretokenized request batch with no concurrent groups. Capture the actual candidates and GPU metadata from a live ROM run. Then repeat the live path and replay in randomized order with the same engine process and request list. A round key contains the ordered logical request IDs, verifier round indices, and SHA-256 of all input and emitted tokens up to and including the latest anchor. The last emitted anchor occupies the first query slot and has yet to enter the pre-existing KV prefix.

Record the prompt allocation, token IDs, prefixes, tree parents, actual mask digest, retrieve links, positions, target-accepted path, and retained and evicted physical slots. Verify the logical ancestry and cache-slot mappings independently and check the emitted HTTP output against the final commit. Replay uses the captured device tensors by reference, so the measured replay avoids a device copy. A key miss uses a live fallback to complete the request and disqualifies the whole fixed-work group. Any changed prefill batch, decode row or layout, or committed token also disqualifies the group. Compare timings only at the declared batch size. Smaller tail batches must pass the same lineage checks.

The worker interval includes prefix hashing, replay lookup or draft production and layout, real target verify and KV commit, retained-state projection, and one end-of-round stream synchronization. The audit collects detailed tensors and writes JSON after the interval. Report CPU thread time, host timings of lookup and proposal/layout, and paired worker wall time by trace seed. CUDA submission can complete asynchronously before the host timers end. The experiment measures an eager decode-worker counterfactual with resident metadata and retained-state projection, with no scheduler, HTTP, or open-loop speed claim.

## Perfect draft

Select the first and one interior full-width round from one qualified group per seed and width when the rounds have enough remaining output. Submit the actual full prefix to a separate native SGLang BF16 server and generate seven greedy reference tokens in one serial request per row. This native reference has a freshly prefilled prefix, then autoregressive continuation. Capture the native token and top-two log probabilities.

On the speculative server, freshly prefill the original prefix except for its emitted anchor. The worker uses each arm only at the first decode, after confirming that the target produced the original anchor and thus the exact prefix. Each arm uses the same ordered row group and physical Q.

- Recorded candidates retain the original proposal and topology. Report whether fresh prefill reproduces the original live commit.
- The same-tree oracle fills the longest original legal path up to the depth and remaining-output limits. Break equal-length path ties by node index. Swap a displaced token with an existing same-token sibling to preserve unique siblings and the exact original topology.
- The ideal chain uses as many legal consecutive drafts as the budget and depth permit. It keeps the same physical Q with unreachable padding when required.

Q includes the anchor. A successful path of K drafted tokens commits K drafts and one target correction or bonus token. SGLang makes every decision from actual logits. Record an ideal-token rejection at its first failed depth, together with the verifier winner, top competitors, and serial winner's verifier logit. Report matched ideal tokens, actual committed tokens, live and physical queries, cost per committed token, and paired gains by seed. Report re-prefill mismatches and separate any unsupported groups. Fresh prefill and a single probe per prefix bound the interpretation to these real verification rounds.

## Online coverage

Use the original seed and arrival timestamps. Match each logical request ID, round, and full-prefix hash. On all-hit batches, rebuild current legal metadata from the recorded row candidates in current scheduler order. If any row misses, run the original drafter for the whole batch. Count both eligible hits and effective replay, as another row's miss may prevent a hit from being used. Report changed commit paths and final sequences. The single instrumented trace measures replay coverage and fallback behavior.

## Reproduce

From the Phase II worktree with the original assets and registered run IDs:

    source reproduce/env.sh
    "$python" -m unittest phase2.oracle_checks

    bash reproduce/run.sh gpu P2-R1-oracle-fixed-q8-smoke-001 -m phase2.oracle_driver fixed --cap 8 --seeds 90281 --groups 1 --output-length 12
    bash reproduce/run.sh gpu P2-R1-oracle-fixed-q8-001 -m phase2.oracle_driver fixed --cap 8
    bash reproduce/run.sh gpu P2-R1-oracle-fixed-q16-001 -m phase2.oracle_driver fixed --cap 16
    bash reproduce/run.sh gpu P2-R1-oracle-perfect-q8-001 -m phase2.oracle_driver perfect --cap 8 --fixed-run results/raw/P2-R1-oracle-fixed-q8-001
    bash reproduce/run.sh gpu P2-R1-oracle-perfect-q16-001 -m phase2.oracle_driver perfect --cap 16 --fixed-run results/raw/P2-R1-oracle-fixed-q16-001
    bash reproduce/run.sh gpu P2-R1-oracle-online-q8-001 -m phase2.oracle_driver online --cap 8 --trace 90281-1.10

Each run keeps its protocol, server command and log, raw event and client records, and a JSON summary under results/raw. Recompute the summary with:

    "$python" -m phase2.oracle_report fixed results/raw/P2-R1-oracle-fixed-q8-001

Replace the mode and directory with the corresponding perfect or online run when needed. The fixed and perfect reports bootstrap matched measurements by seed and omit confidence intervals when fewer than three seeds qualified.

## Numeric and stopping-boundary probe

A separate diagnostic compares raw target logits at the archived gsm8k/train/3848 first-divergence prefix for the original frozen B1 native continuation, native full-prefix prefill, and actual Q8/Q16 verify roots. The verifier repeats the requested B1 prefix and both orderings of a four-request group. The trace requires exact full-prefix equality before making a paired numerical comparison. Both historical token IDs and the top-two competitors are recorded. The target computes in BF16 and exposes the final logits through SGLang's FP32 output buffer. Pair differences are reported in units of the BF16 spacing for the values. The archived full-prefix HF FP32 result supplies a separate diagnostic reference.

The mixed-request trials also track actual retirement and KV mappings when a configured stop ID or the independently generated model EOS occurs on a drafted branch. A capped request exercises the length boundary. The EOS probe is present when a fixed native discovery panel yields an EOS after the prefill token and the same native prefix reproducibly stops there. Raw verifier logits and released slots show whether a post-stop draft could otherwise match. The reversed trial changes the focal request's ordered position while preserving the group membership and physical Q.

    bash reproduce/run.sh gpu P2-R1-oracle-g0-001 -m phase2.oracle_g0

The resulting g0_summary.json records original and current diagnostic parameters, coverage, actual winner and stop reason, and SHA-256 receipts for the raw records. This eager probe uses the existing page-size-one path. The ROM worker validates page size one and passes page size one to allocator and commit calls. The scope excludes multi-token pages, radix reuse, retraction, and graph replay.

## Independent FP32 reference and graph boundary qualification

The independent HF reference loads the same frozen BF16 checkpoint into FP32 and recomputes the exact archived, configured-stop, and natural-EOS frontiers with eager attention and full FP32 matmuls. Each query runs twice. Export and round-trip check one full-vocabulary FP32 array per prefix with its token and array SHA-256. Preserve actual CUDA memory counters and raw top scores. The native and tree logits in the first diagnostic remain evidence for the production BF16 arithmetic.

The graph diagnostic reuses the exact qualified eager fixture. Each Q tests live B=1, 2, 3, and 4, including B=3 in a captured B=4 bucket and B=4 in both orders. The audits track actual graph replay counts, bucket sizes, target query rows, stopping and slot lineage. The three common groups are compared to their eager client sequences. A fallback, changed batch layout, invalid boundary, or eager/graph token difference is recorded as a diagnostic failure.

    bash reproduce/run.sh gpu P2-R1-oracle-g0-fp32-002 -m phase2.oracle_fp32 --g0-run results/raw/P2-R1-oracle-g0-001
    bash reproduce/run.sh gpu P2-R1-oracle-g0-graph-001 -m phase2.oracle_g0 --graph-from results/raw/P2-R1-oracle-g0-001

Both modules accept --prepare-only to generate their input manifests without starting a CUDA job.

## Page size 16 feasibility

The CPU inspection parsed candidate Native, DFlash, and EAGLE3 stock CLI flags with FlashInfer target attention and page size 16. FlashInfer 0.6.11.post1 imports and exposes paged prefill/decode wrappers. The installed runtime has a verified local CUDA 12.6 compiler, GCC 10, and Ninja. Initial CPU inspection found no prebuilt flashinfer-cubin distribution. Subsequent stock Native FlashInfer trials initialized page sizes one and sixteen with CUDA graph and overlap on the A40. The page-size-sixteen trial completed 192/192 requests, and 48/48 sampled decode batches used graph replay. The two page sizes delivered exactly matching sequences for 184 of 192 paired requests across three offered-load levels using the same trace seed. The cases with differences were generated on separate continuous batches. Their raw logits and allocator page-crossing lineage were outside this stock timing probe.

The pinned built-in NGRAM engine allows multi-branch paged verification only with FlashInfer. ROMNEXT has a separate guard for page size one, and the worker passes page size one directly to SGLang's prepare and commit methods. A change to that guard alone therefore leaves the wrong allocation and commit API arguments. The page-size-16 contract also needs a compatible FlashInfer run, physically rounded allocation, retained-slot compaction, and lifecycle tests across page boundaries.

    source reproduce/sglang-env.sh
    "$python" -m phase2.oracle_page16 --stock-run results/raw/P2-R2-native-fi-n1-001 results/raw/P2-R2-native-fi-page16-n1-001

Set ROM_NEXT_RUN to a fresh writable result directory for the CPU inspection. It writes the command and environment receipt to page16_feasibility.json.

## Eager numerical results

On the shared archived prefix, the original native B1 cached decode tied at 30.5 for IDs 1744 and 1438, and SGLang emitted ID 1438. Native full-prefix prefill produced 30.875 and 30.5, and cached decode after reanchoring produced 30.875 and 30.625, both favoring ID 1744. Q8 and Q16 rooted verification at the exact 49-token prefix and picked 1744 in every tested shape. These scores compare raw target logits on the specified BF16 paths.

| Verify cap | B=1 logits, IDs 1744 and 1438 | B=4 logits, both orders | Margin in BF16 ULPs |
| --- | --- | --- | --- |
| Q8 | 30.750, 30.375 | 30.750, 30.500 | 3 and 2 |
| Q16 | 30.875, 30.500 | 30.750, 30.625 | 3 and 1 |

All six eager trial groups recovered their declared order and exact slot lineage. Across both caps and orderings, the forced stop and natural EOS were emitted once and retired after retaining only the anchor slot. The raw target logits allowed a continuation on each stop branch and the allocator discarded those uncommitted slots. The length-three requests retired with exactly three tokens. The mixed decode batches shrank from four to one live request. The raw artifacts and audited summary are in results/raw/P2-R1-oracle-g0-001. This establishes coverage for those prefixes and shape transitions.

## Packed commit verification

Use the independently executed eager or graph boundary run as the candidate's reference. Packed runs repeat every case with the same exact prefix, query geometry, stop contracts, and request order. They compare actual retained path, raw target logits, complete committed sequence, and stop reason. The verifier rejects fallback for the tested greedy path. Per-request API acceptance counts and histograms must agree with the observed retained KV, including stop truncation.

    bash reproduce/run.sh gpu P2-R2-oracle-packed-eager-001 -m phase2.oracle_g0 --packed-commit --packed-baseline results/raw/P2-R1-oracle-g0-001
    bash reproduce/run.sh gpu P2-R2-oracle-packed-graph-001 -m phase2.oracle_g0 --graph-from results/raw/P2-R1-oracle-g0-001 --packed-commit --packed-baseline results/raw/P2-R1-oracle-g0-graph-001

The JSON summary retains raw receipt hashes, any paired output differences, the baseline counter discrepancy, and the packed counter reconciliation. Run the eager invocation with --prepare-only to check the paired receipt and regenerate the frozen probe files before GPU scheduling.

## Live cancellation and forced re-prefill

Run the original or selected ROM deployment under the pinned scheduler's retraction test switch. A two-request group must be physically retracted and re-prefilled from its exact existing output. A separate three-request stream issues the real loopback abort endpoint once at least two requests have produced decode output. Scheduler events must show the target still active and another request live at the abort point. The survivors must finish at their original token limits.

The trace joins actual alloc/free, request-slot ownership, input and emitted prefix, retained query slots, and final SSE tokens. It also records the loaded deployment's source receipts and graph replay count. Run each candidate against its own completed serving receipt. These are forced lifecycle cases, with timing outside scope.

    bash reproduce/run.sh gpu P2-R2-g0-lifecycle-rom8-001 -m phase2.oracle_lifecycle P2-R1-eager-rom8-001

The same command with an appropriate run ID and completed optimized deployment probes that deployment under the same fixture. Pass --selection and its frozen manifest to bind a selected validation run to the exact ROM deployment. Use --prepare-only to verify the receipt and CLI, and source reproduce/env.sh before running the CPU differential tests with "$python" -m unittest phase2.oracle_lifecycle_checks.

## Fixed-work A40 results

The real and resident-replay arms passed all 18 groups for each Q over the three registered seeds. Including smaller tail batches, 276 Q8 and 267 Q16 decode rounds had identical ordered prefixes, physical layout, retained nodes, and committed output for all three passes through each group.

| Q and live B | Full-width rounds | Physical queries | Committed tokens | Median worker ms, live / replay | Total paired time ratio with 95% seed bootstrap |
|---|---:|---:|---:|---:|---:|
| Q8, B=1 | 123 | 984 | 207 | 36.205 / 28.698 | 1.2275 [1.1918, 1.2527] |
| Q8, B=4 | 96 | 3,072 | 667 | 39.212 / 31.411 | 1.2526 [1.2436, 1.2575] |
| Q16, B=1 | 120 | 1,920 | 207 | 37.822 / 30.480 | 1.2363 [1.2223, 1.2478] |
| Q16, B=4 | 96 | 6,144 | 680 | 41.365 / 32.280 | 1.2680 [1.2379, 1.2937] |

The reported time ratio divides cumulative paired durations and uses three seed blocks. Across the four cells, median replay lookup was 3.09–5.26 μs and full-prefix hashing/assembly was 0.038–0.101 ms. Resident geometry alone occupied 490,168 B for the Q8 capture and 1,037,744 B for the Q16 capture. Scheduler/process overhead and per-round audit are outside these worker intervals. The Q8 job was registered before its lock wait. Its receipt records 2f870f3, and later source changes separated input preparation and added opt-in packed commit. Packed commit was disabled in the measured diagnostic. [Q8 raw run](../results/raw/P2-R1-oracle-fixed-q8-001/fixed_summary.json) · [Q16 raw run](../results/raw/P2-R1-oracle-fixed-q16-001/fixed_summary.json)

## Follow-up of exact-prefix commit drift

The drift driver binds source results, the frozen natural deployment manifest and the original arrival panel by SHA-256. It writes the same case manifest for all three GPU runs. The Q8 fixtures contain the original prefill tokens, per-peer incoming physical slots, candidate tree and original commit for the two online replay divergences. The new SGLang process restores both ordered source cohorts at widths 8 and 16, using their exact consumed tokens. One pass uses the new prefill anchor and another explicitly supplies the archived anchor. The second pass audits all peer prefixes, query geometry, ancestors, allocated and retained slots, evictions, and the actual client commit. Numerical KV tensors from the historical processes were never saved. Fresh KV remains distinguished from historical incoming slot lineage.

The natural probe chooses the first three distinct problems by original split step, trace ID, and request ID from complete performance-panel pairs. The cases are IFEval 1402, 1658 and 3376 at zero-based steps 0, 1 and 2. Under both frozen ROM and DFlash deployments it repeats the original prompts at B=1 and prefills each complete exact decision prefix separately. Plugin hooks observe prefill and verification target scores before sampling and compare the live token to the archived token. The original arrival stream and cached histories remain distinct from these serial probes. Each available score row preserves the full vocabulary as a lossless widening to float32, the source dtype, top eight, competing scores, and a readback hash. The independent HF FP32 run repeats each of the five full-prefix forwards with the frozen BF16 checkpoint widened to FP32 and TF32 disabled.

To verify the cases on CPU before launching them, set an empty output directory and run the preparation command from this worktree. The GPU run IDs require their corresponding registry entries. The score capture adds synchronization and file writes, so these runs measure numerical decisions only.

    source reproduce/env.sh
    ROM_NEXT_RUN=$(mktemp -d) "$python" -m phase2.oracle_drift prepare
    bash reproduce/run.sh gpu P2-R3-oracle-drift-q8-001 -m phase2.oracle_drift q8
    bash reproduce/run.sh gpu P2-R3-oracle-drift-natural-001 -m phase2.oracle_drift natural
    bash reproduce/run.sh gpu P2-R3-oracle-drift-fp32-001 -m phase2.oracle_drift fp32

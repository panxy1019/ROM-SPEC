# ROM-Spec v3 research runtime

Phase IV is isolated in branch codex/rom-spec-v3. The inherited artifacts, model
directories, and Phase I–III raw runs are read-only dependencies for these recipes.
The target is the frozen BF16 Qwen3-8B and the serving build is the shared SGLang
v0.5.12 overlay. No target weights, target KV, or verifier logic are trained or
compressed here.

## From observed tokens to a checkpoint

- phase4.corpus freezes D1 by source document and exact prompt, with 8,100 training,
  288 development and 512 confirmation prompts. D1L is an independent train-only
  extension with a longer horizon.
- phase4.generate records Native SGLang output and actual stops. A just-emitted
  token is pending until it is consumed. phase4.teacher_bank captures the two
  intermediate feature projections and nested final-layer ranks 128/256/512
  on those prefixes. The stored replay winner is distinct from the Native label.
  Distillation uses positions where they agree. It conditions both distributions
  on the declared shortlist; the measured teacher top-128 and an explicit
  residual mass bin define the coarse objective.
- phase4.fit performs K4 then K8 unrolls, starting from real committed history.
  Latent states and temporary branch K/V are self-fed. True tokens identify the
  verified training path, not extra future target features. The default
  distillation arms have no true-state MSE. AR3/C2 isolate the explicit affine
  recurrence, with exactly the same trainable architecture and observed inputs.
  Where used, closure growth inserts the original learned nonlinear correction
  into the expanded state and FFN rather than discarding it.
- phase4.qualify measures free chains and reachable cap-limited trees. Choose
  architectures and tree shapes on dev. Confirm with one frozen setting.
  Numeric replays of true target/POD states are diagnostics, not general
  achievable upper bounds for learned states.

## Deployment

The worker is enabled only by an explicit v3 checkpoint. Its true ring stores
only accepted, position-aligned rows. Its transient proposal graph uses a separate
parent-indexed scratch area. The target full-vocabulary verifier and Phase II
packed KV commit remain authoritative. Request generation identities retire on
the real target-pool release. Node-local audit files are copied to the raw run
when the server exits; profiling and audit results are not throughput measurements.

The basis SHA-256 stored with each checkpoint must match the loaded basis.
The trainer's weights exclude frozen projection, embedding and head buffers.
Those are reconstructed from the original ROM archive and named basis file.

## Recipes and records

- reproduce/phase4-long-data.sh collects and replays the longer training group.
- reproduce/phase4-training-main.sh dispatches the matched training arms.
- reproduce/phase4-serving-boot.sh checks Q6-equivalent zero correction.
  reproduce/phase4-lifecycle.sh adds forced retraction and cancellation.
- reproduce/phase4-qualify-dev.sh evaluates all development checkpoints.
  reproduce/phase4-serving-dev.sh selects deployment width and weights against
  the unchanged Q6 on the sealed late-prefix panel.
- reproduce/phase4-evaluate-frozen.sh verifies the selected run, performs the
  independent 512-task qualification, runs live A40 diagnostics and dispatches
  reproduce/phase4-serving-final.sh. The latter includes the same seven deployed
  arms across fixed outputs and paired open-loop traffic.
- reproduce/phase4-serving-context.sh measures the same arms at 512, 2,048 and
  8,192 input tokens, after the main paired horizon suite. The four independent
  inputs at each length use held-out reference excerpts.
- reproduce/phase4-release-when-ready.sh verifies and packages the frozen model
  and formal results. The release records contain the original shell commands
  and the inputs needed to locate the indexed corpus.
- EXPERIMENT_REGISTRY.yaml records protocols. EXPERIMENT_LOG.md records executed
  jobs. Each results/raw/P4-* directory records the immutable command, source
  commit, wall time, status, and raw artifacts. Use a new ID for a new execution.

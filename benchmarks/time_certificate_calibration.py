"""Time the original deployed certificate recipe on its frozen archive on one CPU."""

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks import tree_calibration as tree
from benchmarks.collect_calibration_reliability import POLICIES, REPORTS, SOURCES
from benchmarks.fit_rom import load_frozen_head, load_states
from benchmarks.paired_rom import file_digest, sha256
from benchmarks.state_certificate import TARGETS, problem_anchors, problem_metadata, problem_scores
from src.certificate import StateCertificate, calibration_order_statistic, fit_log_scale
from src.rom import ROMSpec

OUTPUT = Path("results/icml-upgrade/certificate-calibration")
PHASES = ("scale_fit_wall_ms", "router_fit_wall_ms", "fit_wall_ms", "calibration_wall_ms")
EPSILON_RTOL = 1e-4
ROUTING_ATOL = 5e-4


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def clock():
    return time.perf_counter(), time.process_time()


def elapsed(start):
    end = clock()
    return tuple(1_000 * (b - a) for a, b in zip(start, end))


def timed_trial(fit, cal, original, fit_rng):
    meta = original.metadata
    torch.random.set_rng_state(fit_rng)
    start = clock()
    available = fit["matched"] & fit["error"].isfinite()
    supported = available.sum(0) >= 8
    useful = available & supported
    parameters = fit_log_scale(fit["features"][useful], fit["error"][useful].clamp_min(.25))
    scale_ms, scale_cpu_ms = elapsed(start)
    start = clock()
    router = tree.fit_routing(fit)
    router_ms, router_cpu_ms = elapsed(start)
    start = clock()
    fitted = StateCertificate(*parameters, supported, 1.0, {**meta, "rank_routing": router})
    nonconformity = problem_scores(cal, fitted.scale(cal["features"]), fitted.supported)
    fitted.multiplier, rank = calibration_order_statistic(nonconformity, meta["alpha"])
    calibration_ms, calibration_cpu_ms = elapsed(start)
    timings = {
        "scale_fit_wall_ms": scale_ms,
        "scale_fit_cpu_ms": scale_cpu_ms,
        "router_fit_wall_ms": router_ms,
        "router_fit_cpu_ms": router_cpu_ms,
        "fit_wall_ms": scale_ms + router_ms,
        "fit_cpu_ms": scale_cpu_ms + router_cpu_ms,
        "calibration_wall_ms": calibration_ms,
        "calibration_cpu_ms": calibration_cpu_ms,
    }
    return fitted, rank, nonconformity, timings


def check_predictions(obs, original, fitted, cutoff):
    mask = obs["matched"] & original.supported
    margin = obs["margin"][mask]
    error = obs["error"][mask]
    steps = torch.arange(obs["scores"].shape[1])
    base = original.predict(obs["latent"], obs["scores"], steps)[mask]
    new = fitted.predict(obs["latent"], obs["scores"], steps)[mask]
    scores = obs["routing_features"][mask]

    def probabilities(cert):
        center, spread, weight, bias = cert.routing_parameters("cpu")
        return (((scores - center) / spread) @ weight + bias).softmax(-1)

    base_router, new_router = probabilities(original), probabilities(fitted)
    return {
        "eligible_positions": len(margin),
        "max_abs_epsilon_difference": float((base - new).abs().max()),
        "max_relative_epsilon_difference": float(((base - new).abs() / base).max()),
        "strict_gate_flips": int(((margin > 2*base) != (margin > 2*new)).sum()),
        "tail_cutoff_flips": int(((margin*cutoff < base) != (margin*cutoff < new)).sum()),
        "coverage_flips": int(((error <= base) != (error <= new)).sum()),
        "max_abs_routing_probability_difference": float((base_router - new_router).abs().max()),
        "routing_category_argmax_flips": int((base_router.argmax(-1) != new_router.argmax(-1)).sum()),
    }


def summarize(values):
    q25, _, q75 = statistics.quantiles(values, n=4, method="inclusive")
    return dict(n=len(values), median=statistics.median(values), q25=q25, q75=q75,
                min=min(values), max=max(values))


def benchmark(tag, trials, emit):
    setup_started_utc = utc_now()
    start = clock()
    policy_key, cert_file, report_dir = SOURCES[tag]
    policy = json.loads((POLICIES / f"{policy_key}-policy.json").read_text())
    report = json.loads((REPORTS / report_dir / "tree_certificate_summary.json").read_text())
    checkpoint = Path("artifacts") / cert_file
    original = StateCertificate.load(checkpoint)
    meta = original.metadata
    rom_path = Path(meta["basis_archive"])
    state_path = Path("artifacts") / f"{tag}-states.pt"
    if (
        file_digest(checkpoint) != policy["certificate_sha256"]
        or file_digest(rom_path) != policy["rom_sha256"]
        or str(checkpoint) != report["archive"]
        or meta != report["configuration"]
        or meta.get("scale_fit", "log-ridge") != "log-ridge"
        or meta["conformal_mode"] != "multiplicative"
    ):
        raise ValueError(f"{tag}: expected the frozen multiplicative log-ridge deployment")
    bank = load_states(state_path)
    manifest = problem_metadata(bank, state_path.with_suffix(".json"))
    # The original script seeds before restoring the ROM. Constructing its
    # SwiGLU modules consumes CPU random draws even with frozen weights.
    torch.random.default_generator.manual_seed(meta["anchor_seed"])
    rom = ROMSpec.load(rom_path, dtype=torch.float32)
    fit_rng = torch.random.get_rng_state()
    original.validate(rom)
    vocabulary = rom.shortlist_ids(size=meta["shortlist_size"])
    if sha256(json.dumps(vocabulary.tolist(), separators=(",", ":")).encode()) != meta["shortlist_ids_sha256"]:
        raise ValueError(f"{tag}: frozen shortlist digest mismatch")
    horizon = meta["depth"] + 1
    groups, anchors = zip(*(problem_anchors(bank, manifest, split, horizon, meta["anchor_seed"] + split)
                            for split in range(2)))
    if (list(groups) != [meta["fit_problem_ids"], meta["calibration_problem_ids"]]
            or set(groups[0]) & set(groups[1])):
        raise ValueError(f"{tag}: fit and calibration split mismatch")
    archive_ms, archive_cpu_ms = elapsed(start)

    start = clock()
    _, head, bias = load_frozen_head(Path("models") / TARGETS[tag][0])
    open_ms, open_cpu_ms = elapsed(start)

    original_reference = tree._reference_error
    reference_calls = []

    def timed_reference(*args, **kwargs):
        start = clock()
        result = original_reference(*args, **kwargs)
        reference_calls.append(elapsed(start))
        return result

    start = clock()
    with patch.object(tree, "_reference_error", new=timed_reference):
        fit, cal = [
            tree.observe_path(rom, bank, rows, vocabulary, head, bias, horizon, 4096, oracle=False)
            for rows in anchors
        ]
    observation_ms, observation_cpu_ms = elapsed(start)
    projection_ms = sum(x[0] for x in reference_calls)
    projection_cpu_ms = sum(x[1] for x in reference_calls)
    prep = {
        "fit_problems": len(groups[0]),
        "calibration_problems": len(groups[1]),
        "fit_eligible_positions": int(fit["matched"].sum()),
        "calibration_eligible_positions": int(cal["matched"].sum()),
        "archive_setup_wall_ms": archive_ms,
        "archive_setup_cpu_ms": archive_cpu_ms,
        "reference_preparation_wall_ms": open_ms + projection_ms,
        "reference_preparation_cpu_ms": open_cpu_ms + projection_cpu_ms,
        "reference_open_wall_ms": open_ms,
        "reference_projection_wall_ms": projection_ms,
        "trajectory_preparation_wall_ms": observation_ms - projection_ms,
        "trajectory_preparation_cpu_ms": observation_cpu_ms - projection_cpu_ms,
    }
    emit(tag, "prepare_once", setup_started_utc, **prep)

    trial_records = []
    warmup_timings = None
    for i in range(trials + 1):
        started_utc = utc_now()
        fitted, rank, scores, timings = timed_trial(fit, cal, original, fit_rng)
        warmup = i == 0
        emit(tag, "fit_and_calibrate", started_utc, trial=i, warmup=warmup,
             multiplier=fitted.multiplier, conformal_rank=rank, **timings)
        if warmup:
            warmup_timings = timings
        else:
            trial_records.append(timings)

    start = clock()
    audit_started_utc = utc_now()
    original_scores = problem_scores(cal, original.scale(cal["features"]), original.supported)
    replayed_original_multiplier, original_rank = calibration_order_statistic(original_scores, meta["alpha"])
    held_ids, held_anchors = problem_anchors(bank, manifest, 2, horizon, meta["anchor_seed"] + 2)
    if held_ids != meta["heldout_problem_ids"] or set(held_ids) & (set(groups[0]) | set(groups[1])):
        raise ValueError(f"{tag}: audit split mismatch")
    held = tree.observe_path(rom, bank, held_anchors, vocabulary, head, bias, horizon, 4096, oracle=False)
    split_audits = {split: check_predictions(obs, original, fitted, policy["prune_ratio"])
                    for split, obs in (("fit", fit), ("calibration", cal), ("heldout", held))}
    scale_masks_equal = torch.equal(original.supported, fitted.supported)
    max_rel_scores = float(((scores - original_scores).abs() / original_scores.clamp_min(1)).max())
    relative_multiplier_error = abs(fitted.multiplier - original.multiplier) / original.multiplier
    passed = (
        rank == original_rank == report["calibration_order"]
        and scale_masks_equal
        and max_rel_scores <= EPSILON_RTOL
        and relative_multiplier_error <= EPSILON_RTOL
        and abs(replayed_original_multiplier / original.multiplier - 1) <= EPSILON_RTOL
        and fitted.metadata["rank_routing"]["fit_class_counts"] == meta["rank_routing"]["fit_class_counts"]
        and all(
            a["max_relative_epsilon_difference"] <= EPSILON_RTOL
            and a["max_abs_routing_probability_difference"] <= ROUTING_ATOL
            and all(a[key] == 0 for key in ("strict_gate_flips", "tail_cutoff_flips",
                                           "coverage_flips", "routing_category_argmax_flips"))
            for a in split_audits.values()
        )
    )
    validation = {
        "passed": passed,
        "supported_depths_unchanged": scale_masks_equal,
        "conformal_rank": rank,
        "original_multiplier": original.multiplier,
        "original_multiplier_recomputed": replayed_original_multiplier,
        "regenerated_multiplier": fitted.multiplier,
        "relative_multiplier_error": relative_multiplier_error,
        "max_normalized_calibration_score_difference_scaled_by_max_original_or_one": max_rel_scores,
        "epsilon_relative_tolerance": EPSILON_RTOL,
        "routing_probability_absolute_tolerance": ROUTING_ATOL,
        "splits": split_audits,
    }
    audit_ms, audit_cpu_ms = elapsed(start)
    emit(tag, "validation_outside_measurement", audit_started_utc, wall_ms=audit_ms, cpu_ms=audit_cpu_ms,
         validation=validation)
    return {
        **prep,
        **{phase: summarize([row[phase] for row in trial_records]) for phase in PHASES},
        "fit_cpu_ms": summarize([row["fit_cpu_ms"] for row in trial_records]),
        "calibration_cpu_ms": summarize([row["calibration_cpu_ms"] for row in trial_records]),
        "warmup_trial": warmup_timings,
        "validation": validation,
        "rom_sha256": meta["rom_sha256"],
        "certificate_sha256": policy["certificate_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=24, help="Measured trials per target after one warmup")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or args.trials < 2:
        parser.error("run with one taskset CPU, an empty CUDA_VISIBLE_DEVICES and at least two trials")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    cpu = cpus[0]
    siblings = (Path(f"/sys/devices/system/cpu/cpu{cpu}/topology") / "thread_siblings_list").read_text().strip()
    hardware = {"cpu": model, "logical_cpu": cpu, "thread_siblings": siblings,
                "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                "torch_version": str(torch.__version__), "process_nice": os.nice(0)}
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "runs.jsonl"
    summary_path = args.output / "summary.json"
    if raw_path.exists() or summary_path.exists():
        parser.error("an existing measurement occupies this output directory")
    started = utc_now()
    with raw_path.open("x", buffering=1) as raw:
        def emit(target, phase, started_utc, **data):
            record = {"target": target, "phase": phase, "utc_started": started_utc,
                      "utc_finished": utc_now(), **data}
            raw.write(json.dumps(record) + "\n")
        rows = {}
        for target in SOURCES:
            rows[target] = benchmark(target, args.trials, emit)
            print(f"{target}: fit {rows[target]['fit_wall_ms']['median']:.3f} ms, "
                  f"calibration {rows[target]['calibration_wall_ms']['median']:.3f} ms, "
                  f"validation={rows[target]['validation']['passed']}", flush=True)
    summary_path.write_text(json.dumps({
        "hardware": hardware,
        "method": {
            "started_utc": started,
            "finished_utc": utc_now(),
            "targets_order": list(rows),
            "timed_trials_per_target": args.trials,
            "warmup_trials_per_target": 1,
            "preparations_per_target": 1,
            "caches": "Host page cache left in place. No cold-start interpretation.",
            "archive_setup": "Open frozen artifacts, verify manifests and digests, choose original anchors",
            "reference_preparation": "Open frozen head and compute exact FP32 full-vocabulary gap erosion on fit and calibration anchors",
            "trajectory_preparation": "Archived aligned ROM rollout, shortlist and features, excluding full-head reference",
            "fit": "Fit log-ridge scale and rank router on the original eligible fit trajectories",
            "calibration": "Predict scales, aggregate max error/scale per problem, compute original conformal rank",
            "excluding": ["drafter training", "state collection", "policy tuning", "held-out audit", "archive serialization"],
        },
        "targets": rows,
    }, indent=2) + "\n")
    if not all(row["validation"]["passed"] for row in rows.values()):
        raise SystemExit("A regenerated estimator differed beyond the recorded archive checks")


if __name__ == "__main__":
    main()

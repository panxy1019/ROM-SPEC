"""Seal the matched D20/D50 continuation with its measured late serving results."""

import os
from pathlib import Path

from benchmarks.paired_rom import save_json
from phase4.horizon_report import align, index, median_ci, runtime
from phase5.cache_attribution import measure as measure_cache
from phase5.density_report import accelerator
from phase5.evidence_bundle import (
    RAW, artifact, checked_artifact, deployment_identity, dspark_model_identity, read, selected, status,
    verify_target_command,
)
from phase5.round_cost import slot_ratios
from phase5.scaling_panel import select_geometry
from phase5.shared_data_index import common_training_requests


ARMS = ("operator", "learned")
VOLUMES = ("d20", "d50")
DATA_FIELDS = {"bank", "eagle", "train_index", "train_index_sha256"}
BASE = "P5-R4-full-d20-index-001"
EXTENSION = "P5-R6-D50-index-002"
INITIAL = "P5-R4-full-d20-fit-eagle-001"
LATE = "P5-R6-eagle-scaling-long-pair-001"


def wall(run):
    if status(run) != "passed":
        raise ValueError(f"Missing completed run {run}")
    return int((RAW / run / "wall_seconds").read_text())


def unchanged_recipe(fit):
    return {k: v for k, v in fit["recipe"].items() if k not in DATA_FIELDS}


def matched_fit(fits, initial):
    expected = {arm: initial["arms"][arm]["weights_sha256"] for arm in ARMS}
    d20, d50 = (fits[volume] for volume in VOLUMES)
    if (unchanged_recipe(d20) != unchanged_recipe(d50) or d20["architecture"] != d50["architecture"]
            or d20["dev_prompts"] != d50["dev_prompts"] or d20["dev_anchors"] != d50["dev_anchors"]):
        raise ValueError("Only the training data and its index may change in this continuation")
    for fit in (d20, d50):
        recipe = fit["recipe"]
        if (set(fit["arms"]) != set(ARMS) or fit["initial_weights"] != expected
                or recipe["steps"] != 6300 or recipe["batch"] != 96
                or fit["sampling"]["requested_draws_per_arm"] != recipe["steps"] * recipe["batch"]
                or any(fit["arms"][arm]["curves"][-1]["step"] != recipe["steps"] for arm in ARMS)):
            raise ValueError("Both arms require the same observed starting weights and completed update budget")
    if d20["sampling"]["late_draws_per_batch"] != d50["sampling"]["late_draws_per_batch"]:
        raise ValueError("The paired training runs must preserve the same late-prefix exposure fraction")
    if len({fit["arms"][arm]["trainable_parameters"] for fit in fits.values() for arm in ARMS}) != 1:
        raise ValueError("The continuation and initialization contrasts must match trainable parameter count")


def expected_offset_draws(fit):
    """Compute per-arm expectations under the recorded uniform within-stratum sampling."""
    sampling = fit["sampling"]
    anchors = sampling["anchors_by_min_offset"]
    cutoff = str(sampling["late_min_offset"])
    late = sampling["late_draws_per_batch"] * fit["recipe"]["steps"]
    expected = {"0": sampling["requested_draws_per_arm"]}
    expected.update({offset: late * count / anchors[cutoff] if anchors[cutoff] else 0.0
                     for offset, count in anchors.items() if int(offset) >= int(cutoff)})
    return expected


def check_cohort(fit, definition, receipt):
    path = Path(fit["recipe"]["train_index"])
    if path.resolve() != Path(receipt["path"]) or fit["recipe"]["train_index_sha256"] != receipt["sha256"]:
        raise ValueError("The fit is not bound to the expected sealed training cohort")
    dspark, eagle = (list(map(Path, fit["recipe"][key])) for key in ("bank", "eagle"))
    left = common_training_requests(path, dspark, "dspark")
    right = common_training_requests(path, eagle, "eagle")
    all_cohorts = definition["cohorts"]
    for name, paths in (("dspark", dspark), ("eagle", eagle)):
        if [bank.name for bank in paths] != [cohort["run_ids"][name] for cohort in all_cohorts]:
            raise ValueError(f"Required every sealed {name} archive in its original order")
    included = [row for cohort in all_cohorts for key, row in cohort["requests"].items() if key in left]
    anchors = sum(row["eagle"]["anchors"] for row in included)
    if left != right or len(left) != fit["train_prompts"] or anchors != fit["train_anchors"]:
        raise ValueError("The two teachers and the fit must use the exact effective training requests and anchors")
    return set(left)


def scaling_groups(native, panel):
    offsets = {row["id"]: row["continuation_offset"] for row in panel}
    strata = {}
    for key, case in native.items():
        if len(case["rows"]) != key[0]:
            raise ValueError("The Native timing group lacks a measured sequence")
        offset, = {offsets[row["problem"]] for row in case["input_and_length"]}
        strata.setdefault((key[0], key[1], offset), []).append(key)
    return sorted(strata.items())


def native_pre_eos_pairs(traces, panel, eos_ids, candidate):
    """Summarize fixed-window timings for groups where Native reaches the horizon before EOS."""
    eos = set(eos_ids)
    if not eos:
        raise ValueError("The scaling evidence needs the published target EOS IDs")
    native = traces["native"]

    def reaches_horizon(row, horizon):
        tokens = row["output_ids"]
        return len(tokens) == horizon and not eos.intersection(tokens[:-1])

    cells = []
    for (batch, horizon, offset), keys in scaling_groups(native, panel):
        eligible = [key for key in keys if all(reaches_horizon(row, horizon) for row in native[key]["rows"])]
        agreement = {}
        pre_eos = {}
        effects = {}
        for arm, cases in traces.items():
            agreement[arm] = sum(align(cases[key], native[key])[0] for key in eligible)
            pre_eos[arm] = sum(reaches_horizon(row, horizon)
                               for key in eligible for row in cases[key]["rows"])
            if arm != candidate:
                effects[arm] = median_ci([traces[candidate][key]["raw_tokens_s"] / cases[key]["raw_tokens_s"]
                                          for key in eligible])
        cells.append(dict(batch=batch, output_tokens_each=horizon, continuation_offset=offset,
                          total_groups=len(keys), paired_groups=len(eligible), group_keys=eligible,
                          sequences=len(eligible)*batch,
                          sequences_matching_native=agreement, sequences_reaching_horizon_before_eos=pre_eos,
                          paired_speedup=effects))
    return cells


def speculative_cost_pairs(traces, panel, candidate):
    """Hold the measured per-slot wall costs fixed to locate throughput break-even."""
    left = traces[candidate]
    cells = []
    for (batch, horizon, offset), keys in scaling_groups(traces["native"], panel):
        paired = {}
        for name, control in traces.items():
            if name in ("native", candidate):
                continue
            groups = []
            for key in keys:
                align(left[key], control[key])
                groups.append(slot_ratios(left[key], control[key]))
            paired[name] = dict(
                candidate_u=median_ci([group["candidate"]["u"] for group in groups]),
                reference_u=median_ci([group["reference"]["u"] for group in groups]),
                **{metric: median_ci([group[metric] for group in groups])
                   for metric in ("new_tokens_per_slot_ratio", "wall_cost_ratio",
                                  "throughput_ratio", "candidate_u_at_equal_throughput")},
            )
        cells.append(dict(batch=batch, output_tokens_each=horizon, continuation_offset=offset,
                          paired_groups=len(keys), contrasts=paired))
    return cells


def serving_tape(report, fits, geometry, pinned, panel, panel_sha):
    named = {"native", "dspark", "dflash", "eagle3_official", "d20_operator", "d50_operator", "d50_learned"}
    if set(report["receipts"]) != named or report["candidate"] != "d50_operator":
        raise ValueError("Require the frozen continuation, learned control and official deployment references")
    raw, traces, signature = {}, {}, None
    eagle = selected("official_eagle", "P5-R4-native-official-eagle-select-001", pinned)
    official_dspark, _ = read("P5-R4-context512-dspark-001", "horizon_results.json")
    dspark = dspark_model_identity(official_dspark["protocol"])
    for arm, evidence in report["receipts"].items():
        run = f"P5-R6-eagle-scaling-{arm}-001"
        folder = RAW / run
        _, receipt = read(run, "horizon_results.json")
        spec, cases, packet = index(folder)
        verify_target_command(spec, pinned)
        actual = (runtime(spec), accelerator(folder), set(cases))
        signature = actual if signature is None else signature
        if (Path(evidence["path"]) != folder or receipt["sha256"] != evidence["result_digest"]
                or actual != signature or spec["inputs_sha256"] != panel_sha
                or spec["workload_role"] != "development-scaling" or spec.get("respect_eos", False)):
            raise ValueError(f"Mismatched measured long-panel input, runtime or result for {arm}")
        if not spec["graph"] or "True" not in packet["sampled_target_graph"]:
            raise ValueError(f"Missing real target CUDA Graph replay for {arm}")
        if arm.startswith(VOLUMES):
            volume, method = arm.split("_")
            draft = spec["phase5_eagle_student"]
            expected = fits[volume]["arms"][method]["weights_sha256"]
            if (draft["checkpoint_sha256"] != expected or draft["tree"] != geometry
                    or not packet["draft_graph_replay_shapes"]):
                raise ValueError(f"The serving tape does not use the trained weight and selected shape for {arm}")
        if arm == "eagle3_official" and deployment_identity(spec) != eagle["identity"]:
            raise ValueError("The long scaling panel needs the development-selected official EAGLE recipe")
        if arm == "dspark" and dspark_model_identity(spec) != dspark:
            raise ValueError("The long scaling panel needs the actual official DSpark teacher")
        raw[arm] = receipt
        traces[arm] = cases
    axes = {(row["batch"], row["output_tokens_each"], row["continuation_offset"]) for row in report["cells"]}
    if len(report["cells"]) != 6 or axes != {(b, 512, n) for b in (1, 4, 16) for n in (0, 512)}:
        raise ValueError("Incomplete matched early and late long-output cells")
    pre_eos = native_pre_eos_pairs(traces, panel["selection"], report["published_eos_ids"], report["candidate"])
    cost = speculative_cost_pairs(traces, panel["selection"], report["candidate"])
    by_axis = {(cell["batch"], cell["output_tokens_each"], cell["continuation_offset"]): cell for cell in cost}
    for cell in report["cells"]:
        paired = by_axis[cell["batch"], cell["output_tokens_each"], cell["continuation_offset"]]["contrasts"]
        if any(item["throughput_ratio"] != cell["paired_speedup"][arm] for arm, item in paired.items()):
            raise ValueError("Per-slot accounting and measured paired throughput differ")
    return raw, pre_eos, cost


def main():
    base, base_receipt = read(BASE, "shared_data_index.json")
    extended, extended_receipt = read(EXTENSION, "shared_data_index.json")
    old, new = base["cohorts"], extended["cohorts"]
    counts = extended["full_d50"]
    if (new[:len(old)] != old or counts["base_index_sha256"] != base_receipt["sha256"]
            or counts["base_native"] != 20_000 or counts["added_native"] != 30_000):
        raise ValueError("D50 must keep the exact 20,000 original prompts alongside the added 30,000")
    initial, initial_receipt = read(INITIAL, "student_fit.json")
    fits, receipt_by_volume, weights, exposure, ids = {}, {}, {}, {}, {}
    for volume, definition, receipt in (("d20", base, base_receipt), ("d50", extended, extended_receipt)):
        run = f"P5-R6-eagle-fit-{volume}-001"
        fit, fit_receipt = read(run, "student_fit.json")
        ids[volume] = check_cohort(fit, definition, receipt)
        fits[volume], receipt_by_volume[volume] = fit, fit_receipt
        weights[volume] = {arm: checked_artifact(RAW / run / f"{arm}-best.pt", fit["arms"][arm]["weights_sha256"])
                           for arm in ARMS}
        steps, period = fit["recipe"]["steps"], fit["recipe"]["self_fed_every"]
        self_fed_updates = sum(step % period == 0 for step in range(max(200, steps // 3), steps + 1)) if period else 0
        exposure[volume] = dict(prompts=fit["train_prompts"], anchors=fit["train_anchors"],
                                self_fed_updates_per_arm=self_fed_updates,
                                sampling=fit["sampling"], training_gpu_hours=wall(run) / 3600,
                                expected_draws_by_min_offset=expected_offset_draws(fit),
                                training_context=fit.get("training_context"),
                                cuda_memory={arm: fit["arms"][arm].get("cuda_memory") for arm in ARMS},
                                scored_positions={arm: fit["arms"][arm]["curves"][-1]["scored_training_positions"]
                                                  for arm in ARMS})
    matched_fit(fits, initial)
    if not ids["d20"] < ids["d50"] or len(ids["d50"] - ids["d20"]) != counts["added_both_teachers"]:
        raise ValueError("The D50 optimizer must see exactly the original D20 and all eligible additions")
    same_card = {accelerator(RAW / f"P5-R6-eagle-fit-{volume}-001") for volume in VOLUMES}
    if len(same_card) != 1:
        raise ValueError("Matched training requires the recorded accelerator and CUDA driver")
    capture_seconds = {name: sum(wall(cohort["run_ids"][name]) for cohort in new[len(old):])
                       for name in ("target", "dspark", "eagle")}
    freeze, freeze_receipt = read("P5-R6-eagle-scaling-select-001", "selected.json")
    if freeze != select_geometry():
        raise ValueError("The serving shape must be reproducible from short development measurements")
    flags = freeze["winner"]["flags"]
    start = flags.index("--phase5-eagle-tree") + 1
    geometry = list(map(int, flags[start:start + 3]))
    panel, panel_receipt = read("P5-R6-eagle-scaling-panel-001", "scaling_development.json")
    pinned, _ = read("P5-R3-public-target-reference-001", "pinned_target.json")
    report, report_receipt = read(LATE, "paired_horizons.json")
    raw, pre_eos, cost = serving_tape(report, fits, geometry, pinned["target"], panel, panel_receipt["sha256"])
    output = Path(os.environ["ROM_NEXT_RUN"])
    curves, curves_receipt = read("P5-R6-eagle-scaling-curves-001", "learning_curves.json")
    curve_sources = {str(RAW / source["run"] / "student_fit.json"): source["sha256"]
                     for source in receipt_by_volume.values()}
    if curves["sources"] != curve_sources:
        raise ValueError("The development curves must use these completed fit artifacts")
    learning = dict(data=curves_receipt, figure=artifact(Path(curves_receipt["path"]).with_suffix(".pdf")))
    save_json(output / "scaling_evidence.json", dict(
        development_learning_curves=learning,
        matched_a40_cache_attribution={volume: measure_cache(volume) for volume in VOLUMES},
        data=dict(d20=base_receipt, d50=extended_receipt, d50_coverage=counts, capture_gpu_seconds=capture_seconds),
        training=dict(initial=initial_receipt, receipts=receipt_by_volume, weights=weights, exposure=exposure,
                      offset_expectation_scope="Uniform sampling within the recorded strata. These are expectations per arm.",
                      scored_position_scope="Identical per-volume random anchor draws and optimizer updates. "
                                            "Self-fed updates condition deeper positions on each student's own "
                                            "correct prefix, so scored-position totals can differ.",
                      cuda_memory_scope="Absolute PyTorch CUDA allocator counts during each arm, including "
                                        "the shared tensors already on the device. Null for pre-instrumentation fits."),
        serving=dict(panel=panel_receipt, freeze=freeze_receipt, shape=geometry, summary=report_receipt, raw=raw,
                     candidate_u_ceiling=min(geometry[0] + 1, geometry[2]),
                     cells=report["cells"], native_pre_eos_pairs=pre_eos, observed_work_cost=cost,
                     work_cost_scope="Wall time amortizes prefill and drain over measured active verifier slots. "
                                     "Break-even acceptance holds that observed cost fixed."),
    ))
    print("Verified nested D50, equal-budget continuations, weight bytes and matched early/late service", flush=True)


if __name__ == "__main__":
    main()

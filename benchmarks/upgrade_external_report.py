"""Audit Stage 2 counts, summarize paired timings, and render the external table."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from benchmarks import paired_rom as p, upgrade_horizon as horizon
from benchmarks.upgrade_external import CAP, MODEL_KEYS
from benchmarks.upgrade_external_dense import OUT, WINDOWS, read, tensor_bytes
from src.certificate import StateCertificate


LABELS = {"q8": "Qwen3-8B", "l8": "Llama-3.1-8B", "q14": "Qwen3-14B"}
METHODS = {"hf_graph": "HF graph", "rom_graph": "ROM-Spec", "recycling": "Token Recycling", "dense": "Dense-4096"}
PAPER = Path("results/paper_artifacts/icml_latex")
CALIBRATION = Path("results/icml-upgrade/certificate-calibration/summary.json")
MIB = 1024 ** 2


def measure_distribution(values):
    lo, middle, hi = np.quantile(values, [.25, .5, .75])
    return {"median": float(middle), "q1": float(lo), "q3": float(hi)}


def calibration_costs():
    if not CALIBRATION.exists():
        return {}, None
    raw = json.loads(CALIBRATION.read_text())
    durations = {}
    for model, key in {"q8": "qwen", "l8": "llama", "q14": "q14"}.items():
        target = raw["targets"][key]
        phases = dict(archive_load=target["archive_setup_wall_ms"] / 1000,
                      exact_reference=target["reference_preparation_wall_ms"] / 1000,
                      aligned_trajectories=target["trajectory_preparation_wall_ms"] / 1000,
                      scale_and_router_fit=target["fit_wall_ms"]["median"] / 1000,
                      threshold=target["calibration_wall_ms"]["median"] / 1000)
        durations[model] = {"phases_seconds": phases, "total_seconds": sum(phases.values()),
                            "fit_problems": target["fit_problems"],
                            "calibration_problems": target["calibration_problems"]}
    return durations, {"source": str(CALIBRATION), "sha256": p.file_digest(CALIBRATION),
                       "hardware": raw["hardware"], "method": raw["method"]}


def ledger_for_rom(stage1):
    settings = stage1["rom"]
    path = Path(settings["path"])
    cert_path = Path(settings["tree_certificate"]["path"])
    if p.file_digest(path) != settings["sha256"] or p.file_digest(cert_path) != settings["tree_certificate"]["sha256"]:
        raise ValueError("ROM artifact and certificate must match the timed artifacts")
    archive = read(path)
    state = archive["state"]
    actual_dtype = getattr(torch, settings["dtype"])
    float_bytes = torch.empty((), dtype=actual_dtype).element_size()
    tensors = {k: v.numel() * float_bytes if v.is_floating_point() else tensor_bytes(v) for k, v in state.items()}
    cert = StateCertificate.load(cert_path)
    certificate_tensors = sum(tensor_bytes(v) for v in vars(cert).values() if isinstance(v, torch.Tensor))
    routing_gpu_bytes = sum(tensor_bytes(v) for v in cert.routing_parameters("cpu"))
    short_size = settings["tree_certificate"]["fixed_shortlist_size"]
    shortlist_bytes = short_size * 8
    shortlist_head_bytes = short_size * (state["head_weight"].shape[-1] + 1) * float_bytes
    policy = Path(settings["adaptive_tree_budget"]["path"])
    extra_map_bytes = shortlist_bytes + certificate_tensors + routing_gpu_bytes
    runtime_weights = sum(tensors.values()) + extra_map_bytes
    host_metadata = (policy.stat().st_size + len(json.dumps(cert.metadata).encode("utf-8"))
                     + len(json.dumps(archive["config"], default=str).encode("utf-8")))
    return dict(drafter_tensor_bytes=tensors, certificate_tensors=certificate_tensors,
                routing_gpu_bytes=routing_gpu_bytes, shortlist_ids_gpu_bytes=shortlist_bytes,
                local_shortlist_head_bytes=shortlist_head_bytes,
                device_persistent_bytes=runtime_weights,
                host_metadata_bytes=host_metadata,
                learned_embedding_params=state["embedding_lookup"].numel(),
                closure_params=sum(v.numel() for k, v in state.items() if k.startswith("residual.")),
                archive_bytes=path.stat().st_size, certificate_archive_bytes=cert_path.stat().st_size,
                historical_fit_seconds=None, historical_calibration_seconds=None)


def summarise_arm(name, pairs, batch, budget, boot, reference="hf_graph"):
    arms = [cell["arms"][name] for cell in pairs]
    base = [cell["arms"][reference] for cell in pairs]
    seconds = np.asarray([run["seconds"] for run in arms])
    graph_seconds = np.asarray([run["seconds"] for run in base])
    if any(not math.isfinite(t) or t <= 0 for t in seconds):
        raise ValueError("Retained timing observations must be finite and positive")
    ratio = graph_seconds / seconds
    low, high = np.quantile(np.median(ratio[boot], axis=1), [.025, .975])
    if any(len(run["tokens"]) != batch or any(len(row) != budget for row in run["tokens"]) for run in arms):
        raise ValueError("Every arm must deliver the same fixed token count")
    counts = dict(prefill=sum(run.get("prefill_calls", run.get("prefill", 0)) for run in arms),
                  verifier_calls=sum(run.get("verify_calls", run.get("decode", 0)) for run in arms),
                  accepted=sum(run.get("matched_draft", 0) for run in arms),
                  committed=sum(run.get("committed_by_verification", batch * (budget - 1)) for run in arms),
                  physical_queries=sum(run.get("verify_scheduled_row_tokens", batch * (budget - 1)) for run in arms))
    denom = batch * counts["verifier_calls"]
    if counts["committed"] != batch * len(arms) * (budget - 1) or counts["prefill"] != len(pairs):
        raise ValueError("Retained rows omitted prefill or target commits")
    acceptance = counts["accepted"] / denom
    commits = counts["committed"] / denom
    if not 0 < counts["committed"] <= denom + counts["accepted"]:
        raise ValueError("Malformed scheduled verifier slot counters")
    first_divergence = {}
    token_matches = 0
    for cell, current, native in zip(pairs, arms, base):
        for pid, predicted, expected in zip(cell["ids"], current["tokens"], native["tokens"]):
            diffs = [i for i, ids in enumerate(zip(predicted, expected)) if ids[0] != ids[1]]
            token_matches += budget - len(diffs)
            if diffs:
                first_divergence[pid] = diffs[0]
    output_tokens = batch * len(pairs) * budget
    return dict(method=name, throughput=measure_distribution(batch * budget / seconds),
                pooled_tokens_per_second=float(output_tokens / seconds.sum()),
                native_graph_speedup={**measure_distribution(ratio), "ci95_lo": float(low), "ci95_hi": float(high)},
                acceptance_per_scheduled_slot=acceptance, nominal_tau=1 + acceptance,
                commits_per_scheduled_slot=commits, counts=counts,
                prompt_count=batch * len(pairs), token_matches=token_matches,
                exact_sequences=batch * len(pairs) - len(first_divergence), first_divergence=first_divergence,
                peak_cuda_bytes_in_shared_process=max((x.get("peak_cuda_bytes", x.get("peak_vram_bytes", 0))
                                                       for x in arms), default=0) or None,
                max_over_starting_cuda_bytes=max((x.get("peak_cuda_bytes", 0) - x.get("base_cuda_bytes", 0) for x in arms),
                                                default=0) or None)


def compare(key, fit):
    stage1_path = horizon.OUT / f"{key}.json"
    stage2_path = OUT / f"{key}.json"
    stage1 = json.loads(stage1_path.read_text())
    stage2 = json.loads(stage2_path.read_text())
    cohort = stage1["cohort"]
    if (not stage1["complete"] or not stage2["complete"] or stage2["smoke"] or
            stage2["cohort"] != cohort or stage2["stage1_sha256"] != p.file_digest(stage1_path) or
            stage2["capacity"] != stage1["capacity"] or stage2["budget"] != stage1["budget"]):
        raise ValueError("External rows differ from the frozen timing cohort or runtime")
    budget = stage2["budget"]
    rom = ledger_for_rom(stage1)
    recycling = stage2["recycling"]["adjacency_bytes"] + stage2["recycling"]["topology_bytes"]
    if recycling >= 2 * MIB:
        raise ValueError("Token Recycling exceeded the preregistered storage budget")
    models = []
    for batch in (1, 4):
        older = [pair for pair in stage1["pairs"] if pair["batch"] == batch]
        pairs = [pair for pair in stage2["pairs"] if pair["batch"] == batch]
        expected = cohort["groups"][str(batch)]
        if [x["ids"] for x in older] != expected or [x["ids"] for x in pairs] != expected:
            raise ValueError("The staged runs did not retain the same complete groups")
        for pair in pairs:
            for name in stage2["methods"]:
                obs = pair["arms"][name]
                if name == "hf_graph":
                    if obs["decode"] != budget - 1:
                        raise ValueError("HF graph skipped the fixed horizon")
                    continue
                if obs["max_verify_queries_per_row"] > CAP or obs["verify_calls"] != sum(
                    v for k, v in obs.items() if k.startswith("target_graph_width_")
                ):
                    raise ValueError("External verification exceeded the capture policy")
        rng = np.random.default_rng(56380)
        strata = [[i for i, group in enumerate(pairs) if group["task"] == task] for task in horizon.DATASETS]
        boot = np.concatenate([rng.choice(s, (10000, len(s)), replace=True) for s in strata], axis=1)
        arm_data = {name: summarise_arm(name, pairs, batch, budget, boot) for name in stage2["methods"]}
        arm_data["rom_graph"] = summarise_arm("rom_graph", older, batch, budget, boot)
        sizes = {"hf_graph": 0, "recycling": recycling,
                 "rom_graph": rom["device_persistent_bytes"] + rom["host_metadata_bytes"]}
        if "dense" in arm_data:
            sizes["dense"] = sum(fit["persistent_bytes"].values())
        for name, summary in arm_data.items():
            summary["incremental_persistent_drafter_bytes"] = sizes[name]
            host = sizes[name] if name == "recycling" else rom["host_metadata_bytes"] if name == "rom_graph" else 0
            summary["host_persistent_drafter_bytes"] = host
            summary["device_persistent_drafter_bytes"] = sizes[name] - host
            shared_view_bytes = 0
            if name == "dense":
                shared_view_bytes = (stage2["recycling"]["adjacency_bytes"] // (4 * stage2["recycling"]["k"])) * 128 * 2
            summary["shared_target_embedding_view_bytes"] = shared_view_bytes
            summary["full_logical_drafter_bytes"] = sizes[name] + shared_view_bytes
            summary["drafter_cuda_graph_allocated_bytes"] = (
                stage2["capture"][str(batch)]["dense_proposer_allocated_bytes"] if name == "dense" else None)

        def front(counter):
            speed = {name: counter(row) for name, row in arm_data.items()}
            return [name for name in arm_data if not any(
                sizes[other] <= sizes[name] and speed[other] >= speed[name]
                and (sizes[other] < sizes[name] or speed[other] > speed[name])
                for other in arm_data if other != name
            )]

        # The ROM block is separately paired against Stage 1 HF graph. The
        # external candidates have a fresh, simultaneous Stage 2 HF graph.
        graph_repro = summarise_arm("hf_graph", older, batch, budget, boot)
        rom_group_ratios = np.array([x["arms"]["hf_graph"]["seconds"] / x["arms"]["rom_graph"]["seconds"] for x in older])
        normalized_comparisons = {}
        for name in stage2["methods"]:
            external_group_ratios = np.array([x["arms"]["hf_graph"]["seconds"] / x["arms"][name]["seconds"] for x in pairs])
            contrasts = rom_group_ratios / external_group_ratios
            low, high = np.quantile(np.median(contrasts[boot], axis=1), [.025, .975])
            normalized_comparisons[name] = {**measure_distribution(contrasts), "ci95_lo": float(low), "ci95_hi": float(high)}
        repeated_graph_exact = sum(a == b for original, fresh in zip(older, pairs) for a, b in zip(
            original["arms"]["hf_graph"]["tokens"], fresh["arms"]["hf_graph"]["tokens"]))
        models.append(dict(key=key, model=LABELS[key], batch=batch, arm_data=arm_data,
                           stage1_hf_graph_repeat=graph_repro["throughput"], graph_repeat_exact_sequences=repeated_graph_exact,
                           rom_over_external_stage_normalized=normalized_comparisons, rom_residency=rom,
                           recycling_residency=stage2["recycling"],
                           nondominated_median_throughput=front(lambda row: row["throughput"]["median"]),
                           nondominated_paired_graph_ratio=front(lambda row: row["native_graph_speedup"]["median"]),
                           source_stage1_sha256=p.file_digest(stage1_path), source_stage2_sha256=p.file_digest(stage2_path)))
    return models


def render_main(cells, calibration):
    terminator = " \\\\"
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{External drafter comparisons on the same NVIDIA A40 and 64 held-out prompts with 128 generated tokens. The external arms share one interleaved HF graph control. ROM-Spec uses its own paired HF graph run from Table~\ref{tab:longhorizon}. Throughput is the median group rate and speed is the median paired ratio. Extra storage includes persistent drafter tensors, lookup tables and metadata. CPU calibration starts from archived states and sums one-time preparation, warmed certificate fitting and conformal quantile selection.}",
             r"\label{tab:upgrade-external}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}ll rr rr rr@{}}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{\(B=1\)} & \multicolumn{2}{c}{\(B=4\)} \\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Target & Method & Extra MiB & Cal.\ (s) & tok/s & Speed & tok/s & Speed \\",
             r"\midrule"]
    for idx, model in enumerate(MODEL_KEYS):
        single, four = (cell for cell in cells if cell["key"] == model)
        for name in ("hf_graph", "recycling", "dense", "rom_graph"):
            if name not in single["arm_data"]:
                continue
            a, b = (cell["arm_data"][name] for cell in (single, four))
            cal = calibration.get(model, {}).get("total_seconds") if name == "rom_graph" else (
                None if name == "hf_graph" else 0.0)
            values = (single["model"] if name == "hf_graph" else "", METHODS[name],
                      f"{a['incremental_persistent_drafter_bytes'] / MIB:.2f}",
                      "--" if cal is None else f"{cal:.2f}",
                      f"{a['throughput']['median']:.1f}", f"{a['native_graph_speedup']['median']:.2f}",
                      f"{b['throughput']['median']:.1f}", f"{b['native_graph_speedup']['median']:.2f}")
            lines.append(" & ".join(values) + terminator)
        if idx + 1 < len(MODEL_KEYS):
            lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def render_appendix(cells, fit, calibration):
    terminator = " \\\\"
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{External acceptance and greedy agreement on the fixed-horizon cohort. The denominator \(BV\) uses the original \(B\) row slots for each verification call \(V\), including finished rows. \(a\) counts accepted draft edges, \(u\) counts post-prefill commits, and \(\tau=1+a\). Exact counts complete sequences equal to the same-block HF graph. Speed intervals are paired bootstrap percentiles over whole groups within each task, conditional on the measured request order.}",
             r"\label{tab:upgrade-external-acceptance}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lr l rrr rr@{}}", r"\toprule",
             r"Target & \(B\) & Method & \(a\) & \(\tau\) & \(u\) & Exact & Speed [95\% interval] \\",
             r"\midrule"]
    for idx, cell in enumerate(cells):
        for name in ("recycling", "dense", "rom_graph"):
            if name not in cell["arm_data"]:
                continue
            item = cell["arm_data"][name]
            speed = item["native_graph_speedup"]
            values = (cell["model"] if name == "recycling" else "", str(cell["batch"]) if name == "recycling" else "",
                      METHODS[name], f"{item['acceptance_per_scheduled_slot']:.3f}", f"{item['nominal_tau']:.3f}",
                      f"{item['commits_per_scheduled_slot']:.3f}", f"{item['exact_sequences']}/{item['prompt_count']}",
                      rf"\({speed['median']:.2f}\ [{speed['ci95_lo']:.2f},{speed['ci95_hi']:.2f}]\)")
            lines.append(" & ".join(values) + terminator)
        if idx + 1 < len(cells):
            lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    replay = fit["full_state_receipts"]
    labels = sum(x["labels_equal"] for x in replay)
    states = sum(x["rows"] for x in replay)
    equal_z = sum(x["projection_entries_equal"] for x in replay)
    z_entries = sum(x["projection_entries"] for x in replay)
    replay_sec = sum(x["full_state_replay_seconds"] for x in replay)
    q8 = [c for c in cells if c["key"] == "q8"]
    lines.extend(["", r"\begin{table}[t]", r"\centering", r"\small",
                  r"\caption{Qwen3-8B drafter fit and storage. The timed ROM keeps its full FP32 projected head resident. Dense-4096 reuses a view of the target token embeddings. The local head counts an 8,192-token weight and bias slice. Prep, replay and fit times are outside inference.}",
                  r"\label{tab:upgrade-external-storage}", r"\scriptsize",
                  r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
                  r" & Recycling & Dense-4096 & ROM-Spec \\", r"\midrule",
                  "Extra persistent MiB & " + " & ".join(f"{q8[0]['arm_data'][name]['incremental_persistent_drafter_bytes'] / MIB:.2f}" for name in ("recycling", "dense", "rom_graph")) + terminator,
                  f"Local head MiB & -- & {(fit['persistent_bytes']['head'] + fit['persistent_bytes']['bias']) / MIB:.2f} & "
                  f"{q8[0]['rom_residency']['local_shortlist_head_bytes'] / MIB:.2f}" + terminator,
                  f"Replay s & 0 & {replay_sec:.1f} & --" + terminator,
                  f"Fit prep s & 0 & {fit['fit_preparation_seconds']:.1f} & --" + terminator,
                  f"Optimizer s & 0 & {fit['optimizer_seconds']:.1f} & --" + terminator,
                  (r"Calibration s & 0 & 0 & " + ("--" if "q8" not in calibration else f"{calibration['q8']['total_seconds']:.2f}") + terminator),
                  r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
                  r"\paragraph{External-drafter provenance.}",
                  (r"Token Recycling uses Luo et al.'s online target-successor lookup and static imbalanced tree "
                   r"\citep{recycle}. The common 28-query version filters their tree to three alternatives per token, "
                   r"keeps a six-token primary draft path, and overwrites duplicate rows by last occurrence. "
                   r"The table starts empty for each batch-size sweep and persists across requests in the frozen order. "
                   r"The three targets share the same implementation. A name search in the project and shared model directories, "
                   r"plus the local cache, found no compatible EAGLE-2 or EAGLE-3 checkpoint within the inspected paths."),
                  (rf"Dense-4096 updates all 4,096 features with a {fit['trainable_parameters']:,}-parameter residual MLP and scores the same "
                   rf"8,192 target token IDs as ROM-Spec. It completes one shuffled pass through all {fit['unique_sampled_starts']:,} "
                   rf"eligible four-step windows before resampling, with {fit['updates']:,} AdamW updates in total. "
                   rf"Frozen BF16 target replay supplied {states:,} scaled-bank full states. Re-encoding matched {equal_z:,}/{z_entries:,} archived coordinates and "
                   rf"{labels:,}/{states:,} replayed greedy labels agreed. The original base-bank full states supply the remaining training rows. "
                   r"The fit uses the archived greedy labels for the shared cross-entropy objective. "
                   r"The benchmark uses a six-step score beam with 28 target queries and a shared full-target verifier. Historical ROM optimizer time is unavailable in these receipts."), "",
                  (rf"The Dense-4096 embedding view references {q8[0]['arm_data']['dense']['shared_target_embedding_view_bytes'] / MIB:.2f} MiB "
                   rf"of the shared target, for {q8[0]['arm_data']['dense']['full_logical_drafter_bytes'] / MIB:.2f} MiB of logical drafter tensors. "
                   rf"ROM-Spec retains {q8[0]['rom_residency']['learned_embedding_params']:,} learned token-lookup coefficients in addition to its "
                   rf"{q8[0]['rom_residency']['closure_params']:,} closure parameters. "
                   r"The Recycling table resides in host memory. Dense and ROM-Spec keep their drafter tensors on the A40. "
                   r"The run receipts also record peak CUDA allocations with shared graph arenas present."), ""])
    for cell in q8:
        absolute = ", ".join(METHODS[name] for name in cell["nondominated_median_throughput"])
        relative = ", ".join(METHODS[name] for name in cell["nondominated_paired_graph_ratio"])
        sentence = rf"For Qwen3-8B at \(B={cell['batch']}\), the median throughput--storage frontier includes {absolute}."
        if absolute != relative:
            sentence += rf" Using the same-block HF graph speed ratios yields {relative}."
        lines.extend([sentence, ""])
    if calibration:
        lines.extend([r"\begin{table*}[t]", r"\centering", r"\small",
                      r"\caption{ROM certificate setup and calibration on one pinned AMD EPYC 7542 core. Conformal quantile selection is in milliseconds and other times are in seconds. The reference phase scores the full frozen target head on aligned archived states. Fit and quantile are medians of 24 warmed runs. Total sums those medians and the three one-shot preparation phases. Policy-tail tuning, drafter training and state acquisition belong to separate offline phases. The first process optimizer call took 13.29 seconds of wall time.}",
                      r"\label{tab:upgrade-calibration-breakdown}", r"\scriptsize",
                      r"\begin{tabular}{@{}l rr rrrrrr@{}}", r"\toprule",
                      r"Target & Fit tasks & Cal.\ tasks & Load & Trajectories & Reference & Fit & Quantile (ms) & Total \\", r"\midrule"])
        for key in MODEL_KEYS:
            details = calibration[key]
            timings = details["phases_seconds"]
            values = [LABELS[key], str(details["fit_problems"]), str(details["calibration_problems"])]
            values.extend(f"{timings[name]:.3f}" for name in ("archive_load", "aligned_trajectories", "exact_reference",
                                                              "scale_and_router_fit"))
            lines.append(" & ".join([*values, f"{1000 * timings['threshold']:.3f}", f"{details['total_seconds']:.3f}"]) + terminator)
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def main():
    fit = json.loads((OUT / "dense_fit.json").read_text())
    if fit["windows"] != WINDOWS or fit["unique_sampled_starts"] != WINDOWS:
        raise ValueError("The full-width fit did not use every eligible four-step window")
    cells = [summary for model in MODEL_KEYS for summary in compare(model, fit)]
    calibration, calibration_receipt = calibration_costs()
    p.save_json(OUT / "summary.json", {"cells": cells, "dense_fit": fit, "calibration": calibration,
                                      "calibration_receipt": calibration_receipt,
                                      "local_eagle_probe": (OUT / "eagle_local_probe.log").read_text()})
    (PAPER / "upgrade_external.tex").write_text(render_main(cells, calibration), encoding="utf-8")
    (PAPER / "upgrade_external_appendix.tex").write_text(render_appendix(cells, fit, calibration), encoding="utf-8")
    for cell in cells:
        if cell["key"] == "q8":
            print(f"Qwen3-8B B{cell['batch']} throughput/memory frontier: {cell['nondominated_median_throughput']}")
            print(f"Qwen3-8B B{cell['batch']} graph-relative/memory frontier: {cell['nondominated_paired_graph_ratio']}")


if __name__ == "__main__":
    main()

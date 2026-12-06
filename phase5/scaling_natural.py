"""Pair the EAGLE scaling contrast on a sealed natural-EOS workload."""

import os
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import save_json
from phase2.variants_report import strongest_bootstrap
from phase3.serve_compare import COUNTS, RESULT, SLO, aligned_result, endpoints, load_contract, pair_cells
from phase5.comparative_evidence import goodput_attribution
from phase5.density_report import accelerator
from phase5.evidence_bundle import RAW, read, verify_target_runtime
from phase5.recent_natural_panel import CONTROLS
from phase5.slo_attribution import summarize as slo_attribution


PANEL = "P5-R7-dspark-recent-natural-panel-001"
REFERENCES = "P5-R7-recent-natural-pair-001"
SHAPE = "P5-R6-eagle-scaling-select-001"
STUDENTS = ("d20_operator", "d50_learned", "d50_operator")
CANDIDATE = "d50_operator"


def comparisons():
    panel, panel_receipt = read(PANEL, "recent_natural_arrivals.json")
    contract, digest = load_contract(Path(panel_receipt["path"]), False)
    traces = contract["traces"]
    reference, ref_receipt = read(REFERENCES, "openloop_comparison.json")
    if (panel != contract or reference["diagnostic"] or reference["workload"] != "natural"
            or reference["arrival_sha256"] != digest):
        raise ValueError("Both generations of the compact student need the sealed reference workload")

    selected, geometry_receipt = read(SHAPE, "selected.json")
    flags = selected["winner"]["flags"]
    flag = flags.index("--phase5-eagle-tree") + 1
    geometry = list(map(int, flags[flag:flag + 3]))
    pinned, _ = read("P5-R3-public-target-reference-001", "pinned_target.json")
    observed, receipts = {}, {}
    runtime = None
    for name in (*CONTROLS, *STUDENTS):
        student = name in STUDENTS
        run = f"P5-R6-eagle-natural-{name}-001" if student else f"P5-R7-recent-natural-{name}-001"
        _, source = read(run, RESULT)
        folder = RAW / run
        data, receipt = aligned_result(folder / RESULT, "pod_eagle" if student else name, traces, digest, "natural")
        gpu = accelerator(folder)
        current = receipt["runtime"], gpu
        verify_target_runtime(current[0]["target"], current[0]["dtype"], pinned["target"])
        graph_replay = receipt["graph_enabled"] and receipt["graph_observed"]
        if name == "rom" and not receipt["graph_enabled"]:
            graph_replay = bool(receipt["draft_graph_replay_shapes"])
        if (runtime is not None and runtime != current) or not graph_replay:
            raise ValueError(f"Mismatched resource contract or unobserved CUDA Graph for {name}")
        runtime = current
        if student:
            volume, method = name.split("_")
            fit, fit_receipt = read(f"P5-R6-eagle-fit-{volume}-001", "student_fit.json")
            draft = receipt["deployment"]["phase5_eagle_student"]
            if (draft["checkpoint_sha256"] != fit["arms"][method]["weights_sha256"] or draft["tree"] != geometry
                    or not receipt["draft_graph_replay_shapes"] or not receipt["deployment"].get("phase5_target_graph")):
                raise ValueError(f"{name} did not run its trained weights on the shared graph geometry")
            source["fit"] = fit_receipt
        elif receipt != reference["receipts"][name]:
            raise ValueError(f"The sealed performance reference changed for {name}")
        observed[name] = data
        receipts[name] = dict(source=source, runtime=receipt)

    domains = {row["id"]: row["domain"] for row in panel["selection"]}
    rates = []
    other = [name for name in observed if name != CANDIDATE]
    for rate in panel["rates"]:
        keys = [trace["trace"] for trace in traces if trace["rate"] == rate]
        if len(keys) != 3:
            raise ValueError("Each offered rate needs the same three frozen arrival blocks")
        points = {name: [rows[key]["stats"] for key in keys] for name, rows in observed.items()}
        goodput = {name: [row["slo_tokens_s"] for row in stats] for name, stats in points.items()}
        strongest = max(CONTROLS, key=lambda name: median(goodput[name]))
        arms = {}
        for name, stats in points.items():
            samples = list(map(endpoints, stats))
            center = {key: median(present) if (present := [sample[key] for sample in samples if sample[key] is not None])
                      else None for key in samples[0]}
            totals = {key: sum(point[key] for point in stats) for key in COUNTS}
            peak = max(point["peak_nvml_used_bytes"] or 0 for point in stats)
            arms[name] = dict(median=center, totals=totals, peak_nvml_used_bytes=peak or None, by_trace=stats)
        rates.append(dict(
            rate=rate, trace_ids=keys, arms=arms, strongest_observed_reference=strongest,
            slo_misses=slo_attribution(observed, strongest, keys, SLO, domains=domains),
            paired={name: pair_cells(observed[CANDIDATE], observed[name], keys) for name in other},
            strongest_reference_goodput_ratio_ci95=strongest_bootstrap(
                goodput[CANDIDATE], [goodput[name] for name in CONTROLS], 193327),
            common_work_attribution={name: goodput_attribution(observed[CANDIDATE], observed[name], keys)
                                     for name in dict.fromkeys(("d20_operator", "d50_learned", strongest))},
        ))
    return dict(candidate=CANDIDATE, panel=panel_receipt, source_control_report=ref_receipt,
                geometry=geometry, geometry_selection=geometry_receipt, ttft_slo_s=SLO[0], tpot_slo_s=SLO[1],
                bootstrap_unit="Whole matched arrival block within offered rate",
                baseline_scope="All named strong references are previously measured on the same frozen panel "
                               "and runtime. Strongest observed uses service speed; quality is evaluated separately.",
                receipts=receipts, rates=rates)


if __name__ == "__main__":
    report = comparisons()
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "scaling_natural_comparison.json", report)
    print("Paired D50 and D20 natural-EOS SGLang serving on the frozen arrival blocks", flush=True)

"""Explain measured serving ratios through accepted work per verifier slot and wall cost."""

import argparse
import math
import os
from collections import defaultdict
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.horizon_report import align, index, median_ci, runtime


def rate(case):
    tokens = case["output_tokens"] - len(case["rows"])
    slots = case["verification_row_passes"]
    seconds = case["seconds"]
    if slots <= 0 or tokens <= 0 or seconds <= 0:
        raise ValueError("The matched speculative experiment needs measured verifier slots and positive work")
    useful = tokens / slots
    if not math.isclose(case["realized_u"], useful, rel_tol=1e-10):
        raise ValueError("The serving receipt uses a different useful-token denominator")
    return dict(u=useful, wall_ms_per_active_slot=1000 * seconds / slots,
                verification_slots=slots, emitted=case["output_tokens"])


def slot_ratios(candidate, reference):
    left, right = rate(candidate), rate(reference)
    if left["emitted"] != right["emitted"]:
        raise ValueError("A fixed benchmark cannot change the numerator between arms")
    cost_ratio = left["wall_ms_per_active_slot"] / right["wall_ms_per_active_slot"]
    acceptance_ratio = left["u"] / right["u"]
    speed = candidate["raw_tokens_s"] / reference["raw_tokens_s"]
    if not math.isclose(speed, acceptance_ratio / cost_ratio, rel_tol=1e-10):
        raise ValueError("The matched throughput and useful-work accounting do not reconcile")
    return dict(candidate=left, reference=right, new_tokens_per_slot_ratio=acceptance_ratio,
                wall_cost_ratio=cost_ratio, throughput_ratio=speed,
                candidate_u_at_equal_throughput=right["u"] * cost_ratio)


def compare(label, candidate, reference):
    for path in (candidate, reference):
        if (path / "status").read_text().strip() != "passed":
            raise ValueError(f"Require an actual completed serving experiment at {path}")
    pa, a, ra = index(candidate)
    pb, b, rb = index(reference)
    if (runtime(pa) != runtime(pb) or a.keys() != b.keys() or pa["cap"] != pb["cap"]
            or pa["graph"] != pb["graph"] or pa["repetitions"] != 1 or pb["repetitions"] != 1):
        raise ValueError("The target runtime, measured verifier width and independent groups must pair")
    for spec, receipt in ((pa, ra), (pb, rb)):
        if spec["graph"] and "True" not in receipt["sampled_target_graph"]:
            raise ValueError("Requiring the target graph is insufficient without actual graph replay")
        if spec["family"] == "rom" and not receipt["draft_graph_replay_shapes"]:
            raise ValueError("Require actual drafting on the declared graph")
    cells = defaultdict(list)
    for key in sorted(a):
        actual, control = a[key], b[key]
        align(actual, control)
        cell = (key[0], key[1], key[4] if len(key) > 4 else None)
        cells[cell].append(dict(group=key[3], **slot_ratios(actual, control)))
    reports = []
    for (batch, output_tokens, context), groups in cells.items():
        metrics = ("new_tokens_per_slot_ratio", "wall_cost_ratio", "throughput_ratio", "candidate_u_at_equal_throughput")
        reports.append(dict(batch=batch, output_tokens=output_tokens, input_context=context, groups=groups,
                            candidate_u=median_ci([r["candidate"]["u"] for r in groups]),
                            reference_u=median_ci([r["reference"]["u"] for r in groups]),
                            **{name: median_ci([r[name] for r in groups]) for name in metrics}))
    return dict(contrast=label, cells=reports, physical_width=pa["cap"], target_graph=pa["graph"],
                receipts={name: dict(path=str(path), sha256=file_digest(path / "horizon_results.json"))
                          for name, path in (("candidate", candidate), ("reference", reference))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=3, action="append", required=True, metavar=("LABEL", "CANDIDATE", "REFERENCE"))
    args = parser.parse_args()
    results = [compare(name, Path(left), Path(right)) for name, left, right in args.pair]
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "round_cost.json", dict(
        results=results, scope="Paired fixed-output SGLang experiments. Per-slot wall cost amortizes prefill, "
                               "scheduling and full drain across observed active-sequence verifier passes. "
                               "Equal-throughput u holds that measured cost fixed, without inferring new "
                               "acceptance or runtime. The independent unit is the atomic request group.",
    ))
    for contrast in results:
        for cell in contrast["cells"]:
            print(contrast["contrast"], cell["batch"], {
                key: round(cell[key]["median"], 6) for key in ("candidate_u", "reference_u", "wall_cost_ratio",
                                                            "throughput_ratio", "candidate_u_at_equal_throughput")
            }, flush=True)


if __name__ == "__main__":
    main()

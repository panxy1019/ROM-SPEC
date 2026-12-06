"""Pair a measured adaptive C2 policy with the same fixed C2 under continuous batching."""

from argparse import Namespace
from collections import deque
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase3.serve_compare import report
from phase5.adaptive import counts, load


RAW = Path("results/raw")
ADAPTIVE = RAW / "P5-R4-mixed-v4_c2_adapt-001"
FIXED = RAW / "P5-R4-mixed-c2-001"
POLICY = RAW / "P5-R3-adaptive-policy-001" / "adaptive_policy.json"
TRACES = RAW / "P5-R2-mixed-panel-001" / "mixed_arrivals.json"


def observed(run):
    if (run / "status").read_text().strip() != "passed":
        raise ValueError(f"Expected a completed measured deployment at {run}")
    data = json.loads((run / "openloop_results.json").read_text())
    if data["protocol"]["smoke"]:
        raise ValueError("Use the independent mixed-arrival panel")
    return data


def server_options(protocol):
    argv = protocol["argv"].copy()
    argv[argv.index("--port") + 1] = "*"
    return argv


def verify_controls(adaptive, fixed, policy_sha, policy):
    a, b = adaptive["protocol"], fixed["protocol"]
    if ((a["arm"], b["arm"]) != ("v4_c2_adapt", "c2") or a["runtime"] != b["runtime"]
            or a["deployment"]["v3"] != b["deployment"]["v3"] or server_options(a) != server_options(b)
            or not all(item["draft_graph_replay_shapes"] for item in (adaptive, fixed))
            or adaptive["graph_observed"] != fixed["graph_observed"]
            or any(key not in a["argv"] for key in ("--disable-cuda-graph", "--disable-overlap-schedule"))):
        raise ValueError("The fixed and adaptive arms must use the same C2 checkpoint and runtime")
    planned = a["deployment"]["phase5_policy"]
    if (planned["sha256"] != policy_sha or planned["config"] != policy
            or planned["physical_width_max"] != b["query_width"]
            or "phase5_policy" in b["deployment"]):
        raise ValueError("Expected the fitted policy and a matching fixed-width C2 reference")


def paired_widths(adaptive, fixed, usage):
    reference = {trace["trace"]: trace["stats"] for trace in fixed["traces"]}
    cap = fixed["protocol"]["query_width"]
    measured = []
    for trace in adaptive["traces"]:
        stats = trace["stats"]
        rids = [r["id"] for r in trace["rows"] if r["failure"] is None and int(
            r["engine_spec"].get("spec_verify_ct", 0))]
        proof = counts(usage, rids, stats["verification_row_passes"])
        control = reference[trace["trace"]]
        fixed_rows = cap * control["verification_row_passes"]
        if (dict(proof["shapes"]) != stats["actual_verifier_shape_row_passes"]
                or proof["physical_rows"] != stats["nominal_target_query_rows"]
                or fixed_rows != control["nominal_target_query_rows"]):
            raise ValueError(f"Independently re-counted physical verifier rows differ on {trace['trace']}")
        measured.append(dict(
            trace=trace["trace"], requested_rate=trace["requested_rate"],
            adaptive_shape_slot_passes=dict(proof["shapes"]),
            adaptive_physical_rows=proof["physical_rows"], fixed_physical_rows=fixed_rows,
            adaptive_slots=stats["verification_row_passes"], fixed_slots=control["verification_row_passes"],
        ))
    return measured


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    adapt, fixed = observed(ADAPTIVE), observed(FIXED)
    native = RAW / "P5-R4-mixed-native-001"
    dspark = RAW / "P5-R4-mixed-dspark-001"
    for control in (native, dspark):
        observed(control)
    policy = load(POLICY)
    verify_controls(adapt, fixed, file_digest(POLICY), policy)
    ledger = ADAPTIVE / "verifier_usage.jsonl"
    usage = {}
    with ledger.open(encoding="utf-8") as handle:
        for row in map(json.loads, handle):
            usage.setdefault(row["rid"], deque()).append(row)
    measured = paired_widths(adapt, fixed, usage)
    runs = [f"{name}={path}" for name, path in (
        ("v4_c2_adapt", ADAPTIVE), ("c2", FIXED), ("native", native), ("dspark", dspark)
    )]
    report(Namespace(runs=runs, traces=TRACES, candidate="v4_c2_adapt",
                     protocol="mixed", partial=True, output=out))
    save_json(out / "adaptive_width_witness.json", dict(
        traces=measured, policy_sha256=file_digest(POLICY), ledger_sha256=file_digest(ledger),
        paired_report_sha256=file_digest(out / "openloop_comparison.json"),
        fixed_geometry=fixed["protocol"]["deployment"]["v3"],
        scope="Same-checkpoint adaptive versus fixed C2. Physical verifier rows are "
              "the observed count across active sequence slots, indexed by arrival block.",
    ))


if __name__ == "__main__":
    main()

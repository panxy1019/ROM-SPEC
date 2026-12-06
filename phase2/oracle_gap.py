"""Link measured Phase II service, worker replay, and legal perfect-draft evidence."""

import argparse
import json
from math import exp, isclose
from pathlib import Path
from statistics import mean

from benchmarks.next_sglang_smoke import INPUTS, PANEL
from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_contract import read_jsonl, row_key
from phase2.oracle_driver import TRACE
from phase2.oracle_evidence import RAW, document, run_receipt
from phase2.oracle_report import require


def read(path):
    return json.loads(path.read_text())


def load(run, mode, input_hash, *, trace_hash=None):
    receipt = run_receipt(run)
    if receipt["status"] != "passed":
        return receipt
    run_path = RAW / run
    path = run_path / f"{mode}_summary.json"
    summary = read(path)
    protocol = read(run_path / f"{mode}_protocol.json")
    require(protocol["input_sha256"] == input_hash, f"{run} used a different serving panel")
    if trace_hash:
        require(protocol["trace_sha256"] == trace_hash, f"{run} used a changed arrival trace")
    for field in ("events", "client"):
        input_path = run_path / f"{mode}_{field}.{'jsonl' if field == 'events' else 'json'}"
        require(summary[f"{field}_sha256"] == file_digest(input_path), f"{run} {field} hash changed")
    receipt.update(summary=document(path), protocol=document(run_path / f"{mode}_protocol.json"))
    if mode == "fixed":
        return receipt | dict(cells=summary["cells"], pairs=summary["pairs"],
                              resident_geometry_tensor_bytes=summary["resident_geometry_tensor_bytes"])
    if mode == "perfect":
        fixed = RAW / f'P2-R1-oracle-fixed-q{protocol["cap"]}-001'
        require(protocol["fixed_summary_sha256"] == file_digest(fixed / "fixed_summary.json") and
                protocol["fixed_trace_sha256"] == file_digest(fixed / "fixed_events.jsonl"),
                f"{run} perfect proposals had a different set of observed prefixes")
        references = run_path / "serial_references.json"
        require(summary["references_sha256"] == file_digest(references)
                and protocol["candidates_sha256"] == file_digest(run_path / "perfect_candidates.json"),
                f"{run} changed the serial reference or resulting ideal candidates")
        expected = {r["id"]: r["recorded"] for p in read(references) for r in p["rows"]}
        failures = []
        cached_commit_changes = []
        for event in read_jsonl(run_path / "perfect_events.jsonl"):
            for row in event["rows"]:
                old = expected[row["id"]]
                if event["phase"] == "prefill" and row["prefix_sha256"] != old["prefix_sha256"]:
                    failures.append(dict(id=row["id"], arm=event["arm"],
                                         cached_prefix_sha256=old["prefix_sha256"],
                                         prefilled_prefix_sha256=row["prefix_sha256"],
                                         cached_anchor=old["prefix"][-1], prefilled_anchor=row["anchor"]))
                if (event["phase"] == "decode" and event["arm"] == "probe-recorded"
                        and event["lookup"]["kind"] == "probe"
                        and (row["committed"], row["nodes"]) != (old["committed"], old["nodes"])):
                    require(old["prefix_sha256"] == row["prefix_sha256"], "Recorded probe lost the original prefix")
                    cached_commit_changes.append(dict(id=row["id"], prefix_sha256=row["prefix_sha256"],
                                                      cached=old["committed"], prefilled=row["committed"],
                                                      cached_nodes=old["nodes"], prefilled_nodes=row["nodes"]))
        return receipt | dict(cells=summary["cells"], pairs=summary["pairs"],
                              serial_reference=document(references), re_prefill_drifts=failures,
                              same_prefix_commit_drift=cached_commit_changes)
    contexts = {row_key(row): {} for row in summary["commit_changes"]}
    for event in read_jsonl(run_path / "online_events.jsonl"):
        if event["phase"] != "decode":
            continue
        for i, row in enumerate(event["rows"]):
            key = row_key(row)
            if key in contexts:
                contexts[key][event["arm"]] = dict(row_index=i, request_ids=[r["id"] for r in event["rows"]],
                                                    consumed_lengths=[r["consumed"] for r in event["rows"]],
                                                    retained_nodes=row["nodes"], committed=row["committed"])
    return receipt | dict(coverage=summary["coverage"], commit_changes=[
                              row | dict(batch_context=contexts[row_key(row)]) for row in summary["commit_changes"]],
                          decode_width_histograms=summary["decode_width_histograms"])


def service_gap():
    path = RAW / "P2-R1-eager-reproduction-001" / "replay_decomposition.json"
    data = read(path)
    require(data["trace_sha256"] == file_digest(TRACE), "Eager baseline trace drifted")
    high = max(r["rate"] for r in data["summary"])
    arms = {r["arm"]: r for r in data["summary"] if r["rate"] == high}
    pairs = [r for r in data["paired_trace_decomposition"] if r["rate"] == high and r["arm"] == "rom8"]
    require(len(pairs) == 3 and all(isclose(r["raw_ratio"] * r["slo_share_ratio"], r["slo_ratio"]) for r in pairs),
            "Observed raw and SLO efficiency do not factor into the paired goodput ratio")
    raw_log = mean(r["log_raw"] for r in pairs)
    slo_log = mean(r["log_slo_share"] for r in pairs)
    return dict(high_load=high, summary=document(path), arms=arms, q8_vs_dflash=pairs,
                q8_geometric_ratios=dict(raw=exp(raw_log), slo_share=exp(slo_log), goodput=exp(raw_log + slo_log)),
                q8_mean_log_gap_fraction=dict(raw=raw_log / (raw_log + slo_log),
                                              slo_share=slo_log / (raw_log + slo_log)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs, panel, trace = document(INPUTS), document(PANEL), document(TRACE)
    require(read(INPUTS)["panel_sha256"] == panel["sha256"] and read(TRACE)["input_sha256"] == inputs["sha256"],
            "The panel, tokenized requests and arrivals are not linked")
    oracles = {}
    for cap in (8, 16):
        oracles[cap] = {mode: load(f"P2-R1-oracle-{mode}-q{cap}-001", mode, inputs["sha256"])
                        for mode in ("fixed", "perfect")}
    oracles[8]["online"] = load("P2-R1-oracle-online-q8-001", "online", inputs["sha256"], trace_hash=trace["sha256"])
    save_json(args.output, dict(inputs=inputs, panel=panel, shared_trace=trace, service=service_gap(), oracles=oracles))


if __name__ == "__main__":
    main()

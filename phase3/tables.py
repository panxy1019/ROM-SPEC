"""Flatten the measured fixed and natural Phase III service endpoints."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median


def checked(path):
    if (path.parent / "status").read_text().strip() != "passed":
        raise ValueError(f"Unqualified result: {path}")
    return json.loads(path.read_text())


def rows_for(result):
    if result["diagnostic"]:
        raise ValueError("Use full paired results for the final CSV")
    for workload in result["rates"]:
        strongest = workload["strongest_control"]
        winner = workload["arms"][strongest]["median"]["slo_tokens_s"]
        for name, arm in workload["arms"].items():
            goodput = arm["median"]["slo_tokens_s"]
            qualifying_cost = 1e6 / goodput if goodput > 0 else None
            raw = arm["median"]["raw_tokens_s"]
            traces = arm["by_trace"]
            good = workload["paired"].get(name, {}).get("effects", {}).get("slo_tokens_s", {}).get("ratio")
            yield dict(
                workload=result["workload"], arm=name, offered_req_s=workload["rate"],
                paired_trace_count=len(traces), observed_strongest_control=strongest,
                ratio_of_median_goodput_to_strongest_control=goodput / winner if winner > 0 else None,
                paired_goodput_ratio_B3_to_arm=good["estimate"] if good else None,
                ratio_CI95_B3_to_arm=good["ci95"] if good else None,
                gpu_seconds_per_million_qualified_tokens=qualifying_cost,
                gpu_seconds_per_million_delivered_tokens=1e6 / raw if raw > 0 else None,
                peak_nvml_mib=arm["peak_nvml_used_bytes"] / 2**20 if arm["peak_nvml_used_bytes"] else None,
                sm_clock_mhz=median(x["median_sm_clock_mhz"] for x in traces) if all(
                    x["median_sm_clock_mhz"] is not None for x in traces) else None,
                sampled_target_graph=result["receipts"][name]["graph_observed"],
                **arm["median"], **arm["totals"],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixed", type=Path)
    p.add_argument("natural", type=Path)
    args = p.parse_args()
    records = [*rows_for(checked(args.fixed)), *rows_for(checked(args.natural))]
    out = Path(os.environ["ROM_NEXT_RUN"]) / "service.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(f"Exported {len(records)} service cells to {out}")


if __name__ == "__main__":
    main()

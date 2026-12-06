"""Measure live-round accounting and GPU activity of separate SGLang profiles."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from benchmarks.paired_rom import file_digest, save_json


def interval_length(intervals):
    total = 0.
    end = float("-inf")
    for left, right in sorted(intervals):
        if right > max(left, end):
            total += right - max(left, end)
        end = max(end, right)
    return total


def gpu_metrics(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        events = json.load(file)["traceEvents"]
    ranges = defaultdict(list)
    runtime = {}
    gpu = []
    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat", "")
        name = event.get("name", "")
        start, end = event["ts"], event["ts"] + event["dur"]
        if name.startswith("phase2::"):
            ranges[(event["pid"], event["tid"])].append((start, end, name.removeprefix("phase2::")))
        if category in ("cuda_runtime", "cuda_driver"):
            identity = event.get("args", {}).get("correlation")
            if identity is not None:
                runtime[identity] = event
        if category in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu.append((start, end, category, event.get("args", {}).get("correlation"), name))
    starts = {}
    for key, group in ranges.items():
        group.sort()
        starts[key] = [entry[0] for entry in group]

    def owner(event):
        thread = (event["pid"], event["tid"])
        candidates = ranges.get(thread)
        if not candidates:
            return "unattributed"
        timestamp = event["ts"]
        position = bisect_right(starts[thread], timestamp)
        containing = [row for row in candidates[:position] if timestamp < row[1]]
        if not containing:
            return "unattributed"
        return min(containing, key=lambda row: (row[1]-row[0], -row[0]))[2]

    by_stage = defaultdict(list)
    events_by_stage = defaultdict(Counter)
    for start, end, category, correlation, _ in gpu:
        label = owner(runtime[correlation]) if correlation in runtime else "unattributed"
        by_stage[label].append((start, end))
        events_by_stage[label].update([category])
    every_interval = [(a,b) for a,b,*_ in gpu]
    gpu_union = interval_length(every_interval)
    cpu_ranges = [item for group in ranges.values() for item in group]
    if cpu_ranges:
        begin = min(x[0] for x in cpu_ranges)
        finish = max(x[1] for x in cpu_ranges)
        span = max(finish, max((b for _,b in every_interval), default=finish))-min(
            begin, min((a for a,_ in every_interval), default=begin))
    else:
        span = None
    syncs = Counter(
        event["name"] for event in runtime.values()
        if "Synchronize" in event["name"] and "StreamWait" not in event["name"]
    )
    categories = Counter(k for _,_,k,_,_ in gpu)
    launches = Counter(
        event["name"] for event in runtime.values()
        if "Launch" in event["name"] and "Callback" not in event["name"]
    )
    return dict(window_ms=span/1000 if span else None,
                any_gpu_activity_union_ms=gpu_union/1000 if gpu else None,
                gpu_active_fraction=gpu_union/span if gpu and span else None,
                categories=categories, cuda_synchronizations=syncs, cuda_launch_api_calls=launches,
                linked_gpu_stages={stage:dict(counts=distro, summed_ms=sum(b-a for a,b in by_stage[stage])/1000,
                                             union_ms=interval_length(by_stage[stage])/1000)
                                   for stage,distro in events_by_stage.items()},
                gpu_attribution_scope="CUDA runtime launch correlation to the innermost enclosing instrumented CPU stage. "
                                      "GPU union covers overlapping kernel/copy/memset events once. Per-stage unions can overlap.")


def quantify(rounds, arm):
    output = []
    groups = defaultdict(list)
    for row in rounds:
        if row["mode"] != "DECODE":
            continue
        if len(row["target_calls"]) != 1:
            raise ValueError(f"Expected one real target call per scheduled {arm} decode")
        width = row["active_rows"]
        band = "1" if width == 1 else "2-4" if width <= 4 else "5-8" if width <= 8 else "9-16"
        groups[(row["trace_index"], band)].append(row)
        groups[(row["trace_index"], "all")].append(row)

    for (trace, band), sample in sorted(groups.items()):
        accepted = sum(int(row["engine_accepted_drafts"] or 0) for row in sample)
        committed = sum(sum(row["client_clipped_delta"]) for row in sample)
        actual = [r["target_calls"][0]["executed_rows"] for r in sample]
        evaluated = sum(actual)
        active = sum(r["active_rows"] for r in sample)
        live_query_rows = ([r["live_query_rows"] for r in sample] if arm.startswith("rom")
                           else [r["target_calls"][0]["input_rows"] for r in sample])
        live = sum(live_query_rows) if all(x is not None for x in live_query_rows) else None
        wall = [r["run_ns"] + r["result_ns"] + (r["batch_pick_ns"] or 0) for r in sample]
        target = [r["target_calls"][0]["host_ns"] for r in sample]
        stages = defaultdict(int)
        for row in sample:
            for name,(duration,_) in row["cpu_stages"].items():
                stages[name] += duration
        end_to_end = sum(wall)
        output.append(dict(trace_index=trace, occupancy=band, iterations=len(sample),
                           target_calls=len(sample), graph_calls=sum(r["target_calls"][0]["graph"] for r in sample),
                           active_row_passes=active, physical_query_rows=evaluated,
                           allocated_input_rows=sum(r["target_calls"][0]["input_rows"] for r in sample),
                           logical_query_rows=live, consumed_tokens=committed, draft_accepted_engine=accepted,
                           realized_commits_per_active_row=committed/active,
                           commit_per_physical_query=committed/evaluated,
                           draft_per_live_query=accepted/live if live else None,
                           decode_host_ms_per_token=end_to_end/committed/1e6 if committed else None,
                           target_host_ms_per_token=sum(target)/committed/1e6 if committed else None,
                           decode_host_round_p50_ms=float(np.median(wall))/1e6,
                           decode_host_round_p95_ms=float(np.quantile(wall,.95))/1e6,
                           device_tensor_peak_mib=max(r["peak_allocator_bytes"] for r in sample)/1024**2,
                           context_min=min(c for r in sample for c in r["ctx"]),
                           context_max=max(c for r in sample for c in r["ctx"]),
                           max_queue=max(r["waiting_requests"] for r in sample),
                           accounted_inclusive_stage_ms_per_token={
                               k: ns/committed/1e6 for k,ns in stages.items()} if committed else {}))
    if not output:
        raise ValueError("No decode rows were measured")
    return output


def inspect_run(run):
    location = Path("results/raw")/run
    if (location/"status").read_text().strip()!="passed":
        raise ValueError(f"The timeline did not complete: {run}")
    receipt = json.loads((location/"timeline_results.json").read_text())
    rounds_path = location/"rounds.jsonl"
    timeline_path = location/receipt["timeline_file"]
    if (file_digest(rounds_path)!=receipt["round_sha256"]
            or file_digest(timeline_path)!=receipt["timeline_sha256"]):
        raise ValueError(f"The timeline files have changed: {run}")
    req = {r["id"]: (i,len(r["output_ids"])) for i,t in enumerate(receipt["traces"]) for r in t["rows"]}
    accounted = Counter()
    trace_data = [json.loads(line) for line in rounds_path.read_text().splitlines()]
    for row in trace_data:
        groups = {req[rid][0] for rid in row["active"] if rid in req}
        if len(groups)!=1 or any(delta<0 for delta in row["output_delta"]):
            raise ValueError("A diagnostic batch crossed replay boundaries or rewound committed output")
        row["trace_index"] = next(iter(groups))
        row["client_clipped_delta"] = []
        for rid, delta in zip(row["active"],row["output_delta"],strict=True):
            expected = req.get(rid)
            used = min(delta, max(0,expected[1]-accounted[rid])) if expected else 0
            row["client_clipped_delta"].append(used)
            accounted[rid]+=used
    if any(accounted[rid]!=n for rid,(_,n) in req.items()):
        value = min((accounted[rid],n,rid) for rid,(_,n) in req.items() if accounted[rid]!=n)
        raise ValueError(f"Per-iteration tokens did not match the actual streamed continuation: {value}")
    arm = receipt["protocol"]["mode"]
    return dict(run=run, mode=arm, graph=receipt["protocol"]["graph"], request_count=len(req),
                emitted_tokens=sum(n for _,n in req.values()), ledger_sha256=receipt["round_sha256"],
                profiles=gpu_metrics(timeline_path), cells=quantify(trace_data,arm),
                host_note="Per-iteration host time includes service batch selection, worker forward and result processing. "
                          "Stages can nest and contain asynchronous CUDA enqueue work. "
                          "Latency and goodput use a separate unprofiled replay.")


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("runs", nargs="+")
    args = arg.parse_args()
    all_runs = [inspect_run(run) for run in args.runs]
    out = Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"timeline_summary.json", dict(runs=all_runs))
    to_csv = []
    lines = [
        "# SGLang 分阶段实测",
        "",
        "| 路径 | Graph | 轨迹 | 并发 | 轮数 | 已提交 | 执行行 | 提交/行 | Host ms/token | Target host ms/token |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in all_runs:
        for cell in run["cells"]:
            a = cell["decode_host_ms_per_token"]
            b = cell["target_host_ms_per_token"]
            lines.append(f"| {run['mode']} | {run['graph']} | {cell['trace_index']} | {cell['occupancy']} | "
                         f"{cell['iterations']} | {cell['consumed_tokens']} | {cell['physical_query_rows']} | "
                         f"{cell['commit_per_physical_query']:.4f} | {a:.3f} | {b:.3f} |")
            to_csv.append(dict(arm=run["mode"], graph=run["graph"],
                           **{key:value for key,value in cell.items() if not isinstance(value,dict)}))
    with (out/"decode_cost.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(to_csv[0]))
        writer.writeheader()
        writer.writerows(to_csv)
    (out/"gap_attribution.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

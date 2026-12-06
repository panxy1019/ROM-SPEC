"""Compile the resource, queue and latency ledger from the completed natural traces."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from statistics import median

from benchmarks.paired_rom import file_digest, save_json
from phase2.serving_holdout_report import finite_median, read


RAW = Path("results/raw")
SELECTION = RAW / "P2-R3-serving-selection-001" / "serving_selection.json"
ARRIVALS = RAW / "P2-R3-holdout-arrivals-003" / "holdout_natural.json"
COMPANION = RAW / "P2-R4-q8-companion-001" / "companion_selection.json"
FAMILIES = ("native", "dflash", "eagle3", "rom", "rom_v0")
LATENCIES = ("ttft_s", "tpot_s", "stream_gap_s", "e2e_s")


def verified_arm(arm, arrivals_sha):
    source = COMPANION if arm == "rom_v0" else SELECTION
    choice = json.loads(source.read_text())
    run = "P2-R4-natural-rom-v0-001" if arm == "rom_v0" else f"P2-R3-natural-{arm}-001"
    traces, receipt = read(run, arrivals_sha)
    expected = (file_digest(source), choice["selected"][arm], choice["deployment_fingerprints"][arm])
    actual = (receipt["frozen_selection_sha256"], receipt["source"], receipt["source_fingerprints"])
    if expected != actual:
        raise ValueError(f"Serving configuration fingerprint changed in {run}")
    logfile = RAW / run / "server.log"
    full_log = logfile.read_text()
    decode_lines = [line for line in full_log.splitlines() if "Decode batch," in line]
    graph = Counter(match for line in decode_lines for match in re.findall(r"cuda graph: (True|False)", line))
    queue = [int(match) for line in decode_lines for match in re.findall(r"#queue-req: (\d+)", line)]
    engine = dict(decode_log_samples=len(decode_lines), graph_samples=dict(graph),
                  decoded_queue_max=max(queue) if queue else None, queue_samples=len(queue),
                  server_log_sha256=file_digest(logfile))
    if graph.get("True", 0) != receipt["sampled_graph_hits"] or sum(graph.values()) != receipt["sampled_decode_batches"]:
        raise ValueError(f"Decode graph sample ledger could not be reproduced at {logfile}")
    return traces, receipt, engine


def natural_cell(records, rate):
    stats = [row["stats"] for row in records]
    cells = [{key: s[key] for key in ("offered", "http_accepted", "completed", "failures", "timed_out",
              "slo_requests", "seconds", "raw_tokens_s", "slo_tokens_s", "completed_req_s", "slo_req_s",
              "peak_scheduled_inflight", "max_dispatch_lag_s", "verification_row_passes", "realized_u",
              "natural_stops", "cap_finishes", "peak_nvml_used_bytes", "median_sm_clock_mhz")}
             for s in stats]
    for cell, source, record in zip(cells, stats, records, strict=True):
        cell.update(trace=record["trace"], seed=record["seed"], offered_rate=rate,
                    accepted_req_s=source["http_accepted"] / source["seconds"],
                    **{key: source[key] for key in (*LATENCIES, "length_tokens")})
        spec_rows = [row["engine_spec"] for row in record["rows"] if row["engine_spec"].get("spec_verify_ct", 0)]
        if spec_rows:
            cell["engine_pre_stop_draft_per_pass"] = (
                sum(row["spec_num_correct_drafts"] for row in spec_rows)
                / sum(row["spec_verify_ct"] for row in spec_rows))
        else:
            cell["engine_pre_stop_draft_per_pass"] = None

    rates = {key: median(c[key] for c in cells)
             for key in ("accepted_req_s", "completed_req_s", "slo_req_s",
                         "raw_tokens_s", "slo_tokens_s", "max_dispatch_lag_s")}
    latency = {key: {p: finite_median(x[key][p] for x in cells) for p in ("p50", "p95", "p99")}
               for key in (*LATENCIES, "length_tokens")}
    commit = {key: finite_median(x[key] for x in cells)
              for key in ("verification_row_passes", "engine_pre_stop_draft_per_pass", "realized_u")}
    pre_stop = commit["engine_pre_stop_draft_per_pass"]
    commit["nominal_tau_pre_stop"] = 1.0 + pre_stop if pre_stop is not None else None
    return dict(**rates, **latency, **commit, samples=cells, groups=len(cells),
                **{key: sum(c[key] for c in cells)
                   for key in ("offered", "http_accepted", "completed", "failures", "timed_out",
                               "slo_requests", "natural_stops", "cap_finishes")},
                max_outstanding=max(c["peak_scheduled_inflight"] for c in cells),
                max_nvml_used=max(c["peak_nvml_used_bytes"] or 0 for c in cells) or None)


def fmt(value, scale=1.):
    return f"{scale * value:.2f}" if value is not None else "NA"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = Path(os.environ["ROM_NEXT_RUN"])
    arrivals_sha = file_digest(ARRIVALS)
    arrivals = json.loads(ARRIVALS.read_text())
    panels = {x["trace"]: x["rate"] for x in arrivals["traces"] if not x.get("quality_only")}
    arms = {}
    for name in FAMILIES:
        traces, receipt, engine = verified_arm(name, arrivals_sha)
        if traces.keys() != panels.keys():
            raise ValueError(f"Complete serving ledger requires every frozen performance trace for {name}")
        arms[name] = dict(receipt=receipt, engine=engine)
        arms[name]["cells"] = [
            dict(rate=rate, **natural_cell([traces[k] for k, v in panels.items() if rate == v], rate))
            for rate in arrivals["rates"]]

    scope = (
        "Completions, admission and SLO rates include scheduled arrivals through complete drain. "
        "Outstanding requests are client scheduled and unfinished, including running requests. "
        "Engine scheduler queue and target graph counters use the full server's sampled decode log, "
        "including warmup and the ancillary quality-only trace. P50/P95/P99 are medians of per-trace quantiles. "
        "ITL is the actual client stream event gap; token timestamps inside an event are unavailable. "
        "Pre-stop draft counts follow the engine counters; realized u is based on delivered decode tokens. "
        "The selected ROM target uses eager execution and the proposer has separate Graph evidence. "
        "The original Q8 companion uses the same trace and is retained outside the prespecified primary four-arm analysis."
    )
    save_json(output / "service_ledger.json", dict(arrival_sha256=arrivals_sha, arms=arms, scope=scope))
    lines = ["# Natural continuous batching resource and latency ledger", "", scope, "",
             "| Offered req/s | Arm | Admitted req/s | Completed req/s | SLO req/s | Requests | Fail / timeout | Max outstanding | Peak NVML MiB |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, rate in enumerate(arrivals["rates"]):
        for name, item in arms.items():
            cell = item["cells"][i]
            lines.append(f"| {rate:.3f} | {name} | {fmt(cell['accepted_req_s'])} | {fmt(cell['completed_req_s'])} | "
                         f"{fmt(cell['slo_req_s'])} | {cell['http_accepted']} / {cell['offered']} | "
                         f"{cell['failures']} / {cell['timed_out']} | {cell['max_outstanding']} | "
                         f"{fmt(cell['max_nvml_used'], 1. / (1024 * 1024))} |")
    lines.extend(["", "## Client latency in milliseconds", "",
                  "| Offered req/s | Arm | TTFT P50 / P95 / P99 | TPOT P50 / P95 / P99 | Stream gap P50 / P95 / P99 | E2E P50 / P95 / P99 |",
                  "|---:|---|---:|---:|---:|---:|"])
    for i, rate in enumerate(arrivals["rates"]):
        for name, item in arms.items():
            cell = item["cells"][i]
            cols = [" / ".join(fmt(cell[key][p], 1000) for p in ("p50", "p95", "p99")) for key in LATENCIES]
            lines.append(f"| {rate:.3f} | {name} | " + " | ".join(cols) + " |")
    lines.extend(["", "## Draft acceptance under natural EOS", "",
                  "V is the median number of active sequence verification passes per trace. The draft metric "
                  "and nominal tau reflect the engine's pre-stop accounting. Realized u uses delivered output.", "",
                  "| Offered req/s | Arm | V | Accepted draft / sequence pass | Nominal tau | Realized u |",
                  "|---:|---|---:|---:|---:|---:|"])
    for i, rate in enumerate(arrivals["rates"]):
        for name, item in arms.items():
            cell = item["cells"][i]
            cols = [fmt(cell[k]) for k in ("verification_row_passes", "engine_pre_stop_draft_per_pass",
                                         "nominal_tau_pre_stop", "realized_u")]
            lines.append(f"| {rate:.3f} | {name} | " + " | ".join(cols) + " |")
    lines.extend(["", "## Complete server decode log samples", "",
                  "| Arm | Target graph hits / sampled | Scheduler queue peak / samples |",
                  "|---|---:|---:|"])
    for name, item in arms.items():
        engine = item["engine"]
        graph = engine["graph_samples"]
        lines.append(f"| {name} | {graph.get('True', 0)} / {sum(graph.values())} | "
                     f"{engine['decoded_queue_max']} / {engine['queue_samples']} |")
    (output / "service_ledger.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Pair actual 8K requests under the same measured device-memory ceiling."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import re

from benchmarks.paired_rom import file_digest, save_json
from phase4.horizon_report import align, index, median_ci, runtime


def accelerator(path):
    with (path / "gpu_before.csv").open() as stream:
        card, = csv.DictReader(stream, skipinitialspace=True)
    fields = {key.split()[0]: value for key, value in card.items()}
    return tuple(fields[key] for key in ("name", "compute_cap", "driver_version", "memory.total"))


def resource_contract(receipt, packet):
    options, overlay, prompt_digest = runtime(receipt)
    reserve = ("--attention-backend", "--sampling-backend", "--tp-size")
    argv = receipt["argv"]
    backend = tuple(argv[argv.index(flag) + 1] if flag in argv else None for flag in reserve)
    budget = packet["memory_budget"]
    cap = budget["cap_bytes"]
    if (not cap or not budget["qualified"] or not (0 < budget["peak_measured_bytes"] <= cap)
            or receipt["family"] != "dspark" or receipt["cap"] != 8 or not receipt["graph"]
            or "True" not in packet["sampled_target_graph"] or receipt["input_context_lengths"] != [8192]
            or receipt["repetitions"] != 1):
        raise ValueError("Need the actual graph DSpark block7/Q8 control under the declared measured cap")
    return (options[:3], options[-1], overlay, prompt_digest, backend, cap)


DECODE_SAMPLE = re.compile(
    r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] Decode batch, #running-req: (\d+),"
)


def measured_activity(directory, packet, cases, log_timezone):
    log = directory / "server.log"
    if file_digest(log) != packet["server_log_sha256"]:
        raise ValueError(f"The scheduler samples do not match the captured server log at {directory}")
    intervals = {}
    for key, row in cases.items():
        requests = [value["meta_info"] for value in row["rows"]]
        intervals[key] = (
            min(m["response_sent_to_client_ts"] - m["e2e_latency"] for m in requests),
            max(m["response_sent_to_client_ts"] for m in requests),
        )
    activity = {key: [] for key in cases}
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            sample = DECODE_SAMPLE.match(line)
            if sample is None:
                continue
            timestamp = datetime.fromisoformat(sample[1]).replace(tzinfo=log_timezone).timestamp()
            # Server log timestamps have one-second resolution.
            matching = [key for key, (start, end) in intervals.items()
                        if start <= timestamp and timestamp + 1 <= end]
            if len(matching) != 1:
                continue
            key, = matching
            active = int(sample[2])
            if active > cases[key]["width"]:
                raise ValueError(f"Scheduler sample exceeds the request group at {directory}")
            activity[key].append(active)
    if not any(activity.values()):
        raise ValueError(f"No scheduler samples matched measured requests at {directory}")
    return activity


def arm_totals(packet, rows, activity):
    budget = packet["memory_budget"]
    slots = sum(r["verification_row_passes"] for r in rows)
    n = sum(len(r["rows"]) for r in rows)
    tokens = sum(r["output_tokens"] for r in rows)
    accepted = sum(r["accepted_drafts"] for r in rows)
    return dict(
        paired_groups=len(rows), sequences=n,
        median_throughput=median_ci([r["raw_tokens_s"] for r in rows]),
        hours_per_million_output=median_ci([1_000_000 / (3600 * r["raw_tokens_s"]) for r in rows]),
        A=accepted / slots, tau=1 + accepted / slots, u=(tokens - n) / slots,
        peak_measured_bytes=max(r["peak_nvml_bytes"] for r in rows),
        allocated_target_cache_tokens=budget["server_max_cache_tokens"],
        max_sampled_active_decode_requests=max((value for group in activity for value in group), default=None),
        decode_log_samples=sum(map(len, activity)),
        groups_with_decode_samples=sum(bool(group) for group in activity),
    )


def pair(reference, candidates, server_log_utc_offset=None):
    log_timezone = (datetime.strptime(server_log_utc_offset, "%z").tzinfo if server_log_utc_offset
                    else datetime.now().astimezone().tzinfo)
    native_recipe, base_cases, base_packet = index(reference)
    contract = resource_contract(native_recipe, base_packet)
    gpu = accelerator(reference)
    base_activity = measured_activity(reference, base_packet, base_cases, log_timezone)
    run_summary = {}
    for name, directory in candidates.items():
        recipe, cases, packet = index(directory)
        if (resource_contract(recipe, packet) != contract or cases.keys() != base_cases.keys()
                or accelerator(directory) != gpu):
            raise ValueError(f"Different fixed workload or memory contract in {directory}")
        candidate_activity = measured_activity(directory, packet, cases, log_timezone)
        cells = []
        for width in sorted({key[0] for key in cases}):
            keys = [key for key in sorted(cases) if key[0] == width]
            reference_rows = [base_cases[key] for key in keys]
            candidate_rows = [cases[key] for key in keys]
            exact = sum(align(a, b)[0] for a, b in zip(candidate_rows, reference_rows, strict=True))
            rates = [a["raw_tokens_s"] / b["raw_tokens_s"]
                     for a, b in zip(candidate_rows, reference_rows, strict=True)]
            cells.append(dict(ingress_batch=width,
                              candidate=arm_totals(packet, candidate_rows, [candidate_activity[key] for key in keys]),
                              official=arm_totals(base_packet, reference_rows, [base_activity[key] for key in keys]),
                              exact_output_sequences=exact, paired_throughput_ratio=median_ci(rates)))
        run_summary[name] = dict(cells=cells, raw_run=directory.name,
                                 receipt_sha256=file_digest(directory / "horizon_results.json"))
    return dict(
        measured_device_cap_bytes=contract[-1], context_tokens=8192, verifier_width=8, gpu=gpu[0],
        official_sha256=file_digest(reference / "horizon_results.json"), results=run_summary,
        server_log_utc_offset=datetime.now(log_timezone).strftime("%z"),
        scope="Identical physical memory ceiling, requested batch sizes and source-derived contexts. "
              "Static reserve is chosen per deployment. Each scheduler sample is assigned to an exact measured "
              "request group whose response window contains its whole logged second. Allocated cache tokens "
              "measure device reservation. The decode counts measure sampled simultaneous requests.",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("candidates", nargs="+", metavar="NAME=DIRECTORY")
    cli.add_argument("--server-log-utc-offset", help="Clock offset of the recorded server logs, such as +0800")
    args = cli.parse_args()
    entries = dict((name, Path(directory)) for name, directory in
                   (spec.split("=", 1) for spec in args.candidates))
    if len(entries) != len(args.candidates):
        cli.error("Use unique candidate names")
    result = pair(args.reference, entries, args.server_log_utc_offset)
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "paired_density.json", result)
    for name, record in result["results"].items():
        for cell in record["cells"]:
            print(name, cell["ingress_batch"], cell["paired_throughput_ratio"],
                  cell["candidate"]["allocated_target_cache_tokens"], flush=True)


if __name__ == "__main__":
    main()

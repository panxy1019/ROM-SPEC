"""Pair equal B1/B4/B16 fixed-work groups, excluding launch and warm-up."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import file_digest, save_json
from phase2.variants_report import bootstrap


def cells(directory):
    if (directory / "status").read_text().strip() != "passed":
        raise ValueError(f"Horizon run is not qualified: {directory}")
    raw = json.loads((directory / "horizon_results.json").read_text())
    if file_digest(directory / "server.log") != raw["server_log_sha256"]:
        raise ValueError(f"Verified workload log changed: {directory}")
    result = {}
    for row in raw["cases"]:
        key = row["width"], row["horizon"], row["repetition"], row["group"]
        requests = row["input_and_length"]
        tokens = {req["id"]: answer["output_ids"] for req, answer in zip(requests, row["rows"], strict=True)}
        if key in result or len(tokens) != key[0] or {len(ids) for ids in tokens.values()} != {key[1]}:
            raise ValueError(f"Unpaired or incomplete request group {key}")
        result[key] = (row, tokens)
    protocol = raw["protocol"]
    return result, {field: protocol[field] for field in (
        "inputs_sha256", "context_limit", "unique_prompt_ids", "widths", "horizons", "repetitions", "source_overlay"
    )}


def summarize(candidate, baseline, native, key):
    group_rows = [x[0] for x in candidate]
    seconds = sum(row["seconds"] for row in group_rows)
    tokens = sum(row["output_tokens"] for row in group_rows)
    rounds = sum(row["verification_row_passes"] for row in group_rows)
    accepted = sum(row["accepted_drafts"] or 0 for row in group_rows)
    physical = sum(row["nominal_target_query_rows"] or 0 for row in group_rows)
    request_count = sum(len(x[1]) for x in candidate)
    ratios = []
    exact_q6 = exact_native = 0
    for (a, sequences), (b, base_ids), (n, native_ids) in zip(candidate, baseline, native, strict=True):
        if a["input_and_length"] != b["input_and_length"] or a["input_and_length"] != n["input_and_length"]:
            raise ValueError(f"Paired requests differ in {key}")
        ratios.append(a["raw_tokens_s"] / b["raw_tokens_s"])
        exact_q6 += sum(ids == base_ids[label] for label, ids in sequences.items())
        exact_native += sum(ids == native_ids[label] for label, ids in sequences.items())
    width, horizon = key
    return dict(
        width=width, horizon=horizon, groups=len(candidate), requests=request_count,
        raw_tokens_s=tokens / seconds, median_group_tokens_s=median(row["raw_tokens_s"] for row in group_rows),
        paired_median_speedup_vs_q6=median(ratios),
        paired_ratio_ci95=bootstrap(ratios, 93281 + width + horizon) if len(ratios) >= 3 else None,
        output_tokens=tokens, active_request_verifier_passes=rounds,
        accepted_per_verify=accepted / rounds if rounds else None,
        nominal_tau=1 + accepted / rounds if rounds else None,
        realized_u=(tokens - request_count) / rounds if rounds else None,
        nominal_target_query_rows=physical,
        verified_delivered_per_query=(tokens - request_count) / physical if physical else None,
        peak_nvml_mib=max((row["peak_nvml_bytes"] or 0 for row in group_rows), default=0) / 2**20,
        exact_sequences_vs_q6=exact_q6, exact_sequences_vs_native=exact_native,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", help="arm=directory for each measured horizon run")
    args = parser.parse_args()
    root = Path(os.environ["ROM_NEXT_RUN"])
    all_cells, contracts = {}, {}
    for source in args.sources:
        arm, path = source.split("=", 1)
        all_cells[arm], contracts[arm] = cells(Path(path))
    if any(contract != contracts["rom"] for contract in contracts.values()):
        raise ValueError("Horizon workload or engine differs between arms")
    rom, native = all_cells["rom"], all_cells["native"]
    table = []
    for arm, values in all_cells.items():
        if values.keys() != rom.keys() or values.keys() != native.keys():
            raise ValueError(f"Paired shape grid differs for {arm}")
        for cell in sorted({key[:2] for key in values}):
            grid = sorted(key for key in values if key[:2] == cell)
            table.append({"arm": arm, **summarize([values[key] for key in grid], [rom[key] for key in grid],
                                                  [native[key] for key in grid], cell)})
    save_json(root / "horizon_summary.json", dict(
        scope="Unpadded active-request widths, including in-request dummy rows. Request graph padding and prefill queries excluded.",
        clock="Client wall time from atomic admission through complete HTTP response",
        ci_policy="Paired atomic group bootstrap; no interval for fewer than three independent groups",
        workload=contracts["rom"], cells=table,
    ))
    with (root / "horizon_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(f"{row['arm']:6} {row['horizon']:4} tokens B{row['width']:2}: "
              f"{row['raw_tokens_s']:7.2f} tok/s, u={row['realized_u']}, "
              f"{row['exact_sequences_vs_native']}/{row['requests']} exact to Native")


if __name__ == "__main__":
    main()

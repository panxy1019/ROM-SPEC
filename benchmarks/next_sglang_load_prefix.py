"""Sample actual open-loop first divergences for exact-prefix BF16 and FP32 reference checks."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

from benchmarks.next_sglang_prefix_reference import reference_cases
from benchmarks.paired_rom import file_digest, save_json


LIMIT_PER_RANGE = 3


def sample_family(occurrences):
    strata = (range(0, 8), range(8, 32), range(32, 1024))
    selected = []
    for stratum in strata:
        unique = {}
        for item in occurrences:
            if item["first_token_index"] in stratum:
                key = (tuple(item["prefix"]), tuple(sorted((item["native_token"], item["proposed_token"]))))
                unique.setdefault(key, item)
        ordering = sorted(unique, key=lambda key: hashlib.sha256(repr(key).encode("ascii")).digest())
        selected.extend(unique[key] for key in ordering[:LIMIT_PER_RANGE])
    return selected


def completed(root, name, receipt):
    path = root / receipt["run"] / "load_results.json"
    if file_digest(path) != receipt["sha256"]:
        raise ValueError(f"{name} raw outputs changed since the sequence audit")
    data = json.loads(path.read_text())
    return data["protocol"], {
        entry["trace"]: {row["id"]: row for row in entry["rows"]} for entry in data["results"]
    }


def collect(audit_path, trace_path):
    audit = json.loads(audit_path.read_text())
    trace_data = json.loads(trace_path.read_text())
    inputs = {entry["trace"]: {row["id"]: row["input_ids"] for row in entry["requests"]}
              for entry in trace_data["traces"]}
    root = Path("results/raw")
    traces = {}
    trace_identity = file_digest(trace_path)
    for mode, info in audit["files"].items():
        protocol, traces[mode] = completed(root, mode, info)
        if protocol["trace_sha256"] != trace_identity:
            raise ValueError("Recorded instances did not use the supplied traffic plan")
    native = traces["native"]
    groups = defaultdict(list)

    def add(family, left_trace, right_trace, record, left, right, a, b):
        request_id = record["id"]
        before = left[request_id]["output_ids"]
        after = right[request_id]["output_ids"]
        step = record["first_token_index"]
        prompt = inputs[left_trace][request_id]
        if (prompt != inputs[right_trace][request_id] or before[:step] != after[:step]
                or (before[step], after[step]) != (a, b) or a == b):
            raise ValueError("The exact prefix does not match the measured divergence")
        groups[family].append(dict(
            family=family, left_trace=left_trace, right_trace=right_trace, request_id=request_id,
            problem=record["problem"], first_token_index=step, prefix=prompt + before[:step],
            native_token=a, proposed_token=b, references={},
        ))

    for row in audit["first_divergences"]:
        trace, mode = row["trace"], row["mode"]
        add(mode, trace, trace, row, native[trace], traces[mode][trace], row["native"], row["observed"])
    for pair in audit["native_arrival_replay"]:
        a, b = pair["left_trace"], pair["right_trace"]
        for row in pair["first_divergences"]:
            add("native_across_arrivals", a, b, row, native[a], native[b], row["left"], row["right"])

    samples = []
    for family in sorted(groups):
        samples.extend(sample_family(groups[family]))
    return samples, {family: len(rows) for family, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("traces", type=Path)
    args = parser.parse_args()
    samples, population = collect(args.audit, args.traces)
    reference_cases(samples)
    counts = {}
    for entry in samples:
        bf16 = entry["references"]["bfloat16"]
        fp32 = entry["references"]["float32"]
        pair = {entry["native_token"], entry["proposed_token"]}
        ulps = abs(bf16["lead_native_over_candidate"])/bf16["bf16_pair_scale_ulp"]
        entry["bf16_gap_ulps"] = ulps
        entry["both_are_fp32_top2"] = pair == set(fp32["top_ids"])
        cell = counts.setdefault(entry["family"], dict(sampled=0, gap_le_two_ulps=0, both_fp32_top2=0, both=0))
        cell["sampled"] += 1
        cell["gap_le_two_ulps"] += ulps <= 2
        cell["both_fp32_top2"] += entry["both_are_fp32_top2"]
        cell["both"] += ulps <= 2 and entry["both_are_fp32_top2"]
    out = Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"openloop_prefix_reference.json", dict(
        source_audit_sha256=file_digest(args.audit), source_trace_sha256=file_digest(args.traces),
        examined_first_differences=population, diagnostic_sample_counts=counts, rows=samples,
        scope="Up to three deduplicated exact-prefix divergences per method and decode-index band "
              "(0–7, 8–31, 32 onward), chosen by fixed SHA-256 order. Full-prefix HF SDPA readout; "
              "no capture of the original SGLang logits. Counts characterize this deterministic diagnostic.",
    ))
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()

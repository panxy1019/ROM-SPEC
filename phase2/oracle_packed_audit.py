"""Compare greedy packed-commit boundaries with an independently executed SGLang baseline."""

from collections import Counter, defaultdict
import json
from pathlib import Path

from benchmarks.paired_rom import file_digest
from phase2.oracle_contract import read_jsonl
from phase2.oracle_report import normalized, require


def source_receipt(run, *, graph):
    summary_name = "g0_graph_summary.json" if graph else "g0_summary.json"
    path = run / summary_name
    summary = json.loads(path.read_text())
    require(all(t["audit_passed"] and t["ordered_shape"] and "failure" not in t
                for cell in summary["capabilities"] for t in cell["trials"]),
            "The independent comparison baseline has an invalid verifier trace")
    if graph:
        require(all(t["graph_replays"] == len(t["observed_decode_widths"])
                    for cell in summary["capabilities"] for t in cell["trials"]),
                "Graph comparison requires actual baseline graph replay for each round")
    return dict(directory=str(run), summary_sha256=file_digest(path), graph=graph,
                code_commit=(run / "code_commit.txt").read_text().strip())


def grouped_events(path):
    events = defaultdict(list)
    for event in read_jsonl(path):
        trial = event["rows"][0]["id"].split(".", 2)[1]
        events[trial].append(event)
    return events


def observed_histograms(events):
    raw = defaultdict(Counter)
    for e in events:
        if e["phase"] == "decode":
            for row in e["rows"]:
                raw[row["id"]][len(row["nodes"]) - 1] += 1
    return raw


def counter_differences(clients, events):
    actual = observed_histograms(events)
    failures = []
    for rid, row in clients.items():
        meta = row["meta_info"]
        counts = actual[rid]
        expected_drafts = sum(k * count for k, count in counts.items())
        reported_drafts = meta.get("spec_num_correct_drafts")
        reported_rounds = meta.get("spec_verify_ct")
        reported_histogram = meta.get("spec_correct_drafts_histogram", [])
        histogram_matches = counts == Counter({i: x for i, x in enumerate(reported_histogram) if x})
        if reported_drafts != expected_drafts or reported_rounds != sum(counts.values()) or not histogram_matches:
            failures.append(dict(id=rid, expected_drafts=expected_drafts, reported_drafts=reported_drafts,
                                 expected_rounds=sum(counts.values()), reported_rounds=reported_rounds,
                                 expected_histogram=dict(counts), reported_histogram=reported_histogram))
    return failures


def compare(cap, source, out, clients, *, require_packed=True):
    baseline_file = Path(source) / f"g0_q{cap}_client.json"
    baseline_events_file = Path(source) / f"g0_q{cap}_events.jsonl"
    trial_events_file = out / f"g0_q{cap}_events.jsonl"
    baseline = json.loads(baseline_file.read_text())
    baseline_events = grouped_events(baseline_events_file)
    trial_events = grouped_events(trial_events_file)
    require(set(baseline) == set(clients), "Packed commit and baseline used distinct trial groups")
    mismatches = []
    rounds = 0
    requests = 0
    baseline_counter_differences = []
    candidate_counter_differences = []
    for group in clients:
        a, b = baseline_events[group], trial_events[group]
        if len(a) != len(b):
            mismatches.append(dict(group=group, different_round_counts=[len(a), len(b)]))
        for i, (old, new) in enumerate(zip(a, b)):
            rounds += old["phase"] == "decode"
            rows = [old_row.get("witness") for old_row in old["rows"]]
            old_width = old.get("processed_width", len(old["rows"]))
            new_width = new.get("processed_width", len(new["rows"]))
            if (normalized(old) != normalized(new) or old.get("graph") != new.get("graph")
                    or old_width != new_width):
                mismatches.append(dict(group=group, event=i, different_prefix_shape_or_commit=True))
            if require_packed and new["phase"] == "decode" and not new.get("packed_commit"):
                mismatches.append(dict(group=group, event=i, packed_commit_fell_back=True))
            if rows != [new_row.get("witness") for new_row in new["rows"]]:
                mismatches.append(dict(group=group, event=i, different_raw_logits=True))
        for rid, row in clients[group].items():
            requests += 1
            reference = baseline[group][rid]
            if (row["output_ids"] != reference["output_ids"]
                    or row["meta_info"]["finish_reason"] != reference["meta_info"]["finish_reason"]):
                mismatches.append(dict(group=group, id=rid, different_delivered_output_or_finish=True))
        baseline_counter_differences += counter_differences(baseline[group], a)
        candidate_counter_differences += counter_differences(clients[group], b)
    return dict(verification_batch_pairs=rounds, compared_requests=requests, mismatches=mismatches,
                baseline_client_sha256=file_digest(baseline_file),
                baseline_events_sha256=file_digest(baseline_events_file),
                candidate_events_sha256=file_digest(trial_events_file),
                baseline_counter_differences=baseline_counter_differences,
                candidate_counter_differences=candidate_counter_differences)

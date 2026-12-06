"""Recompute oracle correctness and performance summaries from raw engine events."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_contract import digest, expected_layout, read_jsonl, request_id, row_key

ARMS = ("seed", "real", "replay")
PROBE_ARMS = ("probe-recorded", "probe-tree", "probe-chain")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def event_audit(events, expected, *, eager=True):
    """Independently check masks, logical KV positions, allocated slots and HTTP output lineage."""
    states = {}
    for event in events:
        rows = event["rows"]
        cap = event["cap"]
        allocated = event["allocated"]
        if event["phase"] == "prefill":
            require(allocated == [slot for row in rows for slot in row["cache"]],
                    "Prefill slots differ from the actual request cache")
            live = {slot for state in states.values() if not state["finished"] for slot in state["cache"]}
            require(len(set(allocated)) == len(allocated) and not live.intersection(allocated),
                    "Prefill overlapped an allocated slot that belongs to a live request")
            require(len({row["pool_slot"] for row in rows}) == len(rows), "Duplicate request slot")
            for row in rows:
                prefix = [*row["input_ids"], row["anchor"]]
                require(row["id"] not in states and digest(prefix) == row["prefix_sha256"]
                        and len(row["cache"]) == len(row["input_ids"]), "The full prefill did not establish its prefix")
                require(all(row["pool_slot"] != state["pool_slot"] for state in states.values()
                            if not state["finished"]), "Prefill reused a live request slot")
                states[row["id"]] = dict(prefix=prefix, cache=row["cache"], output_offset=len(row["input_ids"]),
                                         round=0, pool_slot=row["pool_slot"], finished=False)
            continue

        require(event["phase"] == "decode" and (not eager or not event["graph"]),
                "Unexpected graph replay or scheduler phase")
        require(len(allocated) == len(rows) * cap and len(set(allocated)) == len(allocated),
                "Allocation did not have the recorded physical query width")
        require(sorted(event["kept"] + event["released"]) == sorted(allocated),
                "Actual allocated, retained and evicted slots do not partition the verify shape")
        previous = {slot for state in states.values() if not state["finished"] for slot in state["cache"]}
        require(not previous.intersection(allocated), "New query slots overlap pre-existing live KV")
        retained = []
        for b, row in enumerate(rows):
            state = states[row["id"]]
            prefix = row["prefix"]
            consumed = row["consumed"]
            path = row["nodes"]
            emitted = row["committed"]
            require(not state["finished"] and state["round"] == row["round"] and state["prefix"] == prefix
                    and digest(prefix) == row["prefix_sha256"] and consumed == len(prefix) - 1
                    and row["pool_slot"] == state["pool_slot"], "A row changed its committed prefix or request owner")
            require(row["layout"] == expected_layout(row["tokens"], row["parents"], consumed, cap, b),
                    "Actual physical tokens, positions, links or mask differ from the recorded tree")
            require(bool(path) and path[0] == 0 and all(0 <= node < len(row["tokens"]) for node in path),
                    "Verification retained a padded row or omitted the anchor")
            require(all(row["parents"][child] == parent for parent, child in zip(path, path[1:])),
                    "Retained slots do not follow a legal chain")
            require([row["tokens"][node] for node in path] == [prefix[-1], *emitted[:-1]]
                    and len(path) == len(emitted) and len(path) <= row["remaining"],
                    "The retained KV tokens differ from the actual target-committed output")
            require([row["layout"]["positions"][node] for node in path] == list(range(consumed, consumed + len(path))),
                    "Retained query positions do not extend the original prefix")
            slots = [allocated[b * cap + node] for node in path]
            require(row["cache"] == [*state["cache"], *slots] and row["cache_len"] == consumed + len(slots),
                    "The actual request table changed an existing KV slot or retained the wrong slot")
            retained.extend(slots)
            new_prefix = [*prefix, *emitted]
            require(digest(new_prefix) == row["after_prefix_sha256"], "Committed prefix hash does not agree with output")
            state.update(prefix=new_prefix, cache=row["cache"], round=row["round"] + 1, finished=row["finished"])
        require(retained == event["kept"], "The actual allocator retained a different path")
    require(set(states) == set(expected), "The event trace omitted HTTP requests or included unregistered requests")
    for rid, output in expected.items():
        state = states[rid]
        require(state["finished"] and state["prefix"][state["output_offset"]:] == output,
                f"HTTP output differs from the final logical commit for {rid}")


def normalized(event):
    if event["phase"] == "prefill":
        keys = ("id", "input_ids", "anchor", "prefix_sha256")
    else:
        keys = ("id", "round", "prefix", "prefix_sha256", "consumed", "remaining", "cache_len", "tokens",
                "parents", "layout", "nodes", "committed", "after_prefix_sha256", "finished")
    return event["phase"], event["cap"], [{k: row[k] for k in keys} for row in event["rows"]]


def seed_interval(groups, estimand):
    if len(groups) < 3:
        return None
    rng = Random(90289)
    estimates = [estimand(rng.choices(groups, k=len(groups))) for _ in range(10000)]
    return [float(x) for x in np.quantile(estimates, [0.025, 0.975])]


def fixed_cell(width, pairs):
    valid = [pair for pair in pairs if pair["valid"] and pair["width"] == width]
    if not valid:
        return None
    stats = defaultdict(lambda: [0, 0])
    real_rows = [event for pair in valid for event in pair["matched"]["real"]]
    replay_rows = [event for pair in valid for event in pair["matched"]["replay"]]
    for pair in valid:
        for i, arm in enumerate(("real", "replay")):
            stats[pair["seed"]][i] += sum(e["timings_ns"]["worker_ns"] for e in pair["matched"][arm])
    blocks = list(stats.values())

    def ratio(groups):
        return sum(real for real, _ in groups) / sum(replay for _, replay in groups)

    def stage(events):
        names = ("worker_ns", "worker_cpu_ns", "prefix_ns", "lookup_ns", "draft_ns", "geometry_ns")
        return {key.replace("_ns", "_ms"): median(e["timings_ns"][key] / 1e6 for e in events) for key in names}

    return dict(width=width, groups=len(valid), seed_count=len(blocks), matched_rounds=len(real_rows),
                matched_request_rounds=len(real_rows) * width, physical_queries=sum(len(e["allocated"]) for e in real_rows),
                live_queries=sum(len(row["tokens"]) for e in real_rows for row in e["rows"]),
                committed_tokens=sum(len(row["committed"]) for e in real_rows for row in e["rows"]),
                real_p50=stage(real_rows), replay_p50=stage(replay_rows), wall_time_ratio=ratio(blocks),
                wall_time_ratio_95pct_seed_bootstrap=seed_interval(blocks, ratio))


def report_fixed(out):
    protocol_file = out / "fixed_protocol.json"
    events_file = out / "fixed_events.jsonl"
    client_file = out / "fixed_client.json"
    protocol = json.loads(protocol_file.read_text())
    clients = {e["group_id"]: e["results"] for e in json.loads(client_file.read_text())}
    events = defaultdict(list)
    for e in read_jsonl(events_file):
        groups = {row["id"].rpartition(".")[0] for row in e["rows"]}
        require(len(groups) == 1, "An atomic fixed-work group was mixed with another group")
        events[groups.pop(), e["arm"]].append(e)
    pairs = []
    for group in protocol["workload"]:
        gid = group["group_id"]
        width = group["width"]
        report = dict(group_id=gid, width=width, seed=group["seed"], valid=False)
        try:
            streams = {arm: events[gid, arm] for arm in ARMS}
            for arm, stream in streams.items():
                expected = {}
                client = clients[gid][arm]["rows"]
                for request, row in zip(group["rows"], client, strict=True):
                    require(row["meta_info"]["id"] == request_id(arm, request["id"])
                            and len(row["output_ids"]) == request["output_length"],
                            "Incomplete or reordered client output")
                    expected[request["id"]] = row["output_ids"]
                event_audit(stream, expected)
                require(sum(len(e["rows"]) for e in stream if e["phase"] == "prefill") == width
                        and len(stream[0]["rows"]) == width, "Prefill was split across scheduler batches")
            for arm in ARMS[1:]:
                if [normalized(e) for e in streams["seed"]] != [normalized(e) for e in streams[arm]]:
                    mismatch = next((i for i, (a, b) in enumerate(zip(streams["seed"], streams[arm]))
                                     if normalized(a) != normalized(b)), min(len(streams["seed"]), len(streams[arm])))
                    raise ValueError(f"Repeat {arm}: prefix, ordered batch shape, geometry or commit diverged at event {mismatch}")
            require(all(e["lookup"]["kind"] == "resident" for e in streams["replay"] if e["phase"] == "decode"),
                    "Replay used the ROM fallback on at least one fixed-work round")
            matched = {arm: [e for e in streams[arm] if e["phase"] == "decode" and len(e["rows"]) == width]
                       for arm in ("real", "replay")}
            require(matched["real"], "The scheduled decode never reached the requested group width")
            report.update(valid=True, identical_decode_rounds=len(streams["real"]) - 1,
                          measured_width_rounds=len(matched["real"]), matched=matched)
        except (ValueError, KeyError, IndexError) as exc:
            report["rejected"] = str(exc)
        pairs.append(report)
    cells = [cell for width in protocol["width"] if (cell := fixed_cell(width, pairs)) is not None]
    resident_bytes = sum(
        e["cap"] * (5 * 8 + row["consumed"] + e["cap"])
        for (_, arm), stream in events.items() if arm == "seed"
        for e in stream if e["phase"] == "decode" for row in e["rows"]
    )
    summary = dict(cap=protocol["cap"], cells=cells, resident_geometry_tensor_bytes=resident_bytes,
                   events_sha256=file_digest(events_file),
                   client_sha256=file_digest(client_file), protocol_sha256=file_digest(protocol_file),
                   pairs=[{k: v for k, v in group.items() if k != "matched"} for group in pairs],
                   scope="Worker interval with one end-of-round stream sync, audit excluded, matching full-width rounds only")
    save_json(out / "fixed_summary.json", summary)
    if not cells:
        raise ValueError("All fixed-work pairs were rejected; inspect fixed_summary.json")
    return summary


def report_online(out):
    events_file = out / "online_events.jsonl"
    client_file = out / "online_client.json"
    clients = json.loads(client_file.read_text())
    arms = defaultdict(list)
    for event in read_jsonl(events_file):
        arms[event["arm"]].append(event)
    client_outputs = {}
    for arm in ("online-record", "online-replay"):
        expected = {row["id"].split(":", 2)[2]: row["output_ids"] for row in clients[arm]["rows"]}
        event_audit(arms[arm], expected)
        client_outputs[arm] = expected
    source = {row_key(row): row for event in arms["online-record"] if event["phase"] == "decode"
              for row in event["rows"]}
    counts = Counter()
    row_coverage = Counter()
    commit_changes = []
    shapes = defaultdict(Counter)
    for arm in ("online-record", "online-replay"):
        for event in arms[arm]:
            if event["phase"] != "decode":
                continue
            shapes[arm][len(event["rows"])] += 1
            if arm != "online-replay":
                continue
            kind = event["lookup"]["kind"]
            require(kind in ("online_hit", "online_fallback"), "Untracked online substitution")
            counts[kind] += 1
            for row, state in zip(event["rows"], event["lookup"]["row_match"], strict=True):
                row_coverage[state] += 1
                recorded = source.get(row_key(row))
                require((state == "hit") == (recorded is not None), "Online resolver ignored the prefix key")
                if kind != "online_hit":
                    continue
                row_coverage["used_replay"] += 1
                require(state == "hit" and row["tokens"] == recorded["tokens"]
                        and row["parents"] == recorded["parents"], "Runtime replay changed recorded candidates")
                if row["committed"] != recorded["committed"] or row["nodes"] != recorded["nodes"]:
                    commit_changes.append(dict(id=row["id"], round=row["round"], prefix_sha256=row["prefix_sha256"],
                                               recorded=recorded["committed"], replay=row["committed"]))
    decode_rows = sum(row_coverage[name] for name in ("hit", "prefix_mismatch", "round_absent"))
    exact = sum(ids == client_outputs["online-replay"][rid] for rid, ids in client_outputs["online-record"].items())
    coverage = dict(decode_batches=sum(counts.values()), decode_request_rounds=decode_rows, batches=dict(counts),
                    row_matches=dict(row_coverage), effective_replay_fraction=row_coverage["used_replay"] / decode_rows,
                    same_prefix_candidate_replays_with_commit_difference=len(commit_changes),
                    exact_client_requests=exact, complete_client_requests=len(client_outputs["online-record"]))
    summary = dict(coverage=coverage, decode_width_histograms=shapes, commit_changes=commit_changes,
                   events_sha256=file_digest(events_file), client_sha256=file_digest(client_file),
                   scope="Original timestamped requests with real scheduler and target. Instrumented coverage pilot")
    save_json(out / "online_summary.json", summary)
    return summary


def perfect_witness(row):
    path = row["ideal_path"]
    planned = len(path) - 1
    kept = row["nodes"]
    matched = 0
    for recorded, proposed in zip(kept[1:], path[1:]):
        if recorded != proposed:
            break
        matched += 1
    witness = row["witness"]
    require(witness["nodes"] == path and row["committed"][:matched] == row["serial_future"][:matched],
            "Verified perfect-path tokens do not follow the serial winners")
    if matched == planned:
        require(row["committed"][matched] == witness["winners"][matched],
                "The bonus token did not follow the target's greedy winner")
        return planned, matched, None
    serial_token = witness["serial"][matched]
    target_token = witness["winners"][matched]
    require(serial_token != target_token and row["committed"][matched] == target_token,
            "A correct unique ideal child was rejected by the verifier")
    return planned, matched, dict(depth=matched + 1, serial_token=serial_token, target_token=target_token,
                                  target_logits_dtype=witness["dtype"],
                                  target_top_ids=witness["top_ids"][matched],
                                  target_top_scores=witness["top_scores"][matched],
                                  serial_token_target_score=witness["serial_scores"][matched])


def perfect_cell(width, pairs):
    valid = [pair for pair in pairs if pair["valid"] and pair["width"] == width]
    if not valid:
        return None
    arms = {}
    for arm in PROBE_ARMS:
        events = [pair["events"][arm] for pair in valid]
        rows = [row for e in events for row in e["rows"]]
        actual = sum(len(row["committed"]) for row in rows)
        physical = sum(len(e["allocated"]) for e in events)
        live = sum(len(row["tokens"]) for row in rows)
        stats = [group["acceptance"][arm] for group in valid]
        clocks = [e["timings_ns"]["worker_ns"] for e in events]
        blocks = defaultdict(lambda: [0, 0])
        for e, group in zip(events, valid, strict=True):
            baseline = group["events"]["probe-recorded"]
            blocks[group["seed"]][0] += sum(len(r["committed"]) for r in e["rows"]) - sum(
                len(r["committed"]) for r in baseline["rows"])
            blocks[group["seed"]][1] += len(e["rows"])
        estimand = lambda parts: sum(gain for gain, _ in parts) / sum(n for _, n in parts)
        arms[arm] = dict(request_rounds=len(rows), accepted_drafts=actual - len(rows), committed=actual,
                         physical_queries=physical, live_queries=live, committed_per_request_round=actual / len(rows),
                         committed_per_physical_query=actual / physical, worker_ms_per_committed=sum(clocks) / 1e6 / actual,
                         median_worker_ms=median(clocks) / 1e6,
                         serial_drafts_offered=None if arm == "probe-recorded" else sum(s["planned"] for s in stats),
                         serial_drafts_matched=None if arm == "probe-recorded" else sum(s["matched"] for s in stats),
                         first_ideal_rejections=sum(len(s["rejections"]) for s in stats),
                         mean_commit_gain_vs_recorded=estimand(list(blocks.values())),
                         mean_commit_gain_95pct_seed_bootstrap=seed_interval(list(blocks.values()), estimand))
    return dict(width=width, groups=len(valid), seed_count=len({group["seed"] for group in valid}), arms=arms)


def report_perfect(out):
    refs_path = out / "serial_references.json"
    events_file = out / "perfect_events.jsonl"
    client_file = out / "perfect_client.json"
    cohorts = json.loads(refs_path.read_text())
    clients = {e["group_id"]: e["results"] for e in json.loads(client_file.read_text())}
    events = defaultdict(list)
    for e in read_jsonl(events_file):
        groups = {row["id"].rpartition(".")[0] for row in e["rows"]}
        require(len(groups) == 1, "A perfect-draft probe was mixed with another group")
        events[groups.pop(), e["arm"]].append(e)

    pairs = []
    for probe in cohorts:
        group = probe["group_id"]
        report = dict(group_id=group, width=probe["width"], seed=probe["seed"],
                      timepoint=probe["timepoint"], valid=False)
        observed = {}
        refs = {row["id"]: row for row in probe["rows"]}
        try:
            acceptance = {}
            original_reproduced = 0
            for arm in PROBE_ARMS:
                stream = events[group, arm]
                expected = {e["meta_info"]["id"].split(":", 2)[2]: e["output_ids"]
                            for e in clients[group][arm]["rows"]}
                event_audit(stream, expected)
                first = next(e for e in stream if e["phase"] == "decode")
                require(first["lookup"]["kind"] == "probe", f"{arm} did not match the exact re-prefilled prefix")
                require([row["id"] for row in first["rows"]] == list(refs), f"{arm} changed the ordered verification batch")
                observed[arm] = first
                planned = matched = 0
                rejections = []
                for row in first["rows"]:
                    source = refs[row["id"]]
                    record = source["recorded"]
                    require(row["prefix"] == record["prefix"] and row["remaining"] == record["remaining"]
                            and source["serial"]["output_ids"] == row["serial_future"],
                            f"{arm} changed the original prefix, remaining request budget or serial reference")
                    if arm == "probe-recorded":
                        require(row["tokens"] == record["tokens"] and row["parents"] == record["parents"],
                                "Recorded baseline did not retain the source topology and candidates")
                        original_reproduced += (row["nodes"] == record["nodes"] and row["committed"] == record["committed"])
                    else:
                        if arm == "probe-tree":
                            require(row["parents"] == record["parents"], "Same-tree oracle changed the recorded topology")
                        offered, retained, rejection = perfect_witness(row)
                        planned += offered
                        matched += retained
                        if rejection:
                            rejections.append(dict(id=row["id"], prefix_sha256=row["prefix_sha256"],
                                                   **rejection))
                acceptance[arm] = dict(planned=planned, matched=matched, rejections=rejections)
            report.update(valid=True, re_prefilled_recorded_commits_matching_original=original_reproduced,
                          events=observed, acceptance=acceptance)
        except (ValueError, KeyError, IndexError, StopIteration) as exc:
            report["rejected"] = str(exc) or type(exc).__name__
        pairs.append(report)

    cells = [cell for width in sorted({p["width"] for p in pairs})
             if (cell := perfect_cell(width, pairs)) is not None]
    summary = dict(cells=cells, pairs=[{k: v for k, v in group.items() if k != "events"} for group in pairs],
                   events_sha256=file_digest(events_file), client_sha256=file_digest(client_file),
                   references_sha256=file_digest(refs_path),
                   scope="Real first verification of exact freshly prefilled prefixes; serial-conditioned oracle")
    save_json(out / "perfect_summary.json", summary)
    if not cells:
        raise ValueError("No perfect-draft probe qualified; inspect perfect_summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixed", "online", "perfect"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = globals()[f"report_{args.mode}"](args.run)
    print(json.dumps(report.get("cells", report.get("coverage")), indent=2))


if __name__ == "__main__":
    main()

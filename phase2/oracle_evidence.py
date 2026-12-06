"""Assemble the Phase II quality report evidence from immutable raw run receipts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
from pathlib import Path

import numpy as np

from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_contract import digest, read_jsonl
from phase2.oracle_report import event_audit, require
from phase2.serving_selection import check_frozen_source

RAW = Path("results/raw")
RAW_G0 = "P2-R1-oracle-g0-001"
RAW_GRAPH = "P2-R1-oracle-g0-graph-001"
RAW_FP32 = ("P2-R1-oracle-g0-fp32-001", "P2-R1-oracle-g0-fp32-002")
RAW_EAGER = "P2-R1-eager-aggregate-001"
PACKED = {"eager": ("P2-R2-oracle-packed-eager-001", "g0_packed_summary.json"),
          "graph": ("P2-R2-oracle-packed-graph-001", "g0_packed_graph_summary.json")}
V0_QUALITY = "P0-v0-paired-quality-audit-001"
LIFECYCLE = ("P2-R2-g0-lifecycle-rom8-001", "P2-R2-g0-lifecycle-selected-001")


def load(run, filename):
    path = RAW / run / filename
    return json.loads(path.read_text()), document(path)


def document(path):
    return dict(path=str(path), sha256=file_digest(path))


def run_receipt(run):
    directory = RAW / run
    status = directory / "status"
    if not status.exists():
        return {"status": "not_run"}
    receipt = {"status": status.read_text().strip()}
    for key, filename in (("code_commit", "code_commit.txt"), ("wall_seconds", "wall_seconds")):
        path = directory / filename
        if path.exists():
            value = path.read_text().strip()
            receipt[key] = int(value) if key == "wall_seconds" else value
    return receipt


def logits(row):
    return {key: row[key] for key in ("winner", "dtype", "top_ids", "top_scores", "pair_ids", "pair_scores",
                                      "first_candidate_lead_bf16_ulps")}


def stops_and_slots(run, cap, *, graph):
    events_path = RAW / run / f"g0_q{cap}_events.jsonl"
    clients, client_receipt = load(run, f"g0_q{cap}_client.json")
    events = read_jsonl(events_path)
    by_trial = {}
    for event in events:
        trial = event["rows"][0]["id"].split(".", 2)[1]
        by_trial.setdefault(trial, []).append(event)
    physical = retained = discarded = 0
    rows = Counter()
    decoder_rounds = Counter()
    discrepancies = []
    request_rows = 0
    for trial, responses in clients.items():
        event_audit(by_trial[trial], {rid: response["output_ids"] for rid, response in responses.items()},
                    eager=not graph)
        accepted = Counter()
        for event in by_trial[trial]:
            if event["phase"] != "decode":
                continue
            rows.update([len(event["rows"])])
            physical += len(event["allocated"])
            retained += len(event["kept"])
            discarded += len(event["released"])
            request_rows += len(event["rows"])
            for row in event["rows"]:
                accepted[row["id"]] += len(row["nodes"]) - 1
                decoder_rounds[row["id"]] += 1
        for rid, response in responses.items():
            meta = response["meta_info"]
            if "spec_verify_ct" not in meta:
                continue
            require(decoder_rounds[rid] == meta["spec_verify_ct"],
                    "Reported verify count disagrees with observed decode rounds")
            reported = meta["spec_num_correct_drafts"]
            if reported != accepted[rid]:
                discrepancies.append(dict(id=rid, finish_reason=meta["finish_reason"],
                                          real_retained_draft_slots=accepted[rid],
                                          reported_correct_drafts=reported,
                                          reported_correct_histogram=meta["spec_correct_drafts_histogram"]))
    return dict(cap=cap, trials=len(clients), decode_request_rounds=request_rows, decode_width_histogram=dict(rows),
                allocated_query_slots=physical, retained_query_slots=retained, discarded_query_slots=discarded,
                acceptance_counter_differences=discrepancies, events=document(events_path), client=client_receipt)


def correctness(run, filename, *, graph=False):
    receipt = run_receipt(run)
    if receipt["status"] != "passed":
        return receipt
    raw, source = load(run, filename)
    cells = []
    for cap in raw["capabilities"]:
        for trial in cap["trials"]:
            require(trial["audit_passed"] and trial["ordered_shape"] and "failure" not in trial,
                    "A qualified boundary receipt contains a failed trial")
            rows = []
            for row in trial["rows"]:
                if row.get("exact_archived_prefix"):
                    rows.append(dict(id=row["id"], prefix_sha256=row["prefix_sha256"],
                                     raw=logits(row["raw_root"])))
            cells.append(dict(cap=cap["cap"], trial=trial["group"], archived_logits=rows,
                              widths=trial["observed_decode_widths"], graph_replays=trial.get("graph_replays"),
                              graph_buckets=trial.get("graph_bucket_counts")))
    result = receipt | dict(summary=source, trials=cells, native_logits=[
                    dict(mode=row["mode"], id=row["id"], **logits(row)) for row in raw.get("native_eager_raw", [])],
                    lineage=[stops_and_slots(run, cap["cap"], graph=graph) for cap in raw["capabilities"]])
    if graph:
        result["paired_eager"] = [cap["eager_pair"] for cap in raw["capabilities"]]
    else:
        result["archived_prefix_sha256"] = raw["archived_prefix_sha256"]
        result["archived_hf_reference"] = raw["archived_hf_reference"]
        result["natural_eos_found"] = raw["natural_eos_found"]
    return result


def fp32():
    runs = {run: run_receipt(run) for run in RAW_FP32}
    found = next((name for name in reversed(RAW_FP32) if runs[name]["status"] == "passed"), None)
    if found is None:
        return dict(attempts=runs)
    raw, source = load(found, "g0_fp32_summary.json")
    for row in raw["observations"].values():
        path = RAW / found / row["vector_file"]
        require(file_digest(path) == row["vector_sha256"], "Saved FP32 logits changed after reference run")
    return runs[found] | dict(attempts=runs, summary=source, observations=raw["observations"], memory=raw["memory"])


def packed_commit():
    results = {}
    for mode, (run, filename) in PACKED.items():
        receipt = run_receipt(run)
        if receipt["status"] == "passed":
            raw, data = load(run, filename)
            cells = []
            for cell in raw["capabilities"]:
                paired = cell["packed_comparison"]
                require(not paired["mismatches"] and not paired["candidate_counter_differences"],
                        "Qualified packed commit still has a boundary or telemetry disagreement")
                cells.append(dict(cap=cell["cap"], **paired))
            receipt.update(summary=data, capabilities=cells, source=raw["source"])
        results[mode] = receipt
    return results


def verification_slots(events, cap):
    """Join each real decode allocation and release to the scheduler and retained KV."""
    widths = Counter()
    totals = Counter()
    decode = None
    for event in events:
        kind = event["event"]
        if kind == "life_begin" and event["mode"] == "DECODE":
            require(decode is None, "The lifecycle trace started a second verification")
            decode = dict(rows=event["rows"], allocation=[], release=[])
        elif decode is not None and kind == "scheduled":
            rows = decode["rows"]
            require(event["request_ids"] == [r["id"] for r in rows]
                    and event["logical_lengths"] == [r["consumed"] for r in rows],
                    "Decode inputs diverged between the lifecycle and scheduler")
        elif decode is not None and kind in ("kv_alloc", "kv_free"):
            key = "allocation" if kind == "kv_alloc" else "release"
            decode[key].append(event["locs"])
        elif decode is not None and kind == "life_forward":
            width = len(decode["rows"])
            allocated = decode["allocation"]
            released = [slot for batch in decode["release"] for slot in batch]
            kept = event["retained"]
            require(event["mode"] == "DECODE" and len(allocated) == 1 and len(allocated[0]) == cap * width
                    and len(set(allocated[0])) == len(allocated[0])
                    and sorted(kept + released) == sorted(allocated[0]),
                    "Actual decode allocation, verification or rejection changed its physical query budget")
            widths[width] += 1
            totals.update(physical_queries=len(allocated[0]), retained_queries=len(kept),
                          evicted_queries=len(released), request_rounds=width)
            decode = None
    require(decode is None and bool(widths), "The actual decoder trace is incomplete")
    return dict(cap=cap, decode_width_histogram=dict(widths), **totals)


def selected_lifecycle(run, spec, events):
    selection_file = RAW / "P2-R3-serving-selection-001" / "serving_selection.json"
    selection = json.loads(selection_file.read_text())
    source = selection["selected"]["rom"]
    require(spec["source"] == source and spec["frozen_selection_sha256"] == file_digest(selection_file)
            and spec["source_fingerprints"] == check_frozen_source(source, selection),
            "The lifecycle run did not bind the exact frozen ROM serving recipe")
    recipe = json.loads((RAW / source / "load_protocol.json").read_text())
    observed_argv = spec["argv"].copy()
    observed_argv[observed_argv.index("--port") + 1] = recipe["argv"][recipe["argv"].index("--port") + 1]
    require(observed_argv == recipe["argv"], "The selected lifecycle server changed its frozen argv")

    raw = RAW / run
    server_log = raw / "server.log"
    args = next(line for line in server_log.read_text().splitlines() if "server_args=" in line)
    fields = ("page_size", "speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
    matches = {field: re.search(rf"(?:[(]|, ){field}=([0-9]+),", args) for field in fields}
    require(all(matches.values()), "The expected draft and page settings are absent from the SGLang startup log")
    numbers = {field: int(match.group(1)) for field, match in matches.items()}
    variant = json.loads((RAW / source / "variant_protocol.json").read_text())
    cap = numbers["speculative_num_draft_tokens"]
    require((numbers["page_size"], numbers["speculative_num_steps"], numbers["speculative_eagle_topk"], cap)
            == (int(observed_argv[observed_argv.index("--page-size") + 1]), variant["depth"], variant["lanes"], variant["q"]),
            "The SGLang runtime initialized a different page size or draft shape")
    require("dtype='bfloat16'" in args and "disable_cuda_graph=True" in args and not variant["target_graph"],
            "The selected lifecycle target changed the frozen BF16 eager configuration")
    require(variant["packed_commit"] and variant["device_geometry"] and variant["draft_graph"],
            "The frozen selected ROM did not use packed commit and the resident drafter")
    graph_file = raw / "drafter_graph.jsonl"
    draft_graph = read_jsonl(graph_file)
    first_replays = {e["active"]: e["bucket"] for e in draft_graph if e["event"] == "first_replay"}
    captured = {e["bucket"] for e in draft_graph if e["event"] == "capture"}
    require(first_replays == {1: 1, 2: 2, 3: 4} and captured == set(first_replays.values()),
            "The selected proposer did not capture and replay all exercised proposer buckets")
    require(all(not e["graph"] for e in events if e["event"] == "life_forward"),
            "A target CUDA graph was used in the intended eager deployment")
    geometry_run = "P2-R2-device-geometry-proof-002"
    graph_run = "P2-R2-proposer-narrow-proof-gpu-001"
    require(all(run_receipt(name)["status"] == "passed" for name in (geometry_run, graph_run)),
            "Independent geometry or narrow proposer validation is unavailable")
    shape = (variant["depth"], variant["lanes"])
    geometry, geometry_source = load(geometry_run, "device_geometry_real.json")
    candidate_geometry = [row for row in geometry["cells"]
                          if row["cap"] == cap and (row["depth"], row["lanes"]) == shape]
    graph_proof, graph_source = load(graph_run, "proposer_proof.json")
    draft_shapes = [row for row in graph_proof["same_shape_draft_graph"]
                    if (row["depth"], row["lanes"]) == shape]
    require(candidate_geometry and draft_shapes, "Independent audits lack the exact selected drafter shape")
    parity = dict(resident_geometry=dict(source=geometry_source,
                                        real_rows=sum(row["exact_real_rows"] for row in candidate_geometry),
                                        batch_sizes=[row["batch"] for row in candidate_geometry]),
                  graph_proposer=dict(source=graph_source, exact_shapes=draft_shapes))
    return dict(selection=document(selection_file), deployment=source, server_log=document(server_log),
                runtime_shape=numbers, variant=document(RAW / source / "variant_protocol.json"),
                packed_commit_configured=variant["packed_commit"], resident_geometry_configured=variant["device_geometry"],
                target_graph_runtime=False,
                proposer_graph=dict(raw=document(graph_file), first_replays=first_replays, captured_buckets=sorted(captured)),
                actual_decode_slots=verification_slots(events, cap), component_parity=parity)

def lifecycle():
    from phase2.oracle_lifecycle import validate_trace

    evidence = {}
    for run in LIFECYCLE:
        receipt = run_receipt(run)
        if receipt["status"] == "passed":
            raw, source = load(run, "lifecycle_summary.json")
            protocol, protocol_receipt = load(run, "lifecycle_protocol.json")
            client, client_receipt = load(run, "lifecycle_client.json")
            trace = RAW / run / "lifecycle_events.jsonl"
            require(raw["trace_sha256"] == file_digest(trace)
                    and raw["protocol_sha256"] == protocol_receipt["sha256"]
                    and raw["client_sha256"] == client_receipt["sha256"], "Lifecycle raw records no longer match")
            requests = {r["id"]: r for r in protocol["fixtures"]}
            clients = {rid: row for observations in client.values() for rid, row in observations["rows"].items()}
            events = read_jsonl(trace)
            audited = validate_trace(events, requests, clients)
            if run == LIFECYCLE[-1]:
                receipt["frozen_deployment"] = selected_lifecycle(run, protocol["spec"], events)
            receipt.update(summary=source, verified_trace=document(trace),
                           tested_deployment=raw["tested_deployment"], **audited)
        evidence[run] = receipt
    return evidence


def serving():
    raw, source = load(RAW_EAGER, "sequence_audit.json")
    traces = raw["native_arrival_replay"]
    native_rows, _ = load(raw["files"]["native"]["run"], "load_results.json")
    denominator = sum(len(trace["rows"]) for trace in native_rows["results"])
    counts = Counter(row["mode"] for row in raw["first_divergences"])
    pairs = {mode: {"exact": denominator - counts[mode], "compared": denominator}
             for mode in raw["files"] if mode != "native"}
    return dict(summary=source, native_arrival_pairs=dict(exact=sum(r["exact"] for r in traces),
                compared=sum(r["requests"] for r in traces)), comparisons_to_same_trace_native=pairs)


def page_controls():
    page1 = "P2-R2-native-fi-n1-001"
    page16 = "P2-R2-native-fi-page16-n1-001"
    states = {run: run_receipt(run) for run in (page1, page16)}
    if all(row["status"] == "passed" for row in states.values()):
        from phase2.oracle_page16 import compare_stock

        return dict(status="passed", receipts=states, **compare_stock(RAW / page1, RAW / page16))
    return dict(receipts=states)


def extended_lineage():
    sets = []
    for cap in (8, 16):
        run = f"P2-R1-oracle-fixed-q{cap}-001"
        report, receipt = load(run, "fixed_summary.json")
        events = read_jsonl(RAW / run / "fixed_events.jsonl")
        require(not any(not row["valid"] for row in report["pairs"]),
                "The expected fixed-work lineage groups were not all exact")
        phases = Counter(e["arm"] for e in events if e["phase"] == "decode")
        require(len(set(phases.values())) == 1, "Fixed-work arms had unequal decode round counts")
        sets.append(dict(cap=cap, source=receipt, per_arm_rounds=dict(phases),
                         aggregate_rounds=sum(phases.values()),
                         aggregate_request_rows=sum(len(e["rows"]) for e in events if e["phase"] == "decode")))
    run = "P2-R1-oracle-online-q8-001"
    report, receipt = load(run, "online_summary.json")
    cells = {}
    for arm, counts in report["decode_width_histograms"].items():
        cells[arm] = dict(rounds=sum(counts.values()),
                          request_rows=sum(int(width) * count for width, count in counts.items()),
                          peak_width=max(map(int, counts)))
    return dict(fixed_repeat_groups=sets, online_q8=dict(source=receipt, arms=cells, coverage=report["coverage"]))




def checked_drift_vector(vector, witness):
    values = np.load(vector, allow_pickle=False)
    require(file_digest(vector) == witness["vector_sha256"]
            and values.dtype == np.float32 and values.shape == (151936,)
            and np.isfinite(values).all() and int(values.argmax()) == witness["winner"]
            and values[witness["candidate_ids"]].tolist() == witness["candidate_scores"]
            and values[witness["top_ids"]].tolist() == witness["top_scores"],
            "The target decision does not match the stored full-vocabulary readback")
    return values


def archived_q8_drift():
    run = "P2-R3-oracle-drift-q8-001"
    receipt = run_receipt(run)
    if receipt["status"] != "passed":
        return dict(run=run, receipt=receipt)
    result, summary = load(run, "q8_drift_summary.json")
    plan, protocol = load(run, "drift_protocol.json")
    require(all(document(Path(source["path"])) == source for source in
                [*plan["q8"]["source"].values(), *(result[name] for name in ("events", "client", "fixtures"))]),
            "The online drift source and receipts must match their captured digests")
    client = json.loads(Path(result["client"]["path"]).read_text())
    events = read_jsonl(Path(result["events"]["path"]))
    groups = defaultdict(list)
    for event in events:
        groups[event["rows"][0]["id"].rsplit("-", 1)[0]].append(event)

    cases = {case["case"]: case for case in plan["q8"]["cases"]}
    readback = {}
    for row in result["trials"]:
        label = row["id"]
        expected = {r["meta_info"]["id"].rsplit(":", 1)[-1]: r["output_ids"] for r in client[label]}
        event_audit(groups[label], expected)
        if not row["exact_cohort"]:
            continue
        original = cases[row["case"]]["cohort"][row["source_arm"]]
        first = next(e for e in groups[label] if e["phase"] == "decode")
        fields = ("prefix", "prefix_sha256", "consumed", "tokens", "parents", "layout")
        require(all(all(old[k] == live[k] for k in fields) for old, live in
                    zip(original["event"]["rows"], first["rows"], strict=True)),
                "The restored Q8 target used different source peer geometry")
        witness = row["decision"]
        focal = first["rows"][original["index"]]
        vector = RAW / run / witness["vector"]
        require(focal["witness"] == witness and focal["committed"] == row["output"],
                "The Q8 target decision diverged from the raw verifier trace")
        readback[label] = checked_drift_vector(vector, witness)

    cohorts = {}
    for key in cases:
        record, replay = (readback[f"{key}-online-{arm}-anchor"] for arm in ("record", "replay"))
        cohorts[key] = dict(anchored_full_vocab_max_abs=float(np.abs(record - replay).max()),
                            anchored_full_vocab_bitwise_equal=np.array_equal(record.view(np.uint32), replay.view(np.uint32)),
                            native_anchor_repeats_bitwise_equal={
                                arm: np.array_equal(readback[f"{key}-online-{arm}-anchor"].view(np.uint32),
                                                    readback[f"{key}-online-{arm}-natural"].view(np.uint32))
                                for arm in ("record", "replay") if f"{key}-online-{arm}-natural" in readback})

    decode = [event for event in events if event["phase"] == "decode"]
    return dict(run=run, receipt=receipt, source=summary, protocol=protocol, trials=result["trials"], cohorts=cohorts,
                request_prefills=sum(len(event["rows"]) for event in events if event["phase"] == "prefill"),
                decode_batches=len(decode), decode_rows=sum(len(event["rows"]) for event in decode),
                slots={key: sum(len(event[key]) for event in decode) for key in ("allocated", "kept", "released")})




def selected_natural_drift():
    run = "P2-R3-oracle-drift-natural-001"
    receipt = run_receipt(run)
    if receipt["status"] != "passed":
        return dict(run=run, receipt=receipt)
    result, summary = load(run, "natural_drift_summary.json")
    plan, protocol = load(run, "drift_protocol.json")
    _, q8_protocol = load("P2-R3-oracle-drift-q8-001", "drift_protocol.json")
    require(protocol["sha256"] == q8_protocol["sha256"]
            and all(document(Path(source["path"])) == source for source in
                    [result["prepared_manifest"], *plan["natural"]["source"].values()]),
            "Natural drift did not use the same frozen case manifest and exact serving sources")

    cases = {case["case"]: case for case in plan["natural"]["cases"]}
    sources = {}
    for arm in ("rom", "dflash"):
        subset = next(row for row in result["trials"] if row["arm"] == arm)
        require(all(document(Path(subset[key]["path"])) == subset[key] for key in ("events", "client")),
                "Natural drift raw target or client output changed")
        source, source_receipt = load(run, f"{arm}/{arm}_server.json")
        original = json.loads(Path(plan["natural"]["source"][arm]["path"]).read_text())["protocol"]
        require(source["source_fingerprints"] == original["source_fingerprints"]
                and source["source"] == original["source"]
                and source["frozen_selection_sha256"] == original["frozen_selection_sha256"],
                "Natural target hooks ran against another serving deployment")
        sources[arm] = dict(source=source_receipt, events=subset["events"], client=subset["client"])

    readback = {}
    trials = []
    for row in result["trials"]:
        arm, case_key, probe = row["arm"], row["case"], row["probe"]
        case = cases[case_key]
        label = f"{case_key}-{probe}"
        events = [e for e in read_jsonl(Path(sources[arm]["events"]["path"])) if e["id"] == label]
        responses = json.loads(Path(sources[arm]["client"]["path"]).read_text())
        ids = responses[label]["output_ids"]
        decision = case["decision_prefix"]
        original = probe == "original-prompt"
        step = case["step"] if original else 0
        actual_prefix = [*case["input_ids"], *ids[:step]] if original else decision
        actual_winner = ids[step] if len(ids) > step and actual_prefix == decision else None
        require(events == row["witnesses"] and digest(decision) == row["decision_prefix_sha256"]
                and actual_winner == row["actual_winner"]
                and row["archived_winner_reproduced"] == (actual_winner == row["archived_winner"])
                and row["archived_output_reproduced"] == (ids == case["archived_outputs"][arm] if original else None),
                "Actual or archived natural token decisions did not reproduce from raw records")
        witnesses = []
        vectors = []
        for event in events:
            require(event["prefix"] == decision and event["prefix_sha256"] == digest(decision)
                    and len(set(event["cache"])) == len(event["cache"]), "The focused natural KV prefix was altered")
            if event["kind"] == "verify":
                path = event["node_path"]
                n = len(event["base_prefix"]) - 1
                expected = bytes([1]) * n + bytes(j in path for j in range(event["cap"]))
                require(event["positions"][event["node"]] == len(decision) - 1 and len(event["cache"]) == n
                        and len(set([*event["cache"], *event["allocated"]])) == n + event["cap"]
                        and event["mask_sha256"] in (None, sha256(expected).hexdigest()),
                        "The selected verifier used a different position, mask or physical KV path")
            for key in ("kind", "width", "graph", "cap", "node", "mask_sha256"):
                if key in event:
                    event["witness"][key] = event[key]
            witness = event["witness"]
            vectors.append(checked_drift_vector(RAW / run / arm / witness["vector"], witness))
            witnesses.append(witness)
        if actual_winner is not None:
            require(any(w["winner"] == actual_winner for w in witnesses),
                    "The serial natural output differs from its real target readback")
        if len(vectors) == 1:
            readback[(arm, case_key, probe)] = vectors[0]
        trials.append({k: value for k, value in row.items() if k not in ("witnesses", "client", "events")}
                      | {"readbacks": witnesses})

    comparisons = []
    for key in cases:
        for probe in ("original-prompt", "fresh-prefill"):
            left, right = (readback.get((arm, key, probe)) for arm in sources)
            if left is not None and right is not None:
                comparisons.append(dict(case=key, protocol=probe, axes="rom vs dflash",
                                        max_abs=float(np.abs(left - right).max()),
                                        bitwise_equal=np.array_equal(left.view(np.uint32), right.view(np.uint32))))
        for arm in sources:
            left, right = (readback.get((arm, key, probe)) for probe in ("original-prompt", "fresh-prefill"))
            if left is not None and right is not None:
                comparisons.append(dict(case=key, protocol=arm, axes="original prompt vs fresh prefill",
                                        max_abs=float(np.abs(left - right).max()),
                                        bitwise_equal=np.array_equal(left.view(np.uint32), right.view(np.uint32))))
    return dict(run=run, receipt=receipt, summary=summary, protocol=protocol, sources=sources,
                trials=trials, comparisons=comparisons)



def independent_same_prefix_fp32():
    run = "P2-R3-oracle-drift-fp32-001"
    receipt = run_receipt(run)
    if receipt["status"] != "passed":
        return dict(run=run, receipt=receipt)
    result, summary = load(run, "g0_fp32_summary.json")
    exact, exact_receipt = load(run, "g0_fp32_protocol.json")
    plan, protocol = load(run, "drift_protocol.json")
    common = [load(f"P2-R3-oracle-drift-{mode}-001", "drift_protocol.json")[1]["sha256"]
              for mode in ("q8", "natural")]
    model = Path(result["target"])
    require(all(protocol["sha256"] == digest for digest in common)
            and result["case_protocol_sha256"] == exact_receipt["sha256"]
            and exact["checkpoint_storage_dtype"] == "BF16" and result["tensors"] == "torch.float32"
            and file_digest(model / "model.safetensors.index.json") == exact["checkpoint_index_sha256"]
            and file_digest(model / "config.json") == exact["config_sha256"],
            "The independent FP32 reference changed frozen weights, precision, or exact prefixes")
    cases = [case for mode in ("q8", "natural") for case in plan[mode]["cases"]]
    for case in cases:
        key = case["case"]
        prepared = exact["rows"][key]
        witness = result["observations"][key]
        prefix = case["decision_prefix"]
        require(prepared["input_ids"] == prefix and witness["prefix_sha256"] == prepared["prefix_sha256"] == digest(prefix)
                and witness["candidate_ids"] == prepared["candidate_ids"] == case["candidate_ids"]
                and witness["repeated_bitwise_exact"]
                and witness["signed_pair_margin"] == witness["candidate_scores"][0] - witness["candidate_scores"][1],
                "An independently computed decision does not match its registered case")
        checked_drift_vector(RAW / run / witness["vector_file"], witness)
    return dict(run=run, receipt=receipt, source=summary, protocol=protocol, exact_fp32_cases=exact_receipt,
                reference=result["reference"], memory=result["memory"], observations=result["observations"])


def historical_serving():
    from phase2.gsm_he_regression_scoring import familywise_lower

    selection, selection_receipt = load("P2-R3-serving-selection-001", "serving_selection.json")
    reports = {}
    for control, run in (("dflash", "P2-Q-gsm-he-score-001"), ("native", "P2-Q-gsm-he-native-score-001")):
        if run_receipt(run)["status"] != "passed":
            continue
        paired, paired_receipt = load(run, "quality_paired_regression.json")
        scored, scores_receipt = load(run, "scores.json")
        require(scored["complete"] and paired["scoring_sha256"] == scores_receipt["sha256"]
                and not paired["independent_quality_claim"], "The full historical serving score changed")
        sources = paired["source_generation"]
        for role, family in (("rom", "rom"), ("target", control)):
            source = sources[role]
            path = Path(source["source"])
            require(source["deployment"] == selection["selected"][family]
                    and source["predictions_sha256"] == scored["predictions_sha256"][role]
                    == file_digest(path / f"predictions.{role}.jsonl")
                    and source["server_sha256"] == file_digest(path / "server.log")
                    and (path / "status").read_text().strip() == "passed",
                    "Historical paired results changed the frozen serving arm or prediction artifact")
        for row in paired["comparisons"]:
            votes = Counter((e["target"] == "passed", e["rom"] == "passed")
                            for e in scored["per_example"][row["dataset"]])
            n = sum(votes.values())
            gains, losses = votes[False, True], votes[True, False]
            require((n, gains, losses) == (row["examples"], row["paired_gains"], row["paired_losses"])
                    and row["familywise_one_sided95_lower"] == familywise_lower(n, gains, losses, len(paired["comparisons"])),
                    "Historical discordant outcomes no longer reproduce the corrected interval")
        reports[control] = dict(source=paired_receipt, scores=scores_receipt, sources=sources,
                                comparisons=paired["comparisons"])
    predictions = {r["sources"]["rom"]["predictions_sha256"] for r in reports.values()}
    require(len(predictions) <= 1, "The historical controls did not share exactly one frozen ROM sample")
    sequence_run = "P2-Q-gsm-he-sequence-report-001"
    sequence_source = None
    if run_receipt(sequence_run)["status"] == "passed":
        audited, sequence_source = load(sequence_run, "historical_sequence_audit.json")
        require(predictions == {audited["identical_candidate_prediction_sha256"]},
                "The historical sequence audit used another frozen ROM sample")
        for key, pair in audited["pairs"].items():
            report = reports[key.lower()]
            require(report["comparisons"] == pair["score"]["comparisons"],
                    "The historical sequence audit used other paired results")
            output = pair["output_comparison"]
            require(all(output[row["dataset"]]["exact_sequences"] == row["identical_token_sequences"]
                        and output[row["dataset"]]["examples"] == row["examples"] for row in report["comparisons"]),
                    "Stored output identity differs from the scored populations")
            report["sequence_comparison"] = {task: {k: value for k, value in cells.items() if k != "examples_detail"}
                                             for task, cells in output.items()}
    return dict(selection=selection_receipt, controls=reports, sequence_source=sequence_source,
                candidate_rescoring_disagreements=audited["candidate_rescoring_disagreements"] if sequence_source else None)


def quality():
    raw, source = load(V0_QUALITY, "historical_quality_audit.json")
    historical = []
    for row in raw["results"]:
        lower = row["conservative_one_sided_delta_lower95"]
        historical.append(row | dict(historical_pass_minus_2pp=lower >= -0.02))
    preflight, preflight_receipt = load("P2-R3-ifeval-preflight-002", "ifeval_preflight.json")
    require(preflight["stable"] and preflight["examples"] == 256,
            "The preregistered IFEval evaluator must cover the frozen 256 examples")
    independent = []
    for path in sorted(RAW.glob("P2-R3-*/ifeval_paired_natural.json")):
        if run_receipt(path.parent.name)["status"] != "passed":
            continue
        documented = json.loads(path.read_text())
        selection_file = RAW / "P2-R3-serving-selection-001" / "serving_selection.json"
        require(documented["frozen_selection_sha256"] == file_digest(selection_file),
                "Independent scores were generated using another frozen selection")
        selection = json.loads(selection_file.read_text())
        expected = [("rom", documented["rom"])] + [(row["family"], row["control"])
                                                    for row in documented["comparisons"]]
        require({family for family, _ in expected} == {"rom", "native", "dflash", "eagle3"},
                "A registered quality control is missing")
        for family, arm in expected:
            require(arm["deployment"] == selection["selected"][family] and
                    arm["raw_sha256"] == file_digest(RAW / arm["run"] / "natural_results.json"),
                    "The quality score changed its published serving source")
        comparisons = documented["comparisons"]
        require(all(c["examples"] == 256 for c in comparisons), "The independent scoring panel changed")
        independent.append(dict(source=document(path), selection=document(selection_file), rom=documented["rom"],
                                comparisons=comparisons,
                                bounded_endpoint_passed=all(c["meets_bounded_endpoint"] for c in comparisons)))
    actual_history = historical_serving()
    completed_controls = len(actual_history["controls"])
    historical_status = {0: "not_run", 1: "one_control_measured", 2: "measured"}
    return dict(source=source, historical_v0=historical,
                phase2_historical_task_replay=historical_status[completed_controls],
                phase2_historical_serving=actual_history,
                independent_quality_status="measured" if independent else "not_run",
                independent_evaluator_preflight=preflight_receipt, independent_quality=independent,
                G4="inconclusive",
                G4_scope="The bounded IFEval endpoint is reported independently from full task and model generalization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = dict(eager=correctness(RAW_G0, "g0_summary.json"),
                    graph=correctness(RAW_GRAPH, "g0_graph_summary.json", graph=True),
                    independent_fp32=fp32(), packed_commit=packed_commit(), lifecycle=lifecycle(),
                    fixed_length_serving=serving(), quality=quality(), stock_native_flashinfer=page_controls(),
                    extended_lineage=extended_lineage(), archived_q8_drift=archived_q8_drift(),
                    selected_natural_drift=selected_natural_drift(), independent_same_prefix_fp32=independent_same_prefix_fp32(),
                    remaining_correctness=["larger ROM speculative pages", "radix prefix cache reuse",
                                           "extended mixed natural EOS workload",
                                           "independent broad numerical series"],
                    natural_eos_acceptance_accounting="use retained KV or normalized output/verify rounds")
    save_json(args.output, evidence)


if __name__ == "__main__":
    main()

"""Re-probe recorded Q8 cohorts and earliest frozen ROM Q6/DFlash token divergences."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.natural_service import deployment
from phase2.oracle_contract import ancestry, digest, read_jsonl, request_id, row_key
from phase2.oracle_evidence import document, run_receipt
from phase2.oracle_g0 import completion
from phase2.oracle_fp32 import run as run_fp32, storage_dtype
from phase2.oracle_report import event_audit, require
from phase2.serving_selection import check_frozen_source

RAW = Path("results/raw")
ONLINE = RAW / "P2-R1-oracle-online-q8-001"
SELECTION = RAW / "P2-R3-serving-selection-001" / "serving_selection.json"
HOLDOUT = RAW / "P2-R3-holdout-arrivals-003" / "holdout_natural.json"
NATURAL_RUNS = {"rom": "P2-R3-natural-rom-001", "dflash": "P2-R3-natural-dflash-001"}
NATURAL_COUNT = 3


def load(path):
    return json.loads(path.read_text())


def first_difference(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)


def q8_cases():
    summary_path = ONLINE / "online_summary.json"
    events_path = ONLINE / "online_events.jsonl"
    summary = load(summary_path)
    require((ONLINE / "status").read_text().strip() == "passed"
            and file_digest(events_path) == summary["events_sha256"],
            "Recorded online source events no longer match their passed run")
    changes = sorted(summary["commit_changes"], key=lambda item: (item["round"], item["id"]))
    keys = {row_key(change) for change in changes}
    groups = {key: {} for key in keys}
    prefills = {}
    preceding = {}
    for event in read_jsonl(events_path):
        arm = event["arm"]
        if event["phase"] == "prefill":
            prefills.update({(arm, row["id"]): row for row in event["rows"]})
            continue
        for idx, row in enumerate(event["rows"]):
            key = row_key(row)
            if key in keys:
                require(arm not in groups[key], "One focal key was repeated in an online arm")
                origins = []
                for peer in event["rows"]:
                    peer_key = arm, peer["id"]
                    origin = prefills[peer_key]
                    previous = preceding.get(peer_key)
                    inherited_prefix = ([*previous["prefix"], *previous["committed"]] if previous
                                        else [*origin["input_ids"], origin["anchor"]])
                    inherited_cache = previous["cache"] if previous else origin["cache"]
                    require(inherited_prefix == peer["prefix"] and digest(inherited_prefix) == peer["prefix_sha256"]
                            and len(inherited_cache) == peer["consumed"]
                            and peer["cache"][:peer["consumed"]] == inherited_cache,
                            "The archived peer no longer inherits the original logical prefix and slots")
                    origins.append(dict(origin=origin, incoming_cache=inherited_cache,
                                        preceding_round=previous["round"] if previous else None))
                groups[key][arm] = {"index": idx, "event": event, "peer_origins": origins}
        preceding.update({(arm, row["id"]): row for row in event["rows"]})
    result = []
    for change in changes:
        key = row_key(change)
        both = groups[key]
        require(set(both) == {"online-record", "online-replay"},
                "The changed online commit is missing its source cohort")
        a, b = (both[arm]["event"]["rows"][both[arm]["index"]] for arm in ("online-record", "online-replay"))
        require(a["prefix"] == b["prefix"] and digest(a["prefix"]) == key[2]
                and a["tokens"] == b["tokens"] and a["parents"] == b["parents"] and a["layout"] == b["layout"],
                "Focal online rows do not share their exact prefix and candidate geometry")
        left, right = (both[arm]["event"] for arm in ("online-record", "online-replay"))
        require([row["id"] for row in left["rows"]] == [row["id"] for row in right["rows"]]
                and right["lookup"]["kind"] == "online_hit" and left["cap"] == right["cap"] == 8,
                "Expected exact ordered Q8 cohorts and an actual online replay")
        step = first_difference(a["committed"], b["committed"])
        require(step is not None and a["nodes"][:step + 1] == b["nodes"][:step + 1],
                "The source commits do not split after a common verified candidate prefix")
        node = a["nodes"][step]
        path = ancestry(a["parents"])[node]
        require(a["nodes"][:step + 1] == path
                and [a["tokens"][idx] for idx in path] == [a["prefix"][-1], *a["committed"][:step]],
                "The focal decision node does not represent the reference prefix")
        result.append(dict(case=f"q8-{a['id']}", cohort=both, focal_key=list(key), decision_node=node,
                           match_count=step, decision_prefix=[*a["prefix"], *a["committed"][:step]],
                           candidate_ids=[a["committed"][step], b["committed"][step]]))
    require(len(result) == 2, "The original Q8 online audit does not have its two registered changed commits")
    return dict(source={"summary": document(summary_path), "events": document(events_path)}, cases=result)


def finished_natural():
    selection = load(SELECTION)
    contract = load(HOLDOUT)
    input_hash = file_digest(HOLDOUT)
    selections = {trace["trace"]: trace for trace in contract["traces"]}
    histories = {}
    sources = {}
    for arm, run in NATURAL_RUNS.items():
        path = RAW / run / "natural_results.json"
        require(run_receipt(run)["status"] == "passed", f"A passed natural arm is required for {arm}")
        data = load(path)
        spec = data["protocol"]
        require(spec["trace_sha256"] == input_hash and spec["frozen_selection_sha256"] == file_digest(SELECTION)
                and spec["source"] == selection["selected"][arm]
                and spec["source_fingerprints"] == check_frozen_source(spec["source"], selection)
                and data["server_log_sha256"] == file_digest(RAW / run / "server.log"),
                f"The natural {arm} source does not match the exact frozen run")
        histories[arm] = {trace["trace"]: trace for trace in data["traces"]}
        require(set(histories[arm]) == set(selections), "The natural deployment did not serve every frozen trace")
        sources[arm] = document(path)
    return selections, histories, sources


def natural_cases():
    traces, histories, sources = finished_natural()
    occurrences = []
    for name, trace in sorted(traces.items()):
        if trace.get("quality_only", False):
            continue
        clients = [{r["id"]: r for r in histories[arm][name]["rows"]} for arm in NATURAL_RUNS]
        for req in trace["requests"]:
            rid = req["id"]
            left, right = (client[rid] for client in clients)
            require(all(r["problem"] == req["problem"] and r["input_length"] == len(req["input_ids"])
                        and r["cap"] == req["output_length"] for r in (left, right)),
                    f"Original holdout request drift at {rid}")
            if left["failure"] is not None or right["failure"] is not None:
                continue
            rom_ids, dflash_ids = (r["output_ids"] for r in (left, right))
            step = first_difference(rom_ids, dflash_ids)
            if step is not None:
                occurrences.append(dict(step=step, trace=name, original_id=rid, problem=req["problem"],
                                        input_ids=req["input_ids"], output_length=req["output_length"],
                                        decision_prefix=[*req["input_ids"], *rom_ids[:step]],
                                        candidate_ids=[rom_ids[step], dflash_ids[step]],
                                        archived_outputs=dict(zip(NATURAL_RUNS, (rom_ids, dflash_ids), strict=True))))
    seen = set()
    chosen = []
    for row in sorted(occurrences, key=lambda item: (item["step"], item["trace"], item["original_id"])):
        if row["problem"] in seen:
            continue
        seen.add(row["problem"])
        chosen.append(row | {"case": row["problem"].replace("/", "-")})
        if len(chosen) == NATURAL_COUNT:
            break
    require(len(chosen) == NATURAL_COUNT, "The preregistered early natural split sample is incomplete")
    return dict(source={"selection": document(SELECTION), "trace": document(HOLDOUT), **sources},
                sampling="First three distinct problems by zero-based split, trace ID, request ID; performance panels only",
                completed_pair_token_splits=len(occurrences), cases=chosen)


def fp32_protocol(plan):
    rows = {}
    for arm in ("q8", "natural"):
        for case in plan[arm]["cases"]:
            prefix = case["decision_prefix"]
            rows[case["case"]] = dict(input_ids=prefix, prefix_sha256=digest(prefix), candidate_ids=case["candidate_ids"])
    return {"rows": rows, **storage_dtype()}


@contextmanager
def host_server(out, phase, *, source=None, plugin, extra):
    port = engine.port_number()
    if source:
        command, env, protocol = deployment(source, port, out, selection=SELECTION)
    else:
        command = engine.server_command("rom8", port, graph=False, log_interval=40)
        command[command.index("ROMNEXT")] = "ROMDRIFT"
        env = engine.serving_env("rom8")
        env["ROM_PHASE2_PACKED_COMMIT"] = "0"
        protocol = {"argv": command, "shape": "Q8 original eager target with recorded tree probe"}
    plugins = env.get("ROM_PHASE2_PLUGINS", "").split(",")
    env["ROM_PHASE2_PLUGINS"] = ",".join([*filter(None, plugins), *plugin])
    env.update(extra)
    with (out / f"{phase}_server.log").open("w") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            protocol["ready_s"] = engine.wait_ready(proc, port, 390)
            save_json(out / f"{phase}_server.json", protocol)
            yield port
        finally:
            engine.stop_server(proc)


def q8_jobs(plan):
    jobs = []
    fixtures = {}
    for case in plan["cases"]:
        for arm, original in case["cohort"].items():
            source = original["event"]["rows"]
            for force in (False, True):
                variant = f"{case['case']}-{arm}-{'anchor' if force else 'natural'}"
                requests = []
                row_index = {}
                for i, row in enumerate(source):
                    logical = f"{variant}-{i}"
                    fixture = dict(id=logical, prefix=row["prefix"], force_anchor=force,
                                   tokens=row["tokens"], parents=row["parents"], serial_future=[], ideal_path=[])
                    if i == original["index"]:
                        fixture.update(decision_node=case["decision_node"], candidate_ids=case["candidate_ids"])
                    fixtures[logical] = fixture
                    row_index[logical] = i
                    requests.append(dict(id=request_id("drift-q8", logical), input_ids=row["prefix"][:-1],
                                         output_length=1 + min(row["remaining"], 8)))
                jobs.append(dict(id=variant, case=case["case"], source_arm=arm, forced_anchor=force,
                                 requests=requests, row_index=row_index, source=original,
                                 source_decision_step=case["match_count"], source_decision_node=case["decision_node"]))
    return jobs, fixtures


def witness_valid(witness, directory):
    require(witness["vocab_size"] > 150000 and file_digest(directory / witness["vector"]) == witness["vector_sha256"],
            "An exact decision did not preserve its full vocabulary vector")


def q8_pass(out, plan):
    jobs, fixtures = q8_jobs(plan)
    input_file = out / "q8_fixtures.json"
    events_path = out / "q8_events.jsonl"
    outputs_path = out / "q8_client.json"
    save_json(input_file, {"drift-q8": fixtures})
    extra = dict(ROM_PHASE2_ORACLE_EVENTS=str(events_path.resolve()),
                 ROM_PHASE2_ORACLE_PROBES=str(input_file.resolve()),
                 ROM_PHASE2_DRIFT_VECTOR_DIR=str(out.resolve()))
    responses = {}
    with host_server(out, "q8", plugin=("rom_phase2_oracle", "rom_phase2_drift"), extra=extra) as port:
        for job in jobs:
            responses[job["id"]] = completion(port, job["requests"])["rows"]
            save_json(outputs_path, responses)
    raw = read_jsonl(events_path)
    all_rows = []
    for job in jobs:
        j_id = job["id"]
        by_id = job["row_index"]
        events = [event for event in raw if any(row["id"] in by_id for row in event["rows"])]
        expected = {row["meta_info"]["id"].rsplit(":", 1)[-1]: row["output_ids"] for row in responses[j_id]}
        event_audit(events, expected)
        prefill = events[0]
        first = next(event for event in events if event["phase"] == "decode")
        require(prefill["phase"] == "prefill" and set(by_id) == {row["id"] for row in prefill["rows"]},
                "The grouped prefill did not enter the scheduler atomically")
        require([row["id"] for row in first["rows"]] == list(by_id),
                "The target changed the exact ordered peer cohort")
        original = job["source"]["event"]["rows"]
        focal = job["source"]["index"]
        observed = first["rows"][focal]
        lookup = first["lookup"]["kind"]
        report = dict(id=j_id, case=job["case"], width=len(first["rows"]), forced_anchor=job["forced_anchor"],
                      source_arm=job["source_arm"], exact_cohort=(lookup == "probe"), anchor_changes=[
                          dict(actual=row["native_prefill_anchor"], recorded=original[i]["prefix"][-1],
                               logical_id=original[i]["id"])
                          for i, row in enumerate(prefill["rows"])
                          if row["native_prefill_anchor"] != original[i]["prefix"][-1]])
        if report["exact_cohort"]:
            require(all((a["prefix"], a["tokens"], a["parents"], a["layout"]) ==
                        (b["prefix"], b["tokens"], b["parents"], b["layout"])
                        for a, b in zip(first["rows"], original, strict=True)),
                    "Re-prefill changed source prefix, mask, tree edges or positions")
            witness = observed["witness"]
            witness_valid(witness, out)
            step = job["source_decision_step"]
            reached = len(observed["nodes"]) > step and observed["nodes"][step] == job["source_decision_node"]
            if reached:
                require(observed["committed"][step] == witness["winner"],
                        "The target committed a different token at the restored decision node")
            report.update(decision=witness, reached_decision_node=reached, output=observed["committed"],
                          original_output=original[focal]["committed"],
                          retained=observed["nodes"], original_retained=original[focal]["nodes"],
                          original_reproduced=(observed["nodes"], observed["committed"]) ==
                                              (original[focal]["nodes"], original[focal]["committed"]))
        elif job["forced_anchor"]:
            raise ValueError("An explicitly restored recorded cohort missed its exact prefix")
        all_rows.append(report)
    save_json(out / "q8_drift_summary.json", dict(trials=all_rows, events=document(events_path),
              client=document(outputs_path), fixtures=document(input_file),
              scope="Fresh prefill of the archived consumed tokens and peer cohort. Explicit supplied anchor tracked separately."))


def natural_jobs(plan):
    jobs = []
    fixtures = {}
    for case in plan["cases"]:
        for protocol in ("original-prompt", "fresh-prefill"):
            label = f"{case['case']}-{protocol}"
            rid = request_id("drift-natural", label)
            is_original = protocol == "original-prompt"
            requests = [dict(id=rid, input_ids=case["input_ids"] if is_original else case["decision_prefix"],
                             output_length=case["output_length"] if is_original else 1,
                             sampling={"ignore_eos": False})]
            fixtures[rid] = dict(id=label, decision_prefix=case["decision_prefix"],
                                 candidate_ids=case["candidate_ids"])
            jobs.append(dict(id=label, case=case, protocol=protocol, requests=requests))
    return jobs, fixtures


def natural_pass(out, plan):
    jobs, fixtures = natural_jobs(plan)
    manifest = out / "natural_fixtures.json"
    save_json(manifest, fixtures)
    all_rows = []
    for arm in NATURAL_RUNS:
        here = out / arm
        here.mkdir()
        events_path = here / "logit_events.jsonl"
        outputs_path = here / "client.json"
        selection = load(SELECTION)
        extra = dict(ROM_PHASE2_DRIFT_NATURAL=str(manifest.resolve()),
                     ROM_PHASE2_DRIFT_NATURAL_EVENTS=str(events_path.resolve()),
                     ROM_PHASE2_DRIFT_VECTOR_DIR=str(here.resolve()))
        responses = {}
        with host_server(here, arm, source=selection["selected"][arm], plugin=("rom_phase2_drift",), extra=extra) as port:
            for job in jobs:
                responses[job["id"]] = completion(port, job["requests"])["rows"][0]
                save_json(outputs_path, responses)
        raw = read_jsonl(events_path)
        for job in jobs:
            case = job["case"]
            response = responses[job["id"]]
            ids = response["output_ids"]
            source = case["decision_prefix"]
            step = 0 if job["protocol"] == "fresh-prefill" else case["step"]
            reaches_prefix = [*job["requests"][0]["input_ids"], *ids[:step]] == source
            observed = [event for event in raw if event["id"] == job["id"]]
            for event in observed:
                require(event["prefix"] == source and event["prefix_sha256"] == digest(source)
                        and len(event["cache"]) == (len(event["base_prefix"]) - 1 if event["kind"] == "verify" else len(source))
                        and len(set(event["cache"])) == len(event["cache"]),
                        "The observed target did not read the exact registered logical cache")
                if event["kind"] == "verify":
                    require(len(event["allocated"]) == event["cap"] and
                            not set(event["allocated"]).intersection(event["cache"]),
                            "Fresh verify query slots overlap the previous committed KV")
                witness_valid(event["witness"], here)
            winner = ids[step] if reaches_prefix and step < len(ids) else None
            if winner is not None:
                require(any(e["witness"]["winner"] == winner for e in observed),
                        f"{job['id']} reached the frontier without a matching raw target winner")
            original_winner = case["candidate_ids"][tuple(NATURAL_RUNS).index(arm)]
            all_rows.append(dict(arm=arm, case=case["case"], probe=job["protocol"], source_step=case["step"],
                                 decision_prefix_sha256=digest(source), archived_winner=original_winner,
                                 reached_original_prefix=reaches_prefix, actual_winner=winner,
                                 archived_winner_reproduced=winner == original_winner,
                                 archived_output_reproduced=(ids == case["archived_outputs"][arm]
                                                             if job["protocol"] == "original-prompt" else None),
                                 witnesses=observed, events=document(events_path), client=document(outputs_path)))
    save_json(out / "natural_drift_summary.json", dict(trials=all_rows, prepared_manifest=document(manifest),
              scope="Exact selected deployments. Serial original-prompt repeats and fresh full-prefix prefill are separate."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "q8", "natural", "fp32"))
    args = parser.parse_args()
    out = Path(os.environ["ROM_NEXT_RUN"])
    plan = dict(q8=q8_cases(), natural=natural_cases())
    save_json(out / "drift_protocol.json", plan)
    if args.mode == "prepare":
        for _, fixtures in (q8_jobs(plan["q8"]), natural_jobs(plan["natural"])):
            require(bool(fixtures), "No prepared drift probes")
        references = fp32_protocol(plan)
        print({key: len(case["input_ids"]) for key, case in references["rows"].items()}, flush=True)
    elif args.mode == "q8":
        q8_pass(out, plan["q8"])
    elif args.mode == "natural":
        natural_pass(out, plan["natural"])
    else:
        references = fp32_protocol(plan)
        save_json(out / "g0_fp32_protocol.json", references)
        run_fp32(out, references)


if __name__ == "__main__":
    main()

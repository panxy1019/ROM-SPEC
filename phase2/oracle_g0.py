"""Probe one archived BF16 divergence and live stopping boundaries in pinned SGLang."""

import argparse
from collections import Counter
from contextlib import contextmanager
import http.client
import json
import math
import os
from pathlib import Path
import subprocess

from tokenizers import Tokenizer

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_contract import digest, read_jsonl, request_id
from phase2.oracle_driver import warm
from phase2.oracle_report import event_audit, require

ARCHIVED = Path("results/raw/E0-Q8-openloop-prefix-reference-001/openloop_prefix_reference.json")
PROBLEM = "gsm8k/train/3848"
PAIR = [1744, 1438]
EOS_QUESTIONS = (
    "Reply with exactly the number 4.",
    "Repeat this response exactly: OK",
    "What is 1+1? Respond with only a single digit.",
    "Is snow white? Answer yes or no.",
)


@contextmanager
def serving(mode, out, *, phase, probe_file=None, native_pair=None, graph=False, packed_commit=False):
    port = engine.port_number()
    command = engine.server_command(mode, port, graph=graph, log_interval=40)
    env = engine.serving_env(mode)
    env["ROM_PHASE2_PLUGINS"] = "rom_phase2_g0"
    env["ROM_PHASE2_PACKED_COMMIT"] = str(int(packed_commit))
    if native_pair:
        env["ROM_PHASE2_NATIVE_LOGITS"] = str((out / f"{phase}_logits.jsonl").resolve())
        env["ROM_PHASE2_NATIVE_PAIR"] = json.dumps(native_pair)
    else:
        command[command.index("ROMNEXT")] = "ROMG0"
        env["ROM_PHASE2_PLUGINS"] += ",rom_phase2_oracle"
        env["ROM_PHASE2_ORACLE_EVENTS"] = str((out / f"{phase}_events.jsonl").resolve())
        env["ROM_PHASE2_ORACLE_PROBES"] = str(probe_file.resolve())
    with (out / f"{phase}_server.log").open("w") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready = engine.wait_ready(proc, port, 390)
            save_json(out / f"{phase}_server.json", dict(argv=command, readiness_seconds=ready,
                      target_dir=str(engine.MODEL.resolve()), logit_pair=native_pair, packed_commit=packed_commit))
            yield port
        finally:
            engine.stop_server(proc)


def completion(port, requests):
    sampling = [dict(temperature=0, ignore_eos=True, max_new_tokens=r["output_length"]) | r.get("sampling", {})
                for r in requests]
    body = dict(rid=[r["id"] for r in requests], input_ids=[r["input_ids"] for r in requests],
                sampling_params=sampling, stream=False)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST", "/generate", body=json.dumps(body), headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        packet = response.read()
        require(response.status == 200, f"Boundary probe HTTP {response.status}: {packet[:1400]!r}")
        rows = json.loads(packet)
    finally:
        conn.close()
    for row, req in zip(rows, requests, strict=True):
        sent = req["output_length"]
        generated = len(row["output_ids"])
        reason = row["meta_info"]["finish_reason"]
        length_ok = generated == sent if "sampling" not in req else 1 <= generated <= sent
        require(row["meta_info"]["id"] == req["id"] and length_ok and reason,
                f"Boundary probe returned an incomplete result for {req['id']}")
    return dict(rows=rows)


def archived_case(inputs):
    document = json.loads(ARCHIVED.read_text())
    cases = [case for case in document["rows"] if case["problem"] == PROBLEM
             and case["first_token_index"] == 2 and case["bf16_gap_ulps"] == 4]
    require(len(cases) >= 3, "The shared archived 4-ULP prefix is missing")
    prefix = cases[0]["prefix"]
    require(all(case["prefix"] == prefix and
                [case["native_token"], case["proposed_token"]] == PAIR for case in cases),
            "Archived cases disagree on focused prefix or competitors")
    original_prompt = next(row["input_ids"] for row in inputs if row["id"] == PROBLEM)
    require(original_prompt == prefix[:-cases[0]["first_token_index"]],
            "Archived prefix no longer matches the original frozen prompt")
    return dict(cases=cases, prefix=prefix, prompt=original_prompt, prefix_sha256=digest(prefix), pair_ids=PAIR)


def request(label, ids, length, *, stop=None, expect_eos=False):
    kwargs = {}
    if stop is not None or expect_eos:
        kwargs["sampling"] = {"ignore_eos": False, "no_stop_trim": True}
        if stop is not None:
            kwargs["sampling"]["stop_token_ids"] = [stop]
    return dict(id=label, input_ids=ids, output_length=length, **kwargs)


def native_request(port, label, ids, length):
    return completion(port, [request(request_id("g0-native", label), ids, length)])["rows"][0]["output_ids"]


def native_fixtures(out, inputs, archived):
    tokenizer = Tokenizer.from_file(str(engine.MODEL / "tokenizer.json"))
    eos = set(json.loads((engine.MODEL / "generation_config.json").read_text())["eos_token_id"])
    cases = []
    with serving("native", out, phase="g0_native", native_pair=PAIR) as port:
        warm(port, inputs, [1])
        original = native_request(port, "archived-original", archived["prompt"], 5)
        native_request(port, "archived-full-prefix", archived["prefix"], 1)
        focused = native_request(port, "archived-reanchor", archived["prefix"][:-1], 5)
        if archived["prompt"] + original[:2] != archived["prefix"]:
            print("Original serial run changed its prefix before the archived point", flush=True)
        controls = []
        for i, prompt_index in enumerate((0, 1, 32)):
            base = inputs[prompt_index]["input_ids"]
            output = native_request(port, f"control-{i}", base, 6)
            controls.append((base, output))
        for i, query in enumerate(EOS_QUESTIONS):
            prompt = f"<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            output = native_request(port, f"natural-discovery-{i}", ids, 12)
            pos = next((j for j, token in enumerate(output) if token in eos), None)
            cases.append(dict(question=query, prompt_ids=ids, output_ids=output, first_eos=pos))
            if pos is None or pos == 0:
                continue
            shortened = [*ids, *output[:pos - 1]]
            exact = native_request(port, f"natural-exact-{i}", shortened, 6)
            if exact[0] in eos or exact[1] not in eos:
                continue
            observed = completion(port, [request(request_id("g0-native", f"natural-stop-{i}"),
                                                 shortened, 6, expect_eos=True)])["rows"][0]
            if observed["output_ids"] == exact[:2] and observed["meta_info"]["finish_reason"] == {
                    "type": "stop", "matched": exact[1]}:
                natural = (shortened, exact)
                break
        else:
            natural = None
    require(controls[0][1][1] not in eos and controls[0][1][0] != controls[0][1][1],
            "Chosen forced-stop fixture does not stop at decode")
    return dict(reanchor=focused, controls=controls, natural=natural, original_serial=original,
                natural_discovery=cases, eos_ids=sorted(eos))


def candidate_fixture(archived, native):
    fixed = dict(archived=dict(input_ids=archived["prefix"][:-1], output=native["reanchor"],
                              output_length=6, tokens=[archived["prefix"][-1], *PAIR],
                              parents=[-1, 0, 0]))
    fixtures = (("forced-stop", native["controls"][0], 6),
                ("length-cap", native["controls"][1], 3),
                ("long-control", native["natural"] or native["controls"][2], 10 if native["natural"] is None else 6))
    for name, (base, output), output_length in fixtures:
        if name == "long-control" and native["natural"]:
            name = "natural-eos"
        draft = output[:min(5, output_length - 1)]
        fixed[name] = dict(input_ids=base, output=output, output_length=output_length,
                           tokens=draft, parents=[-1, *range(len(draft) - 1)])
    return fixed


def probe_protocol(out, cap, archived, native, *, graph=False):
    fixtures = candidate_fixture(archived, native)
    forward = list(fixtures)
    groups = {"single": ["archived"], "ordered": forward, "reversed": forward[::-1]}
    if graph:
        groups["pair"] = [forward[3], "archived"]
        groups["padded"] = ["length-cap", "archived", "forced-stop"]
    candidates = {}
    commands = {}
    for group, order in groups.items():
        commands[group] = []
        for name in order:
            key = f"q{cap}.{group}.{name}"
            fixture = fixtures[name]
            fields = {}
            if name == "forced-stop":
                fields["stop"] = fixture["output"][1]
            if name == "natural-eos":
                fields["expect_eos"] = True
            commands[group].append(request(request_id("probe-g0", key), fixture["input_ids"],
                                           fixture["output_length"], **fields))
            prefix = [*fixture["input_ids"], fixture["tokens"][0]]
            candidates[key] = dict(prefix_sha256=digest(prefix), tokens=fixture["tokens"],
                                   parents=fixture["parents"], pair_ids=PAIR,
                                   serial_future=fixture["output"][1:], ideal_path=list(range(len(fixture["tokens"]))))
    save_json(out / f"g0_q{cap}_protocol.json", dict(commands=commands, cap=cap, graph=graph, fixtures=fixtures,
              archived_prefix_sha256=archived["prefix_sha256"], eos_ids=native["eos_ids"]))
    probe_file = out / f"g0_q{cap}_candidates.json"
    save_json(probe_file, {"probe-g0": candidates})
    return commands, probe_file


def spec_experiment(out, inputs, cap, archived, native, *, graph=False, packed_commit=False):
    commands, probe_file = probe_protocol(out, cap, archived, native, graph=graph)
    clients = {}
    with serving(f"rom{cap}", out, probe_file=probe_file, phase=f"g0_q{cap}",
                 graph=graph, packed_commit=packed_commit) as port:
        warm(port, inputs, [1, 4])
        for group, group_requests in commands.items():
            rows = completion(port, group_requests)["rows"]
            clients[group] = {row["meta_info"]["id"].rpartition(":")[2]: row for row in rows}
            save_json(out / f"g0_q{cap}_client.json", clients)
    return clients


def bf16_pair_gap(scores):
    """Signed margin for the archived native winner, scaled at the larger magnitude."""
    scale = max(abs(score) for score in scores)
    ulp = math.ldexp(1., max(-126, math.frexp(scale)[1] - 1) - 7)
    return (scores[0] - scores[1]) / ulp


def summarize_logits(witness):
    return witness | dict(first_candidate_lead_bf16_ulps=bf16_pair_gap(witness["pair_scores"]))


def summarize_native(out, archived):
    events = read_jsonl(out / "g0_native_logits.jsonl")
    rows = [(e["mode"], r) for e in events for r in e["rows"]
            if r["prefix_sha256"] == archived["prefix_sha256"] and r["id"].startswith("archived-")]
    require(any(row["id"] == "archived-full-prefix" for _, row in rows),
            "Native raw sampler did not expose the exact fresh-prefill prefix")
    require(all(row["prefix"] == archived["prefix"] for _, row in rows), "Candidate prefix digest mismatch")
    return [summarize_logits({"mode": mode} | row) for mode, row in rows]


def summarize_boundaries(out, cap, archived, clients, *, graph=False):
    protocol_path = out / f"g0_q{cap}_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    trace = out / f"g0_q{cap}_events.jsonl"
    events = {group: [] for group in clients}
    for event in read_jsonl(trace):
        groups = {row["id"].split(".", 2)[1] for row in event["rows"]}
        require(len(groups) == 1, "Boundary requests from distinct trials interleaved")
        events[groups.pop()].append(event)
    trials = []
    for group, response in clients.items():
        results = dict(group=group, expected_width=len(response), audit_passed=False)
        try:
            event_audit(events[group], {ri: row["output_ids"] for ri, row in response.items()}, eager=not graph)
            results["audit_passed"] = True
            scheduled = [e for e in events[group] if e["phase"] == "decode"]
            results["observed_decode_widths"] = [len(e["rows"]) for e in scheduled]
            results["graph_replays"] = sum(e["graph"] for e in scheduled)
            results["target_query_rows"] = sum(e.get("target_query_rows", len(e["allocated"])) for e in scheduled)
            results["graph_bucket_counts"] = dict(Counter(e["processed_width"] for e in scheduled if e["graph"]))
            require(scheduled, "Boundary trial ended before a decode verification")
            first = scheduled[0]
            results["observed_first_order"] = [row["id"] for row in first["rows"]]
            results["expected_first_order"] = list(response)
            results["ordered_shape"] = results["observed_first_order"] == results["expected_first_order"]
            require(first["lookup"]["kind"] == "probe", "Fresh speculative prefill did not re-establish the exact anchor")
            results["rows"] = []
            for b, row in enumerate(first["rows"]):
                rid = row["id"]
                name = rid.rpartition(".")[2]
                task = protocol["fixtures"][name]
                witness = row["witness"]
                require(row["committed"][0] == witness[0]["winner"],
                        "First target commit differs from its raw greedy winner")
                client = response[rid]
                finish = client["meta_info"]["finish_reason"]
                released = first["released"]
                allocated = first["allocated"][b * cap:(b + 1) * cap]
                record = dict(id=rid, prefix_sha256=row["prefix_sha256"], kept_nodes=row["nodes"],
                              first_committed=row["committed"], client_tokens=client["output_ids"],
                              client_finish=finish, raw_root=summarize_logits(witness[0]),
                              query_slots=allocated, retained_slots=[allocated[i] for i in row["nodes"]],
                              released_slots=[slot for slot in allocated if slot in released])
                if name == "archived":
                    require(row["prefix"] == archived["prefix"],
                            "The target rooted its numeric witness in a different prefix")
                    record["exact_archived_prefix"] = True
                if name in ("forced-stop", "natural-eos"):
                    expected = task["output"][1]
                    require(row["tokens"][1] == expected, "The probe did not contain the real stop token")
                    record["source_stop_token"] = expected
                    record["finished_correctly"] = (row["finished"] and row["nodes"] == [0]
                        and row["committed"] == [expected] and allocated[1] in released
                        and client["output_ids"] == task["output"][:2]
                        and finish == {"type": "stop", "matched": expected})
                    record["would_continue_past_stop"] = (
                        witness[0]["winner"] == expected and witness[1]["winner"] == row["tokens"][2])
                if name == "length-cap":
                    record["finished_correctly"] = (
                        row["finished"] and row["nodes"] == [0, 1] and len(client["output_ids"]) == 3
                        and finish["type"] == "length")
                results["rows"].append(record)
        except (ValueError, KeyError, IndexError) as exc:
            results["failure"] = str(exc)
        trials.append(results)
    return dict(cap=cap, trials=trials, event_sha256=file_digest(trace),
                protocol_sha256=file_digest(protocol_path))


def compare_eager_files(graph_clients, eager_file):
    eager = json.loads(eager_file.read_text())
    comparisons = []
    for group, expected in eager.items():
        candidates = graph_clients[group]
        for rid, baseline in expected.items():
            observed = candidates[rid]
            a, b = baseline["output_ids"], observed["output_ids"]
            if a != b:
                step = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                comparisons.append(dict(id=rid, first_difference=step, eager=a, graph=b))
    return dict(compared_requests=sum(len(v) for v in eager.values()), divergences=comparisons,
                eager_client_sha256=file_digest(eager_file))


def launch_replay(args, out, inputs, archived):
    from phase2.oracle_packed_audit import compare, source_receipt

    graph = bool(args.graph_from)
    source = args.graph_from or args.packed_baseline
    summary_file = source / "g0_summary.json"
    native_file = source / "g0_native_fixtures.json"
    native = json.loads(native_file.read_text())
    eager = json.loads(summary_file.read_text())
    require(eager["observed_trial_contracts_passed"] and
            eager["archived_prefix_sha256"] == archived["prefix_sha256"],
            "Boundary replay depends on the exact qualified eager fixture")
    require(native["natural"] is not None, "The eager run must include its observed natural EOS")
    ident = dict(eager_summary_sha256=file_digest(summary_file), eos_fixture_sha256=file_digest(native_file),
                 archived_prefix_sha256=archived["prefix_sha256"], graph=graph,
                 capture_widths=[1, 2, 4, 8, 16] if graph else None,
                 tested_live_widths=[1, 2, 3, 4] if graph else [1, 4])
    if args.packed_commit:
        ident["packed_baseline"] = source_receipt(args.packed_baseline, graph=graph)
    kind = "packed_graph" if args.packed_commit and graph else "packed" if args.packed_commit else "graph"
    save_json(out / f"g0_{kind}_source.json", ident)
    if args.prepare_only:
        for cap in args.caps:
            probe_protocol(out, cap, archived, native, graph=graph)
        print("Verified exact-prefix replay placement, source receipt and EOS fixture", flush=True)
        return
    results = []
    target = out / f"g0_{kind}_summary.json"
    for cap in args.caps:
        clients = spec_experiment(out, inputs, cap, archived, native, graph=graph, packed_commit=args.packed_commit)
        validation = summarize_boundaries(out, cap, archived, clients, graph=graph)
        if graph:
            validation["eager_pair"] = compare_eager_files(clients, source / f"g0_q{cap}_client.json")
        if args.packed_commit:
            validation["packed_comparison"] = compare(cap, args.packed_baseline, out, clients)
        results.append(validation)
        save_json(target, dict(source=ident, capabilities=results))
        print(f"Q{cap} {kind} boundary trials completed", flush=True)

    def passed_cell(case):
        trials = case["trials"]
        audited = all(t["audit_passed"] and t.get("ordered_shape", False) and "failure" not in t
                      and all(row.get("finished_correctly", True) for row in t.get("rows", [])) for t in trials)
        if graph:
            used_graph = all(t.get("graph_replays") == len(t.get("observed_decode_widths", [])) for t in trials)
            padded_replayed = any(t["group"] == "padded" and t.get("observed_decode_widths", [0])[0] == 3
                                  and t.get("graph_bucket_counts", {}).get(4, 0) for t in trials)
            audited &= used_graph and padded_replayed and not case["eager_pair"]["divergences"]
        if args.packed_commit:
            paired = case["packed_comparison"]
            audited &= not paired["mismatches"] and not paired["candidate_counter_differences"]
        return bool(audited)

    passed = all(passed_cell(case) for case in results)
    save_json(target, dict(source=ident, capabilities=results, **{f"{kind}_boundary_contracts_passed": passed}))
    require(passed, f"A {kind} boundary or exact paired comparison failed; inspect {target.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-from", type=Path)
    parser.add_argument("--packed-commit", action="store_true")
    parser.add_argument("--packed-baseline", type=Path)
    parser.add_argument("--caps", type=int, nargs="+", choices=(8, 16), default=(8, 16))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.packed_commit != bool(args.packed_baseline):
        parser.error("Packed commit requires an independently executed baseline in the same graph mode")
    if args.prepare_only and not (args.graph_from or args.packed_baseline):
        parser.error("Preparing probe files without a GPU requires the prior eager run")
    out = Path(os.environ["ROM_NEXT_RUN"])
    inputs = json.loads(engine.INPUTS.read_text())["prompts"]
    archived = archived_case(inputs)
    if args.graph_from or args.packed_baseline:
        launch_replay(args, out, inputs, archived)
        return
    native = native_fixtures(out, inputs, archived)
    save_json(out / "g0_native_fixtures.json", native)
    native_observations = summarize_native(out, archived)

    summary = dict(archived_problem=PROBLEM, archived_source_sha256=file_digest(ARCHIVED),
                   archived_prefix_sha256=archived["prefix_sha256"], pair_ids=PAIR,
                   archived_families=[case["family"] for case in archived["cases"]],
                   archived_hf_reference=archived["cases"][0]["references"],
                   native_eager_raw=native_observations,
                   native_raw_sha256=file_digest(out / "g0_native_logits.jsonl"),
                   native_exact_decode_reached=any(row["mode"] == "DECODE" for row in native_observations),
                   original_native_decode_reached=any(row["id"] == "archived-original" and row["mode"] == "DECODE"
                                                      for row in native_observations),
                   natural_eos_found=native["natural"] is not None,
                   input_sha256=file_digest(engine.INPUTS),
                   target_generation_config_sha256=file_digest(engine.MODEL / "generation_config.json"),
                   target_tokenizer_sha256=file_digest(engine.MODEL / "tokenizer.json"), capabilities=[],
                   scope="Pinned BF16 native and page-size-one Q8/Q16 eager ROM target verifier at one archived prefix")
    for cap in args.caps:
        clients = spec_experiment(out, inputs, cap, archived, native)
        summary["capabilities"].append(summarize_boundaries(out, cap, archived, clients))
        save_json(out / "g0_summary.json", summary)
        print(f"Q{cap} archived-prefix and stopping-boundary probes completed", flush=True)

    complete = True
    for cell in summary["capabilities"]:
        for trial in cell["trials"]:
            complete &= trial["audit_passed"] and trial.get("ordered_shape", False) and "failure" not in trial
            complete &= all(row.get("finished_correctly", True) for row in trial.get("rows", []))
    summary["observed_trial_contracts_passed"] = bool(complete)
    save_json(out / "g0_summary.json", summary)
    require(complete, "A G0 numeric or stopping-boundary trial failed; inspect g0_summary.json")


if __name__ == "__main__":
    main()

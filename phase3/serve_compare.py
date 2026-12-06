"""Run and compare Phase III SGLang arms on identical open-loop arrivals."""

import asyncio
import json
import os
import re
import subprocess
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from phase3.openloop import PHASE2_FIXED_SHA256, PHASE2_NATURAL_SHA256, VERSION

CORE_ARMS = ("native", "rom", "dflash", "eagle3", "dspark", "v2")
V4_ROM_ARMS = ("c2", "v4_c2", "v4_c2_adapt", "pod_eagle")
V4_DSPARK_ARMS = ("dspark_head", "dspark_context", "dspark_shortlist", "dspark_recent", "pod_dspark")
ARMS = (*CORE_ARMS, "rom_ft", "v3", "eagle3_official", "eagle3_projected", *V4_ROM_ARMS, *V4_DSPARK_ARMS)
V4_CORE_ARMS = ("native","rom","rom_ft","dflash","eagle3","dspark","v3","c2")
V3_CORE_ARMS = ("native","rom","rom_ft","dflash","eagle3","dspark","v3")
FIXED_TRACE = Path("results/raw/E2-Q8-native-capacity-eager-001/paired_traces.json")
OVERLAY = Path("external/sglang-v0.5.12-dspark")
RESULT = "openloop_results.json"
SLO = (1.0, 0.080)
LATENCY = ("ttft_s", "tpot_s", "stream_gap_s", "itl_s", "e2e_s")
COUNTS = ("offered", "completed", "failures", "natural_stops", "cap_finishes", "timed_out",
          "verification_row_passes", "delivered_output_tokens", "nominal_target_query_rows")
ENDPOINTS = ("raw_tokens_s", "completed_req_s", "slo_tokens_s", "slo_req_s",
             "slo_token_fraction", "slo_request_fraction", "realized_u", "accepted_per_verify", "nominal_tau",
             "completion_fraction", "gpu_hours_per_million_slo_tokens")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_contract(path, fixed, *, mixed=False):
    from benchmarks.paired_rom import file_digest

    digest = file_digest(path)
    if mixed:
        from phase4.mixed_panel import load

        return load(path),digest
    data = read_json(path)
    from phase5 import recent_natural_panel
    from phase5.quality import VERSION as V4_QUALITY

    if not fixed and data.get("version") == recent_natural_panel.VERSION:
        return recent_natural_panel.load(path), digest
    if not fixed and data.get("version")==V4_QUALITY:
        from phase5.quality import load
        return load(path),digest
    if fixed:
        if digest != PHASE2_FIXED_SHA256 or len(data["traces"]) != 9:
            raise ValueError("Fixed replay requires the nine exact original Phase II arrival traces")
        for trace in data["traces"]:
            trace["seed"] = int(trace["trace"].split("-", 1)[0])
    elif (not data["obey_eos"] or (data["ttft_slo_s"], data["tpot_slo_s"]) != SLO
          or (data["version"] != VERSION and digest != PHASE2_NATURAL_SHA256)):
        raise ValueError("Natural replay requires a sealed Phase II or Phase III EOS workload")
    return data, digest


async def play_trace(port, requests, fixed):
    from benchmarks import next_sglang_load as traffic

    from phase2 import natural_service

    if not fixed:
        return await natural_service.play(port, requests)
    rows = await traffic.serve_requests(port, requests)
    for row, request in zip(rows, requests, strict=True):
        row.update(cap=request["output_length"], input_length=len(request["input_ids"]),
                   failure=None, http_accepted=True, finish_reason={"type": "length"})
    return rows


def summarize(rows, query_width=None):
    from phase2.natural_service import summarize as phase2_summary

    point = phase2_summary(rows)
    delivered = point["delivered_output_tokens"]
    qualified = sum(len(row["output_ids"]) for row in rows if row["slo"])
    point["slo_token_fraction"] = qualified / delivered if delivered else None
    point["completion_fraction"]=point["completed"]/point["offered"]
    point["gpu_hours_per_million_slo_tokens"]=1_000_000/(3600*point["slo_tokens_s"]) if point["slo_tokens_s"] else None
    from numpy import quantile

    intervals=[]
    for row in rows:
        if row["failure"] is not None:
            continue
        previous_time=None
        previous_count=0
        for when,count in row["output_events"]:
            if previous_time is not None:
                intervals.append(when-previous_time)
            intervals.extend([0.]*(count-previous_count-1))
            previous_time,previous_count=when,count
    point["itl_s"]={f"p{p}":float(quantile(intervals,p/100)) if intervals else None for p in (50,95,99)}
    verified = point["verification_row_passes"]
    # Physical per-request verifier width including within-tree dummy slots.
    # This deliberately excludes inter-request graph padding and prefill rows.
    point["nominal_target_query_rows"] = int(query_width) * verified if query_width else 0
    if verified:
        accepted = sum(int(row["engine_spec"].get("spec_num_correct_drafts",
                                                   row["engine_spec"].get("spec_accepted_drafts", 0)))
                       for row in rows if row["failure"] is None)
        point["engine_accepted_count_pre_stop"] = accepted
        point["accepted_per_verify"] = accepted / verified
    else:
        point["accepted_per_verify"] = None
    point["nominal_tau"] = 1 + point["accepted_per_verify"] if verified else None
    return point


def selected_traces(data, fixed):
    return [trace for trace in data["traces"] if fixed or not trace.get("quality_only")]


def cli_value(command, flag, default=None):
    return command[command.index(flag) + 1] if flag in command else default


def run(args):
    from benchmarks import next_sglang_smoke as engine
    from benchmarks.paired_rom import file_digest, save_json
    from phase2.natural_service import monitor_memory
    from phase3.serving_deployment import configured, set_option
    from phase4.deployment import configure, finish_audit
    from phase5 import adaptive, dspark_deployment, eagle_official, eagle_serving, target_graph

    if (args.arm in ("v2", "rom_ft")) != bool(args.checkpoint):
        raise ValueError("Only v2 and the same-data control take a new ROM checkpoint")
    if (args.arm in ("v3","c2","v4_c2","v4_c2_adapt")) != bool(args.v3_checkpoint):
        raise ValueError("Select the verified-cache checkpoint for the requested ROM arm")
    specific={
        "pod_eagle": bool(args.phase5_eagle_student),
        "eagle3_official": bool(args.phase5_eagle_official and not args.phase5_official_eagle_head_rank),
        "eagle3_projected": bool(args.phase5_official_eagle_head_rank),
        "pod_dspark": bool(args.phase5_dspark_student),
        "dspark_head": bool(args.phase5_dspark_head_rank and not args.phase5_dspark_shortlist),
        "dspark_shortlist": bool(args.phase5_dspark_shortlist and not args.phase5_dspark_recent_vocabulary),
        "dspark_recent": args.phase5_dspark_recent_vocabulary,
        "dspark_context": bool(args.phase5_dspark_context_rank),
        "v4_c2_adapt": bool(args.phase5_policy)
    }
    if any(enabled != (args.arm==arm) for arm,enabled in specific.items()):
        raise ValueError("Select the checkpoint or scheduler matching the named hybrid arm")
    root = output_path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    plans = [(args.protocol, args.traces or FIXED_TRACE)]
    if args.also_natural:
        if args.protocol != "fixed":
            raise ValueError("Use --protocol fixed when adding a second natural workload")
        plans.append(("natural", args.also_natural))
    if args.natural_first:
        if not args.also_natural:
            raise ValueError("--natural-first changes the order of a combined run")
        plans.reverse()
    if args.also_mixed:
        if args.protocol=="mixed":
            raise ValueError("Choose one mixed panel per server")
        plans.append(("mixed",args.also_mixed))
    if (root / "server.log").exists():
        raise FileExistsError(f"Choose a new run directory at {root}")
    family=args.arm
    if args.arm in ("v2","rom_ft","v3",*V4_ROM_ARMS):
        family="rom"
    elif args.arm in V4_DSPARK_ARMS:
        family="dspark"
    elif args.arm in ("eagle3_official","eagle3_projected"):
        family="eagle3"
    port = engine.port_number()
    command, env, deployment = configured(family, port, root, checkpoint=args.checkpoint,
                                          overlay=args.overlay, force_eager=args.force_eager)
    configure(command,env,deployment,args,root)
    dspark_deployment.configure(family,command,env,deployment,args)
    eagle_serving.configure(family,command,env,deployment,args)
    eagle_official.configure(family,command,env,deployment,args)
    adaptive.configure(family,command,env,deployment,args)
    target_graph.configure(family,command,env,deployment,args)
    set_option(command,"--mem-fraction-static",f"{args.memory_fraction:.2f}")
    runtime = dict(
        overlay=str(args.overlay.resolve()),
        target=cli_value(command, "--model-path"),
        dtype=cli_value(command, "--dtype"),
        context_cap=cli_value(command, "--context-length"),
        memory_fraction=cli_value(command, "--mem-fraction-static"),
        max_running=cli_value(command, "--max-running-requests"),
        tensor_parallel=cli_value(command, "--tp-size", "1"),
        visible_devices=env.get("CUDA_VISIBLE_DEVICES"),
    )
    if (runtime["dtype"], runtime["context_cap"], runtime["memory_fraction"],
            runtime["max_running"], runtime["tensor_parallel"]) != ("bfloat16", "1024", f"{args.memory_fraction:.2f}", "16", "1"):
        raise ValueError(f"Deployment differs from the single-device Phase II contract: {runtime}")
    target_graph = "--disable-cuda-graph" not in command
    query_width = cli_value(command, "--speculative-num-draft-tokens")
    prepared = []
    for workload, trace_path in plans:
        fixed = workload == "fixed"
        data, digest = load_contract(trace_path,fixed,mixed=workload=="mixed")
        directory = root / workload if len(plans) > 1 else root
        directory.mkdir(exist_ok=True)
        if any((directory / name).exists() for name in (RESULT, "progress.json")):
            raise FileExistsError(f"Choose a new run directory or retain the completed artifact at {directory}")
        protocol = dict(arm=args.arm, workload=workload, smoke=data.get("smoke", False),
                        trace_sha256=digest, ignore_eos=fixed, ttft_slo_s=SLO[0], tpot_slo_s=SLO[1],
                        runtime=runtime, deployment=deployment, argv=command,
                        server_protocol_order=[plan[0] for plan in plans], query_width=int(query_width) if query_width else None)
        save_json(directory / "openloop_protocol.json", protocol)
        prepared.append((directory, protocol, selected_traces(data, fixed), fixed, []))
    if args.preflight:
        return

    warm_cases = read_json(engine.INPUTS)["prompts"][:16]
    if len(warm_cases) != 16:
        raise ValueError("The common warmup needs the first sixteen original development prompts")
    log = root / "server.log"
    with log.open("x", encoding="utf-8") as handle:
        proc = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready = engine.wait_ready(proc, port, 480)
            widths = (1, 2, 4, 8, 16)
            for directory, protocol, traces, fixed, output in prepared:
                protocol["ready_s"] = ready
                for width in widths:
                    warm = [dict(id=f"p3-warm-{protocol['workload']}-{width}-{i}", problem=row["id"], prompt_row=i,
                                 planned_s=0.0, input_ids=row["input_ids"], output_length=12 if fixed else 16)
                            for i, row in enumerate(warm_cases[:width])]
                    if any(row["failure"] for row in asyncio.run(play_trace(port, warm, fixed))):
                        raise RuntimeError(f"Common warmup failed at width {width}")
                protocol["warmup_widths"] = widths
                for trace in traces:
                    with monitor_memory() as memory:
                        rows = asyncio.run(play_trace(port, trace["requests"], fixed))
                    point = summarize(rows, query_width)
                    point["peak_nvml_used_bytes"] = max((entry[1] for entry in memory), default=None)
                    point["median_sm_clock_mhz"] = median(entry[2] for entry in memory) if memory else None
                    output.append(dict(trace=trace["trace"], requested_rate=trace["rate"], seed=trace["seed"],
                                       stats=point, rows=rows, memory_samples=memory))
                    save_json(directory / "progress.json", output)
                    print(f"{args.arm} {protocol['workload']} {trace['trace']} {trace['rate']:.3f} req/s, "
                          f"{point['slo_tokens_s']:.2f} SLO tokens/s, {point['failures']} failures", flush=True)
        finally:
            engine.stop_server(proc)
            finish_audit(env,root)
            usage=adaptive.finish(env,root)

    if args.phase5_policy:
        for _,_,_,_,output in prepared:
            for item in output:
                stats=item["stats"]
                rids=[row["id"] for row in item["rows"] if row["failure"] is None and int(
                      row["engine_spec"].get("spec_verify_ct",0))]
                measured=adaptive.counts(usage,rids,stats["verification_row_passes"])
                stats["nominal_target_query_rows"]=measured["physical_rows"]
                stats["actual_verifier_shape_row_passes"]=measured["shapes"]
    log_lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    decode_lines = [line for line in log_lines if "Decode batch," in line]
    graph_samples = [match[1] for line in decode_lines
                     if (match := re.search(r"cuda graph: (True|False)", line))]
    graph_observed = "True" in graph_samples
    active = [int(match[1]) for line in decode_lines if (match := engine.SETTING.search(line))]
    draft_path = root / "drafter_graph.jsonl"
    draft_replay_shapes = draft_path.read_text().count('"first_replay"') if draft_path.is_file() else None
    server_text = "\n".join(log_lines)
    dspark_markov = "vanilla BF16 Markov" in server_text if family == "dspark" else None
    dspark_draft_graph = "Observed DSPARK draft CUDA Graph replay." in server_text if family == "dspark" else None
    dspark_deployment.verify_activation(deployment, server_text)
    if args.checkpoint and not any("ROM v2 arm=" in line or "ROM v2 loaded A0-FT" in line for line in log_lines):
        raise ValueError("Missing checkpoint activation receipt")
    if args.v3_checkpoint and "ROM v3 active arm=" not in server_text:
        raise ValueError("Missing Phase IV checkpoint activation receipt")
    markers={"pod_eagle": "ROM-Spec v4 compact EAGLE active",
             "eagle3_official": "official Qwen3 EAGLE TTT7 Q/K norms active",
             "eagle3_projected": "official EAGLE POD head active",
             "pod_dspark": "ROM-Spec v4 compact DSpark active",
             "dspark_head": "ROM-Spec v4 DSpark POD loaded",
             "dspark_context": "ROM-Spec v4 DSpark POD loaded",
             "v4_c2_adapt": "ROM-Spec v4 adaptive physical verification enabled"}
    if args.arm in ("dspark_shortlist", "dspark_recent") and "phase5_dspark_shortlist" not in deployment:
        raise ValueError("Missing measured DSpark shortlist configuration")
    if args.arm in markers and markers[args.arm] not in server_text:
        raise ValueError("Missing declared Phase V deployment activation receipt")
    log_sha = file_digest(log)
    for directory, protocol, _, _, output in prepared:
        if directory != root:
            (directory / "server.log").symlink_to(Path("..") / "server.log")
        save_json(directory / RESULT, dict(protocol=protocol, traces=output, graph_samples=graph_samples,
                                          graph_observed=graph_observed, sampled_active_batch=active,
                                          draft_graph_replay_shapes=draft_replay_shapes,
                                          dspark_markov=dspark_markov, dspark_draft_graph=dspark_draft_graph,
                                          server_log_sha256=log_sha))
    if not all(item[1]["smoke"] for item in prepared):
        if target_graph and not graph_observed:
            raise ValueError("No observed target CUDA graph replay; retain the raw run for diagnosis")
        if family == "rom" and not draft_replay_shapes:
            raise ValueError("The selected Phase II ROM recipe requires actual proposer CUDA Graph replay")
        if family == "dspark" and not (dspark_markov and (dspark_draft_graph or args.force_eager)):
            raise ValueError("Official Markov or graph qualification missing in the live engine log")


def aligned_result(path, expected_arm, contract, digest, workload):
    from benchmarks.paired_rom import file_digest

    result = read_json(path)
    protocol = result["protocol"]
    if (protocol["arm"], protocol["trace_sha256"], protocol["workload"]) != (expected_arm, digest, workload):
        raise ValueError(f"Incompatible arm, workload, or arrival checksum for {path}")
    if file_digest(path.parent / "server.log") != result["server_log_sha256"]:
        raise ValueError(f"Modified server log for {path}")
    actual = {row["trace"]: row for row in result["traces"]}
    if len(actual) != len(result["traces"]) or actual.keys() != {row["trace"] for row in contract}:
        raise ValueError(f"Incomplete or repeated trace in {path}")
    for trace in contract:
        record = actual[trace["trace"]]
        if (record["requested_rate"], record["seed"]) != (trace["rate"], trace["seed"]):
            raise ValueError(f"Unpaired trace metadata in {path}")
        arrivals = {row["id"]: row for row in trace["requests"]}
        measured = {row["id"]: row for row in record["rows"]}
        if len(measured) != len(record["rows"]) or arrivals.keys() != measured.keys():
            raise ValueError(f"Unpaired request IDs in {path}")
        for request_id, original in arrivals.items():
            row = measured[request_id]
            if ((row["problem"], row["prompt_row"], row["planned_s"], row["cap"], row["input_length"])
                    != (original["problem"], original["prompt_row"], original["planned_s"],
                        original["output_length"], len(original["input_ids"]))):
                raise ValueError(f"Request contract changed for {request_id} in {path}")
    return actual, dict(path=str(path), runtime=protocol["runtime"], deployment=protocol["deployment"],
                        graph_observed=result["graph_observed"], graph_enabled="--disable-cuda-graph" not in protocol["argv"],
                        graph_replays=result["graph_samples"].count("True"),
                        draft_graph_replay_shapes=result["draft_graph_replay_shapes"],
                        dspark_markov=result["dspark_markov"], dspark_draft_graph=result["dspark_draft_graph"],
                        sampled_active_batch=result["sampled_active_batch"], result_sha256=file_digest(path))


def endpoints(stats):
    values = {name: stats.get(name) for name in ENDPOINTS}
    for name in LATENCY:
        columns=stats.get(name,{})
        values.update({f"{name}_{p}": columns.get(p) for p in ("p50","p95","p99")})
    return values


def paired_effect(values, seed):
    from phase2.variants_report import bootstrap

    defined = [value for value in values if value is not None]
    return dict(by_trace=values, estimate=median(defined) if defined else None, defined=len(defined),
                ci95=bootstrap(defined, seed) if len(defined) == len(values) else None)


def pair_cells(candidate, control, keys):
    from phase2.serving_holdout_report import alignment

    left = [endpoints(candidate[key]["stats"]) for key in keys]
    right = [endpoints(control[key]["stats"]) for key in keys]
    effects = {}
    for i, field in enumerate(left[0]):
        pairs = list(zip((row[field] for row in left), (row[field] for row in right), strict=True))
        deltas = [a - b if a is not None and b is not None else None for a, b in pairs]
        entry = dict(delta=paired_effect(deltas, 193219 + i))
        if field in ("raw_tokens_s", "slo_tokens_s", "completed_req_s"):
            ratios = [a / b if a is not None and b is not None and b > 0 else None for a, b in pairs]
            entry["ratio"] = paired_effect(ratios, 193293 + i)
        effects[field] = entry
    return dict(trace_ids=keys, effects=effects, alignment=[alignment(candidate[key], control[key]) for key in keys])


def report(args):
    from benchmarks.paired_rom import save_json
    from phase2.variants_report import strongest_bootstrap

    data,digest=load_contract(args.traces,args.protocol=="fixed",mixed=args.protocol=="mixed")
    traces = selected_traces(data, args.protocol == "fixed")
    results, receipts = {}, {}
    for spec in args.runs:
        arm, location = spec.split("=", 1)
        path = Path(location)
        if path.is_dir():
            path /= RESULT
        if arm not in ARMS or arm in results:
            raise ValueError(f"Unrecognized or repeated arm: {arm}")
        results[arm], receipts[arm] = aligned_result(path, arm, traces, digest, args.protocol)
    candidate = args.candidate or ("v2" if "v2" in results else "native")
    if len(results) < 2 or candidate not in results:
        raise ValueError("Choose a measured candidate and at least one measured comparison arm")
    from phase5 import recent_natural_panel
    recent_confirmation = candidate == "dspark_recent" and data.get("version") == recent_natural_panel.VERSION
    if recent_confirmation:
        from phase5.comparative_evidence import goodput_attribution

        required = recent_natural_panel.CONTROLS
        recent_natural_panel.verify_dspark_pair(receipts)
    elif candidate in (*V4_ROM_ARMS,*V4_DSPARK_ARMS,"eagle3_projected"):
        required=V4_CORE_ARMS
    else:
        required=V3_CORE_ARMS if candidate=="v3" else CORE_ARMS
    if not args.partial and not set(required) <= results.keys():
        raise ValueError(f"Full comparison requires: {required}")
    runtimes = {json.dumps(receipt["runtime"], sort_keys=True) for receipt in receipts.values()}
    if len(runtimes) != 1:
        raise ValueError("Servers used different target, GPU allocation, precision, or overlay contracts")
    diagnostic = args.partial or data.get("smoke", False)
    if not diagnostic:
        for arm, receipt in receipts.items():
            if arm in ("rom","v2","rom_ft","v3",*V4_ROM_ARMS):
                valid = bool(receipt["draft_graph_replay_shapes"]) and (
                    not receipt["graph_enabled"] or receipt["graph_observed"])
            else:
                valid = receipt["graph_enabled"] and receipt["graph_observed"]
                if arm in ("dspark",*V4_DSPARK_ARMS):
                    valid = valid and receipt["dspark_markov"] and receipt["dspark_draft_graph"]
            if not valid:
                raise ValueError(f"Selected execution graph was not activated for {arm}")

    rates = []
    controls = [arm for arm in ARMS if arm in results and arm != candidate]
    for rate in sorted({trace["rate"] for trace in traces}):
        keys = [trace["trace"] for trace in traces if trace["rate"] == rate]
        arms = {}
        for arm, records in results.items():
            points = [records[key]["stats"] for key in keys]
            values = [endpoints(point) for point in points]
            center = {metric: median(present) if (present := [row[metric] for row in values if row[metric] is not None])
                      else None for metric in values[0]}
            totals = {name: sum(point[name] for point in points) for name in COUNTS}
            peak = max((point["peak_nvml_used_bytes"] or 0 for point in points), default=0)
            arms[arm] = dict(median=center, totals=totals, peak_nvml_used_bytes=peak or None, by_trace=points)
        strongest = max(controls, key=lambda arm: arms[arm]["median"]["slo_tokens_s"])
        paired = {arm: pair_cells(results[candidate], results[arm], keys) for arm in controls}
        goodput = {arm: [results[arm][key]["stats"]["slo_tokens_s"] for key in keys] for arm in results}
        cell = dict(rate=rate, trace_ids=keys, arms=arms, paired=paired, strongest_control=strongest,
                    strongest_goodput_ratio_ci95=strongest_bootstrap(
                        goodput[candidate], [goodput[arm] for arm in controls], 193327))
        if recent_confirmation:
            cell["common_work_attribution"] = {
                arm: goodput_attribution(results[candidate], results[arm], keys)
                for arm in dict.fromkeys(("dspark", "dspark_shortlist", strongest))
            }
        rates.append(cell)
    out = output_path(args.output)
    extra = {}
    if recent_confirmation:
        log = (Path(receipts[candidate]["path"]).parent / "server.log").read_text(encoding="utf-8")
        witnessed = set(re.findall(r"Observed DSpark recent verified vocabulary on request (\S+)", log))
        measured = {row["id"] for trace in results[candidate].values() for row in trace["rows"]}
        extra["measured_recent_vocabulary_activation"] = sorted(witnessed.intersection(measured))
    save_json(out / "openloop_comparison.json", dict(
        workload=args.protocol, arrival_sha256=digest, candidate=candidate, diagnostic=diagnostic,
        bootstrap_unit="Whole matched trace within offered rate", latency_statistic="Median of trace percentiles",
        ttft_slo_s=SLO[0], tpot_slo_s=SLO[1], rates=rates, receipts=receipts,
        itl_scope="Client timestamps, with zero intervals between same-frame tokens and one interval across frames.",
        **extra,
    ))
    for rate in rates:
        for arm, record in rate["arms"].items():
            point = record["median"]
            print(f"{rate['rate']:.3f} req/s {arm:>6}: {point['raw_tokens_s']:.2f} tokens/s, "
                  f"{point['slo_tokens_s']:.2f} SLO tokens/s", flush=True)


def output_path(path):
    if path is None and "ROM_NEXT_RUN" not in os.environ:
        raise ValueError("Set ROM_NEXT_RUN or pass --output")
    return (Path(os.environ["ROM_NEXT_RUN"]) if path is None else path).resolve()


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    from phase4.deployment import add_flags
    from phase5 import adaptive, dspark_deployment, eagle_official, eagle_serving, target_graph

    serve = sub.add_parser("run", help="Run one pinned SGLang arm")
    add_flags(serve)
    for module in (adaptive,dspark_deployment,eagle_official,eagle_serving,target_graph):
        module.add_flags(serve)
    serve.add_argument("arm", choices=ARMS)
    serve.add_argument("--checkpoint", type=Path)
    serve.add_argument("--overlay", type=Path, default=OVERLAY)
    serve.add_argument("--force-eager", action="store_true")
    serve.add_argument("--memory-fraction",type=float,default=.60,
                       help="Use the same experiment-wide static memory budget across all compared arms")
    serve.add_argument("--also-natural", type=Path, help="Reuse the same server for a second pinned natural arrival workload")
    serve.add_argument("--also-mixed",type=Path,help="Measure the sealed Phase IV mixed natural arrivals on the same server")
    serve.add_argument("--natural-first", action="store_true", help="Counterbalance protocol order between arms")
    serve.add_argument("--preflight", action="store_true")
    compare = sub.add_parser("report", help="Compare completed results using paired trace resampling")
    compare.add_argument("runs", nargs="+", help="arm=run directory or arm=result file")
    compare.add_argument("--candidate", choices=ARMS)
    compare.add_argument("--partial", action="store_true", help="Allow a diagnostic subset of arms")
    for command in (serve, compare):
        command.add_argument("--protocol", choices=("fixed", "natural", "mixed"), required=True)
        command.add_argument("--traces", type=Path)
        command.add_argument("--output", type=Path, help="Output directory, defaults to ROM_NEXT_RUN")
    args = parser.parse_args()
    if args.traces is None:
        if args.protocol in ("natural","mixed"):
            parser.error("Natural replay requires --traces")
        args.traces = FIXED_TRACE
    if args.command == "run":
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    main()

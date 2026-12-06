"""Same-shape real SGLang generation with fixed output and optional input lengths."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.long_horizon_service import measure
from phase2.natural_service import monitor_memory
from phase3.serving_deployment import FAMILIES, configured, set_option
from phase4.deployment import add_flags, configure, finish_audit
from phase5 import adaptive, dspark_deployment, eagle_official, eagle_serving, target_graph


def panel(source, start, count, width, generated, repetition):
    order = list(range(start, start + count))
    pivot = (repetition * 5) % count
    order = order[pivot:] + order[:pivot]
    for begin in range(0, count, width):
        yield [
            dict(id=f"p3-h{generated}-b{width}-r{repetition}-p{i}", problem=source[i]["id"],
                 prompt_row=i, input_ids=source[i]["input_ids"], planned_s=0.,
                 output_length=generated)
            for i in order[begin:begin + width]
        ]


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("family", choices=FAMILIES)
    options.add_argument("--checkpoint", type=Path)
    options.add_argument("--zero-correction", action="store_true")
    options.add_argument("--widths", type=int, nargs="+", default=(1, 4, 16))
    options.add_argument("--horizons", type=int, nargs="+", default=(128, 1024))
    options.add_argument("--workload", type=Path, default=engine.INPUTS,
                         help="Pinned prompt source, or a Phase III sealed arrival manifest")
    options.add_argument("--prompt-start", type=int, default=0)
    options.add_argument("--prompt-count", type=int, default=16)
    options.add_argument("--repetitions", type=int, default=1)
    options.add_argument("--port", type=int)
    options.add_argument("--memory-fraction",type=float,default=.60)
    options.add_argument("--context-sizes",type=int,nargs="+")
    options.add_argument("--nvml-cap-gib",type=float)
    options.add_argument("--overlay", type=Path)
    options.add_argument("--eager", action="store_true")
    options.add_argument("--respect-eos", action="store_true", help="Allow the target to stop before the output cap")
    options.add_argument("--stage-profile", action="store_true", help="Write a separate instrumented diagnostic")
    add_flags(options)
    dspark_deployment.add_flags(options)
    eagle_serving.add_flags(options)
    eagle_official.add_flags(options)
    adaptive.add_flags(options)
    target_graph.add_flags(options)
    args = options.parse_args()
    if args.v3_checkpoint and (args.family != "rom" or args.checkpoint):
        options.error("Phase IV extends the original ROM without a competing Phase III checkpoint")
    if args.checkpoint and args.family != "rom":
        options.error("The context checkpoint belongs to the original ROM")
    if args.zero_correction and not args.checkpoint:
        options.error("Zero correction requires a contextual checkpoint")
    if (args.prompt_count < 1 or args.prompt_start < 0 or args.repetitions < 1 or
            set(args.widths) - {1, 4, 16} or any(args.prompt_count % width for width in args.widths) or
            min(args.horizons) < 8):
        options.error("Use complete supported batches, positive repetitions and at least eight output tokens")

    out = Path(os.environ["ROM_NEXT_RUN"])
    port = args.port or engine.port_number()
    argv, env, receipt = configured(args.family, port, out, checkpoint=args.checkpoint,
                                    zero=args.zero_correction, overlay=args.overlay, force_eager=args.eager)
    if not 0<args.memory_fraction<1 or (args.nvml_cap_gib is not None and args.nvml_cap_gib<=0):
        options.error("Memory qualification needs an explicit positive single-device budget")
    set_option(argv,"--mem-fraction-static",f"{args.memory_fraction:.2f}")
    configure(argv,env,receipt,args,out)
    dspark_deployment.configure(args.family,argv,env,receipt,args)
    eagle_serving.configure(args.family,argv,env,receipt,args)
    eagle_official.configure(args.family,argv,env,receipt,args)
    adaptive.configure(args.family,argv,env,receipt,args)
    target_graph.configure(args.family,argv,env,receipt,args)
    if args.stage_profile:
        from phase5 import stage_profile

        stage_profile.configure(argv,env,out)
        receipt["instrumented_stage_profile"] = True
    workload = json.loads(args.workload.read_text())
    from phase4.context_panel import VERSION as V3_CONTEXT, load as load_context
    from phase4.dev_panel import VERSION as V3_DEV, load as load_dev
    from phase5.context_panel import VERSION as V4_CONTEXT, exact_answer, load as load_far_context
    from phase5.fixed_panel import VERSION as V4_FIXED, load as load_fixed
    from phase5.long_output_panel import VERSION as V4_LONG, load as load_true_long
    from phase5.scaling_panel import VERSION as V4_SCALING, load as load_scaling
    from phase5.shortlist_panel import VERSION as V4_SHORTLIST_TAIL, load as load_shortlist_tail

    workload_role="frozen-reference"
    limit=2048
    contexts=None
    answers=None
    if args.workload == engine.INPUTS:
        prompts = workload["prompts"]
    elif workload.get("version")==V3_DEV:
        prompts = load_dev(args.workload)
        workload_role="development"
    elif workload.get("version")==V4_FIXED:
        prompts=load_fixed(args.workload)
        workload_role="independent-fixed-confirmation"
    elif workload.get("version") == V4_LONG:
        if not args.respect_eos:
            options.error("The Native long-output confirmation uses natural EOS")
        true_long = load_true_long(args.workload)
        prompts, limit = true_long["selection"], true_long["context_limit"]
        workload_role = "independent-native-long-confirmation"
    elif workload.get("version")==V4_SCALING:
        prompts=load_scaling(args.workload)
        workload_role="development-scaling"
    elif workload.get("version")==V4_SHORTLIST_TAIL:
        prompts=load_shortlist_tail(args.workload)
        workload_role="development-shortlist-tail"
    elif workload.get("version") in {V3_CONTEXT,V4_CONTEXT}:
        real_dependency=workload["version"]==V4_CONTEXT
        workload=(load_far_context if real_dependency else load_context)(args.workload)
        if real_dependency:
            from transformers import AutoTokenizer
            from phase4.corpus import TARGET
            tokenizer=AutoTokenizer.from_pretrained(TARGET,local_files_only=True)
            answers={r["id"]:r["answer"] for r in workload["selection"]}
        contexts={n:[dict(id=row["id"],input_ids=row["contexts"][str(n)]) for row in workload["selection"]]
                  for n in workload["lengths"]}
        prompts=next(iter(contexts.values()))
        limit=workload["context_limit"]
        workload_role=workload["split"]+"-source-dependency" if real_dependency else "controlled-context"
    else:
        from phase3.openloop import VERSION

        if workload["version"] != VERSION or workload["smoke"]:
            options.error("A custom horizon panel must be drawn from the independently sealed Phase III prompts")
        prompts = workload["selection"]
    if args.context_sizes:
        if not contexts or len(args.context_sizes)!=len(set(args.context_sizes)) or not set(args.context_sizes)<=contexts.keys():
            options.error("Only the sealed input context lengths may be explicitly selected")
        contexts={n:contexts[n] for n in args.context_sizes}
    selected = prompts[args.prompt_start:args.prompt_start + args.prompt_count]
    if args.prompt_start + args.prompt_count > len(prompts):
        options.error("The requested panel exceeds the frozen set of serving tokenizations")
    longest=max(contexts) if contexts else max(len(row["input_ids"]) for row in selected)
    if longest + max(args.horizons) > limit:
        options.error(f"Requested prompt plus output exceeds the panel's {limit:,}-token context")
    argv[argv.index("--context-length") + 1] = str(limit)
    cap = int(argv[argv.index("--speculative-num-draft-tokens") + 1]) if "--speculative-num-draft-tokens" in argv else None
    receipt.update(family=args.family, argv=argv, context_limit=limit, cap=cap,
                   widths=args.widths, horizons=args.horizons,
                   prompt_count=args.prompt_count, prompt_start=args.prompt_start,
                   repetitions=args.repetitions, inputs_sha256=file_digest(args.workload),
                   nvml_cap_gib=args.nvml_cap_gib,
                   workload_role=workload_role,
                   unique_prompt_ids=[row["id"] for row in selected],
                   scope="Exact fixed token budget with EOS ignored. Each atomic group includes prefill through drain.")
    if args.respect_eos:
        receipt.update(respect_eos=True,
                       scope="Natural EOS up to the output cap. Each atomic group includes prefill through drain.")
    if contexts:
        receipt["input_context_lengths"]=list(contexts)
    protocol = out / "horizon_protocol.json"
    save_json(protocol, receipt)
    log = out / "server.log"
    results = []
    with log.open("w") as output:
        server = subprocess.Popen(argv, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            receipt["ready_seconds"] = engine.wait_ready(server, port, 480)
            warm_widths=(1,2,4,8,16)
            receipt["warmup_widths"]=warm_widths
            for width in warm_widths:
                # Use the standard preselected panel, not the measured width or future labels.
                warm_prompts=prompts[:width] if len(prompts)>=width else (prompts*width)[:width]
                inputs = next(panel(warm_prompts, 0, width, width, 12, 0))
                for request in inputs:
                    request["id"] += "-warm"
                measure(port, inputs)
            if contexts:
                receipt["warmup_input_context_lengths"]=list(contexts)
                for context,panel_prompts in contexts.items():
                    warm=next(panel(panel_prompts,0,1,1,12,0))
                    warm[0]["id"]+=f"-warm-context{context}"
                    measure(port,warm)
            for context, panel_prompts in (contexts or {None:prompts}).items():
                for repeat in range(args.repetitions):
                    horizons=args.horizons[repeat % len(args.horizons):] + args.horizons[:repeat % len(args.horizons)]
                    for width in args.widths:
                        for horizon in horizons:
                            groups=panel(panel_prompts, args.prompt_start, args.prompt_count, width, horizon, repeat)
                            for group, inputs in enumerate(groups):
                                if context:
                                    for row in inputs:
                                        row["id"]+=f"-ctx{context}"
                                with monitor_memory() as samples:
                                    result=measure(port, inputs, ignore_eos=not args.respect_eos)
                                result.update(width=width, horizon=horizon, repetition=repeat, group=group,
                                              peak_nvml_bytes=max((row[1] for row in samples), default=None),
                                              nominal_target_query_rows=result["verification_row_passes"] * cap
                                              if cap is not None else None)
                                if context:
                                    if any(row["meta_info"]["prompt_tokens"] != context for row in result["rows"]):
                                        raise ValueError("Actual input length differs from the controlled context")
                                    result["controlled_context"]=context
                                    if answers is not None:
                                        decoded=tokenizer.batch_decode([r["output_ids"] for r in result["rows"]],
                                                                        skip_special_tokens=True)
                                        result["reference_exact_match"]=[exact_answer(output,answers[r["problem"]])
                                                                            for output,r in zip(decoded,inputs,strict=True)]
                                results.append(result)
                                save_json(out / "partial_horizon.json", results)
                                label=f"B{width}, {horizon} output, repeat {repeat}, group {group}"
                                if context:
                                    label+=f", {context} input"
                                print(f"{label}: {result['raw_tokens_s']:.2f} tokens/s", flush=True)
        finally:
            engine.stop_server(server)
            finish_audit(env,out)
            usage=adaptive.finish(env,out)
    if args.phase5_policy:
        for case in results:
            counts=adaptive.counts(usage,[r["meta_info"]["id"] for r in case["rows"]],
                                   case["verification_row_passes"])
            case["nominal_target_query_rows"]=counts["physical_rows"]
            case["actual_verifier_shape_row_passes"]=counts["shapes"]
    server_log = log.read_text(errors="replace")
    if args.checkpoint and not any(marker in server_log for marker in ("ROM v2 arm=", "ROM v2 loaded A0-FT")):
        raise ValueError("The target server did not load the context checkpoint")
    logs = re.findall(r"Decode batch,.*?cuda graph: (True|False)", server_log)
    if receipt["graph"] and "True" not in logs:
        raise ValueError("The selected target graph did not replay in the measured horizon")
    draft_log = out / "drafter_graph.jsonl"
    draft_hits = draft_log.read_text().count('"first_replay"') if draft_log.is_file() else 0
    if args.family == "dspark" and ("vanilla BF16 Markov" not in server_log or (
            receipt["graph"] and "Observed DSPARK draft CUDA Graph replay." not in server_log)):
        raise ValueError("The official Markov model or its requested draft graph was not active")
    dspark_deployment.verify_activation(receipt, server_log)
    if receipt.get("phase5_dspark_student") and "ROM-Spec v4 compact DSpark active" not in server_log:
        raise ValueError("The trained low-dimensional DSpark did not run")
    if receipt.get("phase5_dspark") and "ROM-Spec v4 DSpark POD loaded" not in server_log:
        raise ValueError("The selected DSpark projection did not run")
    if receipt.get("phase5_eagle_official") and "official Qwen3 EAGLE TTT7 Q/K norms active" not in server_log:
        raise ValueError("Official EAGLE Q/K normalization did not run")
    if args.phase5_official_eagle_head_rank and "official EAGLE POD head active" not in server_log:
        raise ValueError("Official EAGLE head projection was not active")
    if receipt.get("phase5_eagle_student") and "ROM-Spec v4 compact EAGLE active" not in server_log:
        raise ValueError("The trained EAGLE student did not run")
    if args.v3_checkpoint and "ROM v3 active arm=" not in server_log:
        raise ValueError("Phase IV deployment did not load the requested checkpoint")
    if args.family == "rom" and not args.v3_proposal_eager and draft_hits < 1:
        raise ValueError("No real draft graph replay")
    cap_bytes=int(args.nvml_cap_gib*(1024**3)) if args.nvml_cap_gib else None
    peak=max((case["peak_nvml_bytes"] or 0 for case in results),default=0)
    slots=re.findall(r"max_total_num_tokens=(\d+)",server_log)
    active=[int(m[1]) for line in server_log.splitlines() if "Decode batch," in line and (m:=engine.SETTING.search(line))]
    budget=dict(cap_bytes=cap_bytes,peak_measured_bytes=peak,qualified=(0<peak<=cap_bytes) if cap_bytes else None,
                server_max_cache_tokens=int(slots[-1]) if slots else None,observed_decode_active_batches=active,
                scope="Device-wide peak during measured traffic, after common server warmup.")
    filename = "instrumented_horizon_results.json" if args.stage_profile else "horizon_results.json"
    save_json(out / filename,
              dict(protocol=receipt, cases=results, memory_budget=budget,sampled_target_graph=logs,
                   draft_graph_replay_shapes=draft_hits, server_log_sha256=file_digest(log)))
    if args.stage_profile:
        stage_profile.finalize(out,receipt,results)


if __name__ == "__main__":
    main()

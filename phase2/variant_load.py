"""Run one explicitly qualified SGLang development variant on unchanged arrivals."""

import argparse
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

from benchmarks import next_sglang_load as traffic
from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.baseline_manifest import TRACE


def optional_flag(argv, flag, value):
    if flag in argv:
        argv[argv.index(flag)+1] = str(value)
    else:
        argv.extend([flag, str(value)])


def deployment_environment(mode, base, settings, out):
    """Restore only the registered native execution switches."""
    env = base.copy()
    get = settings.get
    if mode.startswith("rom"):
        if get("packed_commit"):
            env["ROM_PHASE2_PACKED_COMMIT"]="1"
        if any(get(key) for key in ("q","depth","lanes","chain","draft_graph","fused_transition",
                                    "compact_layout","device_geometry")):
            env.update(ROM_PHASE2_PLUGINS="rom_phase2_proposer",
                       ROM_PHASE2_DEPTH=str(get("depth") or 6),
                       ROM_PHASE2_LANES="1" if get("chain") else str(get("lanes") or 8),
                       ROM_PHASE2_DRAFT_GRAPH=str(int(bool(get("draft_graph")))),
                       ROM_PHASE2_FUSED_TRANSITION=str(int(bool(get("fused_transition")))),
                       ROM_PHASE2_COMPACT_LAYOUT=str(int(bool(get("compact_layout")))),
                       ROM_PHASE2_DEVICE_GEOMETRY=str(int(bool(get("device_geometry")))),
                       ROM_PHASE2_CAPTURE_LOG=str(out/"drafter_graph.jsonl"))
    if mode=="eagle3" and get("overlap"):
        env["SGLANG_ENABLE_SPEC_V2"]="1"
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(engine.MODES))
    parser.add_argument("--target-graph", action="store_true")
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--eagle-steps", type=int, choices=(2,3,4,5,6))
    parser.add_argument("--eagle-topk", type=int, choices=(1,2,4))
    parser.add_argument("--eagle-queries", type=int, choices=(3,4,5,6,7,8,12,16,24))
    parser.add_argument("--dflash-window", type=int, choices=(128,256,512))
    parser.add_argument("--q", type=int)
    parser.add_argument("--depth", type=int)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--chain", action="store_true")
    geometry.add_argument("--lanes", type=int, choices=(2,8))
    parser.add_argument("--attention-backend", choices=("triton","flashinfer"))
    parser.add_argument("--page-size", type=int, choices=(1,16))
    parser.add_argument("--chunked-prefill-size", type=int, choices=(128,256,512,1024))
    parser.add_argument("--draft-graph", action="store_true")
    parser.add_argument("--fused-transition", action="store_true")
    parser.add_argument("--packed-commit", action="store_true")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--compact-layout", action="store_true")
    layout.add_argument("--device-geometry", action="store_true")
    parser.add_argument("--seed", type=int, help="Use this one seed at each original offered rate")
    parser.add_argument("--trace", type=Path, default=TRACE)
    args = parser.parse_args()
    rom = args.mode.startswith("rom")
    if args.overlap and args.mode not in ("native","eagle3"):
        raise ValueError("Pinned runtime supports overlap here for native and EAGLE-3")
    if any((args.eagle_steps,args.eagle_topk,args.eagle_queries)) and args.mode!="eagle3":
        raise ValueError("EAGLE draft shape arguments require the official EAGLE arm")
    if args.overlap and args.eagle_topk not in (None,1):
        raise ValueError("Pinned speculative overlap only supports EAGLE top-k 1")
    if args.dflash_window is not None and args.mode!="dflash":
        raise ValueError("DFlash context window requires the official DFlash arm")
    if not rom and any((args.chain, args.draft_graph, args.compact_layout, args.fused_transition, args.depth, args.lanes, args.device_geometry, args.packed_commit)):
        raise ValueError("ROM-specific proposer settings require a ROM arm")
    if args.q is not None and (args.q not in (2,3,4,6,8,12,16,28) or not (rom or args.mode=="dflash")):
        raise ValueError("Explicit Q adjustment requires a supported speculative arm")
    if args.page_size not in (None,1) and (rom or args.attention_backend!="flashinfer"):
        raise ValueError("The page-16 control uses a native FlashInfer deployment")
    if rom and args.chunked_prefill_size:
        raise ValueError("The original ROM worker requires complete prefills")
    if args.depth is not None and args.depth not in (1,2,3,4,6):
        raise ValueError("Qwen's first depth sweep is limited to 1, 2, 3, 4 and 6")

    out = Path(os.environ["ROM_NEXT_RUN"])
    frozen = json.loads(args.trace.read_text())
    if args.seed is not None:
        chosen = [t for t in frozen["traces"] if t["trace"].split("-",1)[0]==str(args.seed)]
        if sorted(t["rate"] for t in chosen)!=sorted({t["rate"] for t in frozen["traces"]}):
            raise ValueError("The proposed seed must cover every load")
        frozen["traces"] = chosen
    frozen.update(parent_arrival_plan_sha256=file_digest(args.trace), graph=args.target_graph)
    replay = out/"arrivals.json"
    save_json(replay, frozen)
    original_command = engine.server_command
    original_environment = engine.serving_env

    def command(mode, port, **kwargs):
        argv = original_command(mode, port, **kwargs)
        if args.overlap:
            argv.remove("--disable-overlap-schedule")
        if args.attention_backend:
            optional_flag(argv,"--attention-backend",args.attention_backend)
        if args.page_size:
            optional_flag(argv,"--page-size",args.page_size)
        if args.chunked_prefill_size:
            optional_flag(argv,"--chunked-prefill-size",args.chunked_prefill_size)
        if args.q is not None:
            optional_flag(argv,"--speculative-num-draft-tokens",args.q)
        if mode=="eagle3":
            steps=args.eagle_steps or 3
            topk=args.eagle_topk or 1
            queries=args.eagle_queries or steps+1
            if topk==1 and queries!=steps+1:
                raise ValueError("EAGLE-3 single-path shapes require queries equal to steps plus one")
            for flag,value in (("--speculative-num-steps",steps),("--speculative-eagle-topk",topk),
                               ("--speculative-num-draft-tokens",queries)):
                optional_flag(argv,flag,value)
        if args.dflash_window:
            optional_flag(argv,"--speculative-draft-window-size",args.dflash_window)
        return argv

    def environment(mode):
        return deployment_environment(mode,original_environment(mode),vars(args),out)

    engine.server_command = command
    engine.serving_env = environment
    params = dict(vars(args), trace_sha256=frozen["parent_arrival_plan_sha256"], trace=str(args.trace))
    save_json(out/"variant_protocol.json", params)
    try:
        traffic.main(SimpleNamespace(mode=args.mode, capacity=False, trace=replay, graph=args.target_graph))
    finally:
        engine.server_command = original_command
        engine.serving_env = original_environment
    server=(out/"server.log").read_text(errors="replace")
    decode_hits=re.findall(r"Decode batch, .*?cuda graph: (True|False)",server)
    if args.target_graph and "True" not in decode_hits:
        raise RuntimeError("The capability log does not show a single decode graph replay")
    if args.overlap and args.mode=="eagle3" and "Spec v2 is enabled by default" not in server:
        raise RuntimeError("EAGLE-3 did not initialize the requested Spec V2 overlap worker")
    draft_log = out/"drafter_graph.jsonl"
    draft_hits = ([json.loads(line) for line in draft_log.read_text().splitlines()]
                  if draft_log.exists() else [])
    if args.draft_graph and not any(record.get("event")=="first_replay" for record in draft_hits):
        raise RuntimeError("The requested drafter graph did not record an actual replay")
    save_json(out/"variant_qualification.json",dict(config=params, sampled_decode_graph_hits=decode_hits.count("True"),
                                                   sampled_decode_lines=len(decode_hits), drafter_graph=draft_hits,
                                                   result_sha256=file_digest(out/"load_results.json")))
    graph_matches=decode_hits.count("True")
    print(f"Measured variant with {graph_matches}/{len(decode_hits)} logged target graph replays.",flush=True)


if __name__ == "__main__":
    main()

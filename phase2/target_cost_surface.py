"""Scale real decode batch sizes using the unchanged Qwen SGLang target."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_driver import completion


SHAPES=((1,120), (4,120), (16,120), (1,768), (4,768), (16,768))


def benchmark_requests(prompts, width, context, repetition):
    rows = []
    for i in range(width):
        prompt = prompts[(repetition*17+i*9)%len(prompts)]
        original = prompt["input_ids"]
        tokens = (original * (1 + context//len(original)))[:context]
        rows.append(dict(id=f"p2-surface-{width}-{context}-{repetition}-{i}", problem=prompt["id"],
                         prompt_row=prompt["row"], input_ids=tokens, planned_s=0., output_length=48))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("native","rom8","dflash","eagle3"))
    parser.add_argument("--q", type=int, choices=(2,3,4,6,8,12,16,28))
    parser.add_argument("--depth", type=int, choices=(1,2,3,4,6), default=6)
    topology = parser.add_mutually_exclusive_group()
    topology.add_argument("--chain", action="store_true")
    topology.add_argument("--lanes", type=int, choices=(2,8))
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--repetitions", type=int, default=3)
    args=parser.parse_args()
    if args.repetitions < 1:
        parser.error("At least one repetition is required")
    if args.arm != "rom8" and (args.q or args.chain or args.lanes or args.depth != 6):
        parser.error("This cost surface tests native public controls without changing their proposal shapes")

    out = Path(os.environ["ROM_NEXT_RUN"])
    prompts = json.loads(engine.INPUTS.read_text())["prompts"]
    port = engine.port_number()
    cmd = engine.server_command(args.arm, port, graph=args.graph, log_interval=30)
    env = engine.serving_env(args.arm)
    if args.q is not None or args.chain or args.lanes or args.depth != 6:
        if args.q is not None:
            cmd[cmd.index("--speculative-num-draft-tokens")+1] = str(args.q)
        env.update(ROM_PHASE2_PLUGINS="rom_phase2_proposer",
                   ROM_PHASE2_DEPTH=str(args.depth), ROM_PHASE2_LANES="1" if args.chain else str(args.lanes or 8),
                   ROM_PHASE2_COMPACT_LAYOUT="0", ROM_PHASE2_DRAFT_GRAPH="0")
    scope = "Real loopback serving with atomic batched ingress, fixed output lengths and scheduled B limit. " \
            "Repetition-expanded prompts are controlled shapes, not a language or open-loop endpoint. " \
            "Observed active widths can fall as requests finish."
    protocol = dict(arm=args.arm,q=args.q,depth=args.depth,lanes=1 if args.chain else args.lanes or 8,graph=args.graph,
                    repetitions=args.repetitions,input_sha256=file_digest(engine.INPUTS),argv=cmd,scope=scope)
    save_json(out/"surface_protocol.json",protocol)
    data=[]
    with (out/"server.log").open("w",encoding="utf-8") as log:
        proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            protocol["ready_s"]=engine.wait_ready(proc,port,480)
            for width,length in SHAPES:
                warm=[{**r,"id":"warm-"+r["id"],"output_length":6}
                      for r in benchmark_requests(prompts,width,length,0)]
                completion(port,warm)
                cell=[]
                for seed in range(args.repetitions):
                    reqs=benchmark_requests(prompts,width,length,seed)
                    result=completion(port,reqs)
                    rows=result["rows"]
                    spec=[row["meta_info"] for row in rows]
                    row_passes=sum(int(meta.get("spec_verify_ct",0)) for meta in spec)
                    accepted=sum(int(meta.get("spec_num_correct_drafts",0)) for meta in spec)
                    emitted=sum(len(row["output_ids"]) for row in rows)
                    cell.append(dict(seed=seed,requests=reqs,rows=rows,raw_tokens_s=emitted/result["duration_s"],
                                     realized_u=(emitted-len(rows))/row_passes if row_passes else None,
                                     accepted_per_row=accepted/row_passes if row_passes else None,
                                     nominal_tau=1+accepted/row_passes if row_passes else None,
                                     verification_request_passes=row_passes,client_sec=result["duration_s"]))
                score=statistics.median(t["raw_tokens_s"] for t in cell)
                print(f"{args.arm} B={width} ctx={length}: {score:.2f} output tokens/s",flush=True)
                data.append(dict(batch=width,input_length=length,runs=cell,median_raw_tokens_s=score))
                save_json(out/"surface_results.json", dict(protocol=protocol, cells=data))
        finally:
            engine.stop_server(proc)


if __name__ == "__main__":
    main()

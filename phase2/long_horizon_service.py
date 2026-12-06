"""Run controlled saturation with longer fixed outputs at a shared 2,048-token context limit."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.natural_service import deployment, monitor_memory
from phase2.oracle_driver import completion


HORIZONS=(128,512,1024)
WIDTHS=(1,4,16)
MAX_CONTEXT=2048
CONTEXT_SWEEP=(512,2048,8192)
CONTEXT_CAP=9216


def prompts_at_width(source,width,split,length):
    set_start=0 if split==0 else 32
    return [dict(id=f"phase2-horizon-{length}-{width}-{split}-{i}",problem=row["id"],
                 prompt_row=set_start+i,input_ids=row["input_ids"],planned_s=0.,
                 output_length=length)
            for i,row in enumerate(source[set_start:set_start+width])]


def measure(port, prompts, *, ignore_eos=True):
    r=completion(port,prompts,ignore_eos=ignore_eos)
    rows=r["rows"]
    generated=sum(len(x["output_ids"]) for x in rows)
    counts=[x["meta_info"] for x in rows]
    trials=sum(int(x.get("spec_verify_ct",0)) for x in counts)
    accepted=sum(int(x.get("spec_num_correct_drafts",0)) for x in counts)
    return dict(seconds=r["duration_s"],raw_tokens_s=generated/r["duration_s"],output_tokens=generated,
                verification_row_passes=trials, accepted_drafts=accepted if trials else None,
                nominal_tau=1+accepted/trials if trials else None,
                realized_u=(generated-len(rows))/trials if trials else None,
                input_and_length=prompts,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",help="Exact passed serving configuration to reuse")
    p.add_argument("--repetitions",type=int,choices=(1,2),default=2)
    p.add_argument("--context-sweep",action="store_true",help="Control input length at B1/B4, fixed 128 new tokens")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--selection",type=Path)
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    port=engine.port_number()
    argv,env,receipt=deployment(args.reference,port,out,selection=args.selection)
    server_context=CONTEXT_CAP if args.context_sweep else MAX_CONTEXT
    argv[argv.index("--context-length")+1]=str(server_context)
    incl=json.loads(engine.INPUTS.read_text())
    prompts=incl["prompts"]
    if max(len(r["input_ids"]) for r in prompts) + max(HORIZONS)>MAX_CONTEXT:
        raise ValueError("A frozen benchmark prompt does not fit the shared longer context budget")
    receipt.update(input_context_sweep=CONTEXT_SWEEP if args.context_sweep else None,
                   scope="Fixed outputs, natural EOS disabled, one atomically admitted request group at a time. "
                   "Two disjoint prompt groups from the original development panel at each shape and arm when repetitions=2. "
                   "Measurements include prompt prefill and full output drain. Context-sweep inputs repeat the same frozen "
                   "tokenized prompts to control their length.",
                   horizons=(128,) if args.context_sweep else HORIZONS,
                   ingress_widths=(1,4) if args.context_sweep else WIDTHS,
                   inputs_sha256=file_digest(engine.INPUTS),max_context=server_context,argv=argv)
    save_json(out/"long_protocol.json",receipt)
    if args.preflight:
        return
    stats=[]
    log=out/"server.log"
    with log.open("w") as handle:
        server=subprocess.Popen(argv,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            receipt["ready_s"]=engine.wait_ready(server,port,480)
            for width in (1,2,4,8,16):
                warm=[{**r,"id":f"warm-{r['id']}"} for r in prompts_at_width(prompts,width,0,12)]
                completion(port,warm)
            # Interleave horizons within each width. Rotate order for the second group.
            grid=CONTEXT_SWEEP if args.context_sweep else HORIZONS
            for width in receipt["ingress_widths"]:
                for replicate in range(args.repetitions):
                    for axis in grid[replicate:]+grid[:replicate]:
                        context=axis if args.context_sweep else None
                        length=128 if args.context_sweep else axis
                        inp=prompts_at_width(prompts,width,replicate,length)
                        if context is not None:
                            for row in inp:
                                original=row["input_ids"]
                                row["input_ids"]=(original*(1+context//len(original)))[:context]
                                row["id"]+=f"-ctx{context}"
                        with monitor_memory() as memory:
                            q=measure(port,inp)
                        q["peak_nvml_used_bytes"]=max([x[1] for x in memory],default=None)
                        stats.append(dict(width=width,horizon=length,controlled_context=context,repetition=replicate,**q))
                        save_json(out/"progress.json",stats)
                        print(f"B{width} context {context or 'original'} output {length}, repetition {replicate}: "
                              f"{q['raw_tokens_s']:.2f} tokens/s",flush=True)
        finally:
            engine.stop_server(server)
    graph=re.findall(r"Decode batch,.*?cuda graph: (True|False)",log.read_text(errors="replace"))
    if receipt["graph"] and "True" not in graph:
        raise ValueError("Measured long horizon has no log-reported target graph replay")
    save_json(out/"long_results.json",dict(protocol=receipt,cells=stats,sampled_graph=graph,log_sha256=file_digest(log)))


if __name__=="__main__":
    main()

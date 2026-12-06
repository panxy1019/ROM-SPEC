"""Record a small same-prefix sample from actual SGLang ROM verification rounds."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.long_horizon_service import measure
from phase3.context_collect import save_output
from phase3.serving_deployment import configured, set_option
from phase4.deployment import add_flags, configure
from phase4.draft import trees
from phase5.teacher_capture import OFFSETS, SOURCES, choose, load_sources


class Witness:
    def __init__(self,folder):
        self.folder=Path(folder)
        self.seen={}
        self.active=[]

    def propose(self,batch,prefix,z,anchor,widths,known,packed,shape):
        self.active=[]
        depth,lanes,cap=shape
        candidates=[]
        for i,req in enumerate(batch.reqs):
            offset=len(req.output_ids)-1
            seen=self.seen.setdefault(req.rid,set())
            hits=[j for j in OFFSETS if j not in seen and j<=offset<=j+cap]
            if not hits:
                continue
            marker=max(hits)
            seen.add(marker)
            history=[*req.origin_input_ids,*req.output_ids[:-1]]
            if len(history)!=prefix[i]:
                raise ValueError("Live cache and consumed history disagree at the requested witness")
            case=dict(i=i,id=req.rid,marker=marker,offset=offset,known_pos=prefix[i]-1,
                      prefix=history,anchor=int(anchor[i]),draft_width=widths[i],shape=shape,
                      seed=z[i].detach().cpu(),packed=packed[i].detach().cpu(),
                      key=known.key[i].detach().cpu(),value=known.value[i].detach().cpu(),
                      position=known.position[i].detach().cpu(),active_batch=len(prefix))
            plan=trees(packed[i:i+1],anchor[i:i+1],depth=depth,lanes=lanes,cap=cap)[0]
            case["tokens"],case["parents"]=plan.tokens,plan.parents
            candidates.append(case)
        self.active=candidates

    def logits(self,result):
        if not self.active:
            return
        logits=result.logits_output.next_token_logits
        for r in self.active:
            cap=r["shape"][2]
            i=r["i"]
            row=logits[i*cap:(i+1)*cap]
            values,inds=row.topk(2,dim=-1)
            r["same_pass_verifier_winners"]=row.argmax(-1).cpu()
            r["same_pass_target_top2"]=(values.cpu(),inds.cpu())

    def finish(self,before,after,accepted,cap):
        if not self.active:
            return
        selected=accepted.cpu()
        for r in self.active:
            i=r["i"]
            length=after[i]-before[i]
            r["verified_selected"]=(selected[(selected//cap)==i]%cap).tolist()
            if len(r["verified_selected"])!=length:
                raise ValueError("Packed verifier did not retain the recorded number of true observations")
            r["realized_u"]=length
            output=self.folder/f"{r['id']}-{r['marker']}.pt"
            save_output(output,r)
        self.active=[]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    add_flags(cli)
    cli.add_argument("--prompts",type=int,default=16)
    opt=cli.parse_args()
    if not opt.v3_checkpoint or opt.prompts%4:
        cli.error("Select a frozen AR3/C2 and a multiple of four prompts")
    out=Path(os.environ["ROM_NEXT_RUN"])
    pool,_=load_sources(SOURCES)
    candidates=list(choose([row for row in pool if len(row["output_ids"])>=550 and len(row["input_ids"])<=800],
                           "dev",opt.prompts,"phase5-online-prefix"))
    if len(candidates)!=opt.prompts:
        raise ValueError("Insufficient independent long development tasks")
    port=engine.port_number()
    deploy=Path("external/sglang-v0.5.12-dspark")
    argv,env,receipt=configured("rom",port,out,overlay=deploy)
    configure(argv,env,receipt,opt,out)
    set_option(argv,"--context-length",2048)
    generated=[]
    archive=out/"witness"
    archive.mkdir()
    with TemporaryDirectory(dir="/tmp",prefix="p5-rom-prefix-") as stage:
        env["ROM_P5_WITNESS_DIR"]=stage
        with (out/"server.log").open("x") as log:
            server=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                engine.wait_ready(server,port,480)
                for i in range(0,len(candidates),4):
                    inputs=[dict(id=f"p5w-{i+j}",problem=r["id"],input_ids=r["input_ids"],planned_s=0.,
                                 output_length=1056)
                            for j,r in enumerate(candidates[i:i+4])]
                    result=measure(port,inputs)
                    generated.append(result)
                    print(f"Captured requests {i+1} to {i+4}.",flush=True)
            finally:
                engine.stop_server(server)
        from shutil import copyfile
        witnesses=sorted(Path(stage).glob("p5w-*.pt"))
        for path in witnesses:
            copyfile(path,archive/path.name)
    if len(witnesses)<4*opt.prompts:
        raise ValueError("The actual long decode did not supply four or more anchors per prompt on average")
    save_json(out/"prefix_live.json",dict(deployment=receipt,runs=generated,
                  captures={p.name:file_digest(p) for p in archive.iterdir()},
                  scope="Actual unmodified Q6 target generation, instrumented for correctness only. "
                        "Each reached offset is the first live round in a short legal neighborhood."))


if __name__=="__main__":
    main()

"""Choose an official DSpark shortlist without tuning on the confirmation trajectories."""

import argparse
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import save_output
from phase5.fit_student import VOCAB
from phase5.teacher_capture import ROOT, accepted


SIZES=(8192,16384,32768,65536)
PILOT=ROOT/"P5-R1-dspark-teacher-head-001"
EARLY=ROOT/"P5-R2-D20-early-dspark-001"


def train_order(archive):
    points=torch.zeros(VOCAB,dtype=torch.float64)
    for row in archive:
        p=row["draft_forced"]
        valid=row["valid"]
        tok=p["ids"][valid].long()
        prob=(p["logits"][valid].float()-p["normalizer"][valid,None]).exp().double()
        points.scatter_add_(0,tok.flatten(),prob.flatten())
        words=row["truth"][valid].long()
        points.scatter_add_(0,words,torch.ones_like(words,dtype=points.dtype)*.45)
        free=row["draft_proposal"][valid].long()
        points.scatter_add_(0,free,torch.ones_like(free,dtype=points.dtype)*.50)
    points[151643:]+=points.max()+1
    return torch.argsort(points,descending=True,stable=True)


def measure(order,records):
    truth=torch.cat([r["truth"] for r in records]).long()
    valid=torch.cat([r["valid"] for r in records])
    teacher=accepted(torch.cat([r["draft_proposal"] for r in records]).long(),truth,valid)
    candidates=torch.cat([r["draft_forced"]["ids"] for r in records]).long()
    offsets=torch.cat([r["offsets"] for r in records])
    outcome={}
    rank=torch.empty_like(order)
    rank[order]=torch.arange(len(order))
    for size in SIZES:
        supported=rank[candidates]<size
        take=supported.int().argmax(dim=-1,keepdim=True)
        proposed=candidates.gather(-1,take).squeeze(-1).masked_fill(~supported.any(-1),-1)
        resolved=accepted(proposed,truth,valid)
        details={}
        for name,scope in (("all",offsets>=0),("late_128",offsets>=128)):
            orig=float(teacher[scope].float().mean())
            actual=float(resolved[scope].float().mean())
            details[name]=dict(anchors=int(scope.sum()),official_A=orig,restricted_A_lower=actual,
                               known_retention_lower=actual/orig if orig else None,
                               unresolved_support=int((~supported[scope].any(-1)&valid[scope]).sum()),
                               first_winner_covered=float(supported[scope,0,0].float().mean()))
        outcome[str(size)]=details
    return outcome


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",type=Path,nargs="+",default=[PILOT,EARLY])
    args=parser.parse_args()
    inputs={}
    training=[]
    dev=[]
    for path in args.archives:
        if (path/"status").read_text().strip()!="passed":
            raise ValueError("Vocabulary calibration requires a completed measured teacher archive")
        for split,destination in (("train",training),("dev",dev)):
            file=path/f"{split}-draft-teacher.pt"
            inputs[str(file)]=file_digest(file)
            destination.extend(torch.load(file,map_location="cpu",mmap=True,weights_only=True))
    if {x["document"] for x in training}&{x["document"] for x in dev}:
        raise ValueError("Shortlist fitting has document overlap with the development cohort")
    order=train_order(training)
    results=measure(order,dev)
    safe=[n for n in SIZES if min(v["known_retention_lower"] for v in results[str(n)].values())>=.98]
    chosen=min(safe) if safe else max(SIZES)
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_output(out/"dspark_shortlist.pt",dict(order=order,chosen=chosen))
    save_json(out/"shortlist_eval.json",dict(train_prompts=len(training),dev_prompts=len(dev),results=results,
              chosen=chosen,archive_sha256=inputs,shortlist_sha256=file_digest(out/"dspark_shortlist.pt"),
              scope="The full-width official base and Markov distributions are restricted only in the proposal path. "
                    "Unknown shortlist winners outside the archived top-64 yield a conservative acceptance lower bound."))
    print(f"Official shortlist size {chosen}:",results,flush=True)


if __name__=="__main__":
    main()

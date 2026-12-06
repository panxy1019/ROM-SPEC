"""Evaluate immutable checkpoints on genuine target paths, with paired problem intervals."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.paired_rom import file_digest, save_json
from phase4.attention_rom import Architecture, AttentionROM
from phase4.closed_loop import evaluate
from phase4.fit import base_and_basis
from phase4.indexed_bank import Bank
from phase4.teacher_bank import ORIGINAL, SIZES


def key(x):
    return x["prompt_id"],x["offset"]


def sample_ci(by_group, seed, replicates=3000):
    """One cluster draw per physical task/parent, and identical resampling for both arms."""
    groups=np.asarray(list(by_group.values()),dtype=np.float64)
    if not len(groups) or groups[:,1].sum()<=0:
        return None
    estimate=float(groups[:,0].sum()/groups[:,1].sum())
    if len(groups)<2:
        return dict(estimate=estimate,ci95=None,groups=len(groups),denominator=int(groups[:,1].sum()))
    r=np.random.default_rng(seed)
    stats=[]
    for start in range(0,replicates,192):
        take=r.integers(0,len(groups),size=(min(192,replicates-start),len(groups)))
        a,b=groups[take].sum(axis=1).T
        stats.extend((a[b>0]/b[b>0]).tolist())
    return dict(estimate=estimate,ci95=np.quantile(stats,[.025,.975]).tolist(),groups=len(groups),
                denominator=int(groups[:,1].sum()))


def paired(left,right,horizon,seed):
    A,B=({key(r):r for r in rows} for rows in (left,right))
    if len(A)!=len(left) or len(B)!=len(right) or A.keys()!=B.keys():
        raise ValueError("The actual independent examples and anchors must be paired")
    sets={"all":list(A),"late_offsets_128plus":[x for x in A if x[1]>=128]}
    for a in A:
        sets.setdefault(f"offset_{a[1]}",[]).append(a)
        sets.setdefault(f'domain_{A[a]["domain"]}',[]).append(a)
    metrics={}
    for name,cases in sets.items():
        counts=defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
        for a in cases:
            x,y=A[a],B[a]
            if (x["group"],x["domain"],x["available"])!=(y["group"],y["domain"],y["available"]):
                raise ValueError("Pair belongs to different ground-truth evidence")
            g=x["group"]
            counts["accepted"][g] += (x["accepted"]-y["accepted"],1)
            counts["chain_prefix"][g] += (sum(x["chain"])-sum(y["chain"]),1)
            for i in range(horizon):
                if x["available"][i]:
                    counts[f"survival_{i+1}"][g] += (int(x["chain"][i])-int(y["chain"][i]),1)
        metrics[name]={m:sample_ci(s,seed+i) for i,(m,s) in enumerate(counts.items())}
    return metrics


def new_model(path,basis_file,base,basis,device="cuda"):
    item=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    if "adapter" in item and "config" not in item:
        from phase4.legacy import Legacy

        legacy=Legacy(ORIGINAL,path,device=device).eval()
        return legacy,dict(arm=item["arm"],original_phase=3,shortlist_count=8192,
                           base_sha256=item["base_sha256"],basis_sha256=None,
                           architecture=dict(kind="legacy",rank=legacy.arch.rank,history=legacy.arch.history))
    conf=item["config"]
    expected=conf["basis_sha256"]
    if conf["base_sha256"]!=file_digest(ORIGINAL) or (expected and expected!=file_digest(basis_file)):
        raise ValueError(f"Checkpoint dependency mismatch for {path}")
    arch=Architecture(**conf["architecture"])
    make=AttentionROM
    extra={}
    if "memory" in conf:
        from phase5.multiscale import Memory, MultiScaleC2
        make=MultiScaleC2
        extra["memory"]=Memory(**conf["memory"])
    candidate=make(base,arch,teacher_basis=basis if expected else None,
                   shortlist_count=conf["shortlist_count"],**extra).to(device).eval()
    candidate.load_state_dict(item["weights"])
    return candidate,conf


@torch.no_grad()
def evaluate_without_global_memory(model, bank, **settings):
    gates = [layer.remote_gate for layer in model.blocks]
    original = [gate.detach().clone() for gate in gates]
    try:
        for gate in gates:
            gate.zero_()
        return evaluate(model, bank, **settings)
    finally:
        for gate, previous in zip(gates, original, strict=True):
            gate.copy_(previous)


def parse_shape(s):
    try:
        depth,lanes,cap=map(int,s.split("x"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("Provide depth x lanes x cap with no spaces") from e
    if not 1<=depth<=8 or lanes not in (1,2) or not 2<=cap<=depth*lanes+1:
        raise argparse.ArgumentTypeError("Invalid depth, lane or physical cap")
    return depth,lanes,cap


def main():
    import os
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis",type=Path,required=True)
    p.add_argument("--bank",type=Path,nargs="+",required=True)
    p.add_argument("--split",choices=("dev","confirm"),required=True)
    p.add_argument("--checkpoints",nargs="+",required=True,metavar="ARM=CHECKPOINT")
    p.add_argument("--candidate")
    p.add_argument("--shapes",nargs="+",type=parse_shape,default=[(4,2,6)])
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--oracle",action="store_true")
    p.add_argument("--ablations",action="store_true")
    p.add_argument("--ablate-global-memory", action="store_true")
    args=p.parse_args()
    cp={k:Path(v) for k,v in (item.split("=",1) for item in args.checkpoints)}
    if len(cp)!=len(args.checkpoints) or (args.candidate and args.candidate not in cp):
        p.error("Choose unique arms and a candidate in the qualified set")
    if args.split=="confirm" and len(args.shapes)!=1:
        p.error("The confirmation shape must be frozen before reveal")
    out=Path(os.environ["ROM_NEXT_RUN"])
    torch.set_float32_matmul_precision("high")
    base,basis=base_and_basis(args.basis,device=args.device)
    digest=file_digest(args.basis)
    models={}
    for name,path in cp.items():
        model,conf=new_model(path,args.basis,base,basis,device=args.device)
        models[name]=model,conf
    if args.ablate_global_memory and not any("memory" in conf for _, conf in models.values()):
        p.error("The global-memory intervention requires a multiscale C2 checkpoint")
    bank={}
    raw={name:{} for name in cp}
    evaluation=dict(split=args.split,basis_sha256=digest,device=args.device,bootstrap_unit="parent/task",
                    arms={},shapes=args.shapes,pairwise={})
    for name,(model,conf) in models.items():
        rank=model.arch.rank
        if rank not in bank:
            bank[rank]=Bank(args.bank,args.split,device=args.device,rank=rank)
            if bank[rank].basis_sha!=digest:
                raise ValueError("Evaluation labels do not use the declared POD bank")
        field=bank[rank]
        result=dict(config=conf,sha256=file_digest(cp[name]),checkpoint=str(cp[name]),
                    rows_in_bank=len(field.trajectory),independent_tasks=len(field.records),scores={})
        vocab=basis["projected_vocab"].shape[0]
        short=SIZES.index(conf["shortlist_count"])
        if len(model.shortlist)!=conf["shortlist_count"] or len(model.shortlist)>vocab:
            raise ValueError("Checkpoint shortlist metadata is inconsistent")
        full_w=(basis["full_projected_vocab"][:,:rank].to(args.device,torch.float32),
                basis["full_bias"].to(args.device,torch.float32)) if args.oracle else None
        for j,(depth,lanes,cap) in enumerate(args.shapes):
            setting=f"{depth}x{lanes}x{cap}"
            kwargs=dict(depth=depth,lanes=lanes,cap=cap,batch=args.batch,short_index=short)
            scores,rows=evaluate(model,field,full_projection=full_w if j==0 else None,**kwargs)
            raw[name][setting]=rows
            result["scores"][setting]=scores
            if args.ablate_global_memory and "memory" in conf:
                disabled, disabled_rows = evaluate_without_global_memory(model, field, **kwargs)
                with (out / f"{name}-{setting}-global-off.jsonl").open("x", encoding="utf-8") as stream:
                    for row in disabled_rows:
                        stream.write(json.dumps(dict(setting=setting, **row), separators=(",", ":"))+"\n")
                result.setdefault("global_memory_ablation", {})[setting] = dict(
                    scores=disabled, paired=paired(rows, disabled_rows, 8, 9415))
            if args.ablations and j==0 and model.use_cache:
                modes=["shuffle"]+(["no-branch"] if model.predicted_cache else [])
                modes+=(["short-history"] if model.arch.history>32 else [])
                scores["ablations"]={}
                for i,mode in enumerate(modes):
                    value, sample=evaluate(model,field,mode=mode,**kwargs)
                    scores["ablations"][mode]=dict(summary=value,paired_normal_minus_control=paired(rows,sample,8,8472+i))
            print(name,setting,scores["metrics"]["all"],flush=True)
        with (out/f"{name}.jsonl").open("x",encoding="utf-8") as handle:
            for setting,rows in raw[name].items():
                for row in rows:
                    handle.write(json.dumps(dict(setting=setting,**row),separators=(",",":"))+"\n")
        evaluation["arms"][name]=result
        save_json(out/"evaluation.json",evaluation)
    if args.candidate:
        for name in cp:
            if name!=args.candidate:
                evaluation["pairwise"][name]={s:paired(left,raw[name][s],8,9415)
                                               for s,left in raw[args.candidate].items()}
    save_json(out/"evaluation.json",evaluation)


if __name__=="__main__":
    main()

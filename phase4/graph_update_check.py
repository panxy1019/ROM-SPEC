"""Check live weight updates in the rank-128 training graph against eager AdamW."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from benchmarks.paired_rom import save_json
from phase4.attention_rom import Architecture, AttentionROM
from phase4.fit import ARMS, base_and_basis, gradient_batch, inverse_ids, schedule, training_loss
from phase4.indexed_bank import Bank
from phase4.train_graph import GradientReplay


def step(model,optimizer,gradient,anchors,depth,at,graphs):
    groups=optimizer.param_groups
    for g in groups:
        g["lr"]=3e-4*(1+at)/(1+at*1.15)
    if graphs is not None and depth not in graphs:
        graphs[depth]=GradientReplay(tuple(model.parameters()),anchors,gradient)
    torch.cuda.synchronize()
    start=perf_counter()
    if graphs is None:
        optimizer.zero_grad(set_to_none=True)
        stats=gradient(anchors)
    else:
        stats=graphs[depth](anchors)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    torch.cuda.synchronize()
    return stats,(perf_counter()-start)*1000


def compare(arm,base,basis,bank,batches):
    kind,ce,kd,lam=ARMS[arm]
    torch.manual_seed(881)
    normal=AttentionROM(base,Architecture(kind=kind,history=64),teacher_basis=basis,
                        shortlist_count=8192).cuda().train()
    graph=deepcopy(normal)
    opt=torch.optim.AdamW(normal.parameters(),lr=3e-4,fused=True)
    gopt=torch.optim.AdamW(graph.parameters(),lr=3e-4,fused=True)
    inv=inverse_ids(normal)
    graphs={}
    durations={4:{"graph":[],"eager":[]},8:{"graph":[],"eager":[]}}
    differences=[]
    for i,(depth,anchors) in enumerate(batches):
        def grad(model,x):
            return gradient_batch(model,bank,x,depth,inv,0,(ce,kd,lam),112,4.,training_loss)
        methods=[("eager",normal,opt,None),("graph",graph,gopt,graphs)]
        values={}
        for name,model,o,replay in methods if i%2==0 else methods[::-1]:
            result,milliseconds=step(model,o,lambda x:grad(model,x),anchors,depth,i,replay)
            values[name]=result
            durations[depth][name].append(milliseconds)
        current,count=values["eager"]
        captured,gcount=values["graph"]
        torch.testing.assert_close(current,captured,rtol=.006,atol=.0004)
        torch.testing.assert_close(count,gcount,rtol=0.,atol=0.)
        max_diff=max(float((x-y).detach().abs().max()) for x,y in zip(normal.parameters(),graph.parameters(),strict=True))
        differences.append(max_diff)
        for x,y in zip(normal.parameters(),graph.parameters(),strict=True):
            torch.testing.assert_close(x,y,rtol=.025,atol=.0007)
    return dict(arm=arm,steps=len(batches),max_parameter_abs_error=max(differences),
                milliseconds={str(d):{k:median(v) for k,v in timings.items()} for d,timings in durations.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--basis",type=Path,required=True)
    args=p.parse_args()
    torch.set_float32_matmul_precision("high")
    base,basis=base_and_basis(args.basis)
    bank=Bank([args.bank],"train",rank=128,device="cuda")
    draws=schedule(*bank.train_window_sets(8),224,9793,"cuda",0.)
    batches=[(d,next(draws)) for d in ([4]*6+[8]*12+[4]*4)]
    arms={}
    for name in ("A1","A4","AR1"):
        arms[name]=compare(name,base,basis,bank,batches)
        print(arms[name],flush=True)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"graph_update_check.json",dict(
        arms=arms,scope="Real K=4 and K=8 D1 windows. The same initial state, samples, gradient clipping and fused AdamW steps. "
                        "Checks changing BF16 loss, counted positions and parameters across replays and depth switches."))


if __name__=="__main__":
    main()

"""Measure training-step cost for equivalent projected-head loss batching on real dev-independent windows."""

import argparse
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from benchmarks.paired_rom import save_json
from phase4.attention_rom import Architecture, AttentionROM
from phase4.fit import base_and_basis, batch_training_loss, inverse_ids, schedule, training_loss
from phase4.indexed_bank import Bank
from phase4.teacher_bank import SIZES


def one_step(model, bank, a, target_inverse, short_slot, loss):
    depth=8
    j=a[:,None]+torch.arange(1,depth+1,device=a.device)
    labels=target_inverse[bank.d["winner"][j].clamp_min(0)]
    w=(-torch.arange(depth,device=a.device)/4.).exp()
    norms=(((labels>=0)*w).sum().clamp_min(1),(bank.d["distill"][j]*w).sum().clamp_min(1),
           w.sum()*len(a),w)
    values=loss(model,bank,a,j,labels,target_inverse,short_slot,(.5,"kl",0.),norms)
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--basis",type=Path,required=True)
    p.add_argument("--trials",type=int,default=24)
    p.add_argument("--micro",type=int,default=112)
    p.add_argument("--rank",type=int,choices=(256,512),default=256)
    args=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(1733)
    cfg=Architecture(kind="ar3",rank=args.rank,width=256,layers=2,history=128,ffn=1024)
    short=16384 if args.rank==256 else 32768
    model,basis=base_and_basis(args.basis)
    m=AttentionROM(model,cfg,teacher_basis=basis,shortlist_count=short).cuda().train()
    bank=Bank([args.bank],"train",rank=args.rank,device="cuda")
    inv=inverse_ids(m)
    pick=schedule(*bank.train_window_sets(8),args.micro,88513,inv.device,0.)
    samples=[next(pick) for _ in range(args.trials+3)]

    def gradient(loss):
        m.zero_grad(set_to_none=True)
        v=one_step(m,bank,samples[0][:12],inv,SIZES.index(short),loss)
        v.mean().backward()
        return v.detach(),[param.grad.detach().clone() for param in m.parameters()]

    a, a_grad=gradient(training_loss)
    b, b_grad=gradient(batch_training_loss)
    torch.testing.assert_close(a,b,rtol=5e-5,atol=3e-6)
    for x,y in zip(a_grad,b_grad,strict=True):
        torch.testing.assert_close(x,y,rtol=3e-4,atol=2e-6)
    out=dict(rank=args.rank,shortlist=short,micro=args.micro,losses_fp32=[a.tolist(),b.tolist()],
             gradients_max_abs_difference=max(float((x-y).abs().max()) for x,y in zip(a_grad,b_grad,strict=True)),
             implementations={},scope="BF16 forward and backward, no optimizer update, alternating order per microbatch.")
    perf={k:[] for k in ("per_step","batch_projection")}
    for i,sample in enumerate(samples):
        losses=[("per_step",training_loss),("batch_projection",batch_training_loss)]
        for name,loss in losses if i%2==0 else losses[::-1]:
            m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start=perf_counter()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                val=one_step(m,bank,sample,inv,SIZES.index(short),loss)
            val.mean().backward()
            torch.cuda.synchronize()
            if i>=3:
                perf[name].append((perf_counter()-start)*1000)
    out["implementations"]={k:dict(median_ms=median(v),by_trial_ms=v) for k,v in perf.items()}
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"fit_speed.json",out)
    print({k:median(v) for k,v in perf.items()},flush=True)


if __name__=="__main__":
    main()

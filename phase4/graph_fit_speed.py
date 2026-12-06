"""Check captured and eager training gradients and benchmark the same real batch draws."""

import argparse
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from benchmarks.paired_rom import save_json
from phase4.attention_rom import Architecture, AttentionROM
from phase4.fit import base_and_basis, gradient_batch, inverse_ids, schedule, training_loss
from phase4.indexed_bank import Bank
from phase4.teacher_bank import SIZES
from phase4.train_graph import GradientReplay


def time_variant(fn, anchors):
    torch.cuda.synchronize()
    t=perf_counter()
    fn(anchors)
    torch.cuda.synchronize()
    return (perf_counter()-t)*1000


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--basis",type=Path,required=True)
    p.add_argument("--rank",type=int,choices=(256,512),default=512)
    args=p.parse_args()
    b=224
    micro=56 if args.rank==512 else 112
    short=32768 if args.rank==512 else 16384
    torch.manual_seed(881)
    torch.set_float32_matmul_precision("high")
    base,basis=base_and_basis(args.basis)
    bank=Bank([args.bank],"train",rank=args.rank,device="cuda")
    a=Architecture(kind="ar3",rank=args.rank,width=384,query_heads=6,kv_heads=2,layers=2,ffn=1536,history=192)
    model=AttentionROM(base,a,teacher_basis=basis,shortlist_count=short).cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,fused=True)
    params=list(model.parameters())
    inv=inverse_ids(model)
    draw=schedule(*bank.train_window_sets(8),b,9793,model.embed.device,0.)
    points=[]
    for depth in (4,8):
        inputs=[next(draw) for _ in range(12)]

        def fn(x):
            return gradient_batch(model,bank,x,depth,inv,SIZES.index(short),(.5,"kl",0.),micro,4.,training_loss)

        def eager(x):
            opt.zero_grad(set_to_none=True)
            return fn(x)

        graph=GradientReplay(params,inputs[0],fn)
        for i in (0,1):
            a,c=[v.detach().clone() for v in eager(inputs[i])]
            original=[p.grad.detach().clone() for p in params]
            bval,d=graph(inputs[i])
            torch.testing.assert_close(a,bval,rtol=.002,atol=.0003)
            torch.testing.assert_close(c,d,rtol=0.,atol=0.)
            delta=[]
            for p,ref in zip(params,original,strict=True):
                delta.append(float((p.grad-ref).abs().max()))
                torch.testing.assert_close(p.grad,ref,rtol=.035,atol=2e-4)
        measured={"graph":[],"eager":[]}
        for i,x in enumerate(inputs[2:]):
            methods=[("graph",graph),("eager",eager)]
            for name,f in methods if i%2==0 else methods[::-1]:
                measured[name].append(time_variant(f,x))
        medians={k:median(v) for k,v in measured.items()}
        points.append(dict(depth=depth,median_ms=medians,round_ms=measured,max_bf16_gradient_difference=max(delta),
                           graph_speedup=medians["eager"]/medians["graph"]))
        print(depth,medians,round(points[-1]["graph_speedup"],3),flush=True)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"gradient_graph.json",dict(points=points,rank=args.rank,
              batch=b,micro=micro,peak_cuda_bytes=torch.cuda.max_memory_reserved(),
              scope="Alternating paired real-window forward/backward. AdamW remains outside the graph."))


if __name__=="__main__":
    main()

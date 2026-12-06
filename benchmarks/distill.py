"""Learn a multi-step reduced closure under the frozen, projected target head."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from src.rom import ROMSpec, SwiGLU

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rom",required=True)
    p.add_argument("--states",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--steps",type=int,default=1100)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.manual_seed(2409)
    dev=torch.device(a.device)
    data=torch.load(a.states,map_location="cpu",weights_only=True)
    r=ROMSpec.load(a.rom,device=dev)
    if r.config["dynamics"]=="ema":
        raise ValueError("This fit uses the Markov reduced closure")
    if r.residual is None:
        r.config.update(dynamics="swiglu",network_hidden=512)
        r.residual=SwiGLU(r.ridge_weight.shape[0],512,r.rank).to(dev)
    with torch.no_grad():
        z=torch.cat([r.encode(data["final"][i:i+256].to(dev),
                    data["middle"][i:i+256].to(dev) if r.requires_middle else None)
                    for i in range(0,len(data["seq"]),256)])
    tokens=data["token"].long().to(dev)
    greedy=data["greedy"].long().to(dev)
    seq=data["seq"].long().to(dev)
    split=data["split"].to(dev)
    short=torch.tensor(r.config["shortlist_ids"],device=dev,dtype=torch.long)[:4096]
    W=r.head_weight.index_select(0,short)
    bias=r.head_bias.index_select(0,short)
    inv=torch.full((r.config["vocab_size"],),-100,dtype=torch.long,device=dev)
    inv[short]=torch.arange(len(short),device=dev)
    anchors=((split[:-4]==0)&(split[4:]==0)&(seq[:-4]==seq[4:])).nonzero().flatten()
    opt=torch.optim.AdamW(r.residual.parameters(),lr=.0015)
    losses=[]
    for n in range(a.steps):
        idx=anchors[torch.randint(len(anchors),(128,),device=dev)]
        h=z[idx]
        loss=0.
        for j in range(1,5):
            t=tokens[idx+j]
            h=r.predict(h,r.embedding_lookup[t],h)
            l=F.linear(h,W,bias)
            y=inv[greedy[idx+j]]
            ce=F.cross_entropy(l,y,ignore_index=-100,reduction="sum")/(y!=-100).sum().clamp_min(1)
            loss+=(ce+.15*F.mse_loss(h,z[idx+j]))/(j**.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(r.residual.parameters(),2.)
        opt.step()
        if n%100==0 or n==a.steps-1:
            losses.append([n,float(loss.detach())])
            print(n,losses[-1][1],flush=True)
    r.config.update(closure_objective="multi-step true-greedy CE plus latent MSE",closure_steps=a.steps,
                    closure_fit_transitions=len(anchors))
    r.save(a.out)
    Path(a.out+".json").write_text(json.dumps({"loss":losses,"fit_anchors":len(anchors)},indent=2))
if __name__=="__main__":
    main()

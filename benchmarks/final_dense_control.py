"""Controlled full- versus reduced-state Qwen surrogate on archived exact activations."""
import json, time, statistics, argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from safetensors import safe_open

OUT=Path("results/final-dense")
torch.set_num_threads(6)
torch.manual_seed(90147)
def shard(name):
    index=json.loads(Path("models/Qwen3-8B/model.safetensors.index.json").read_text())["weight_map"]
    with safe_open("models/Qwen3-8B/"+index[name],framework="pt") as f:
        return f.get_tensor(name)
def clock(): return time.perf_counter()
def make_net(d,e,w):
    return nn.Sequential(nn.Linear(d+e,w),nn.SiLU(),nn.Linear(w,d))
def size(m): return sum(p.numel() for p in m.parameters())
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=90147);p.add_argument("--steps",type=int,default=350)
    p.add_argument("--output",type=Path,default=OUT);a=p.parse_args();folder=a.output;folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed)
    bank=torch.load("artifacts/qwen-states.pt",map_location="cpu",weights_only=True)
    h=bank["final"].float()
    seq,tok,y=map(bank.get,["seq","token","greedy"])
    n,d=h.shape
    train=bank["split"].eq(0)
    ix=torch.where(train[1:] & seq[1:].eq(seq[:-1]))[0]
    ids=y[train].bincount(minlength=151936).argsort(descending=True,stable=True)[:8192]
    w=shard("lm_head.weight")[ids].float()
    emb=shard("model.embed_tokens.weight")[:,:128].float().contiguous()
    emb_scale=emb[torch.unique(tok[train])].square().mean().sqrt();emb/=emb_scale
    inv=torch.full((len(emb),),-1,dtype=torch.long); inv[ids]=torch.arange(len(ids))
    out={"protocol":"common exact-state archive; forward-difference residual MLP; same indices, negative IDs, optimizer and frozen embedding channels","seeds":{"global":a.seed,"training":8713+a.seed-90147},"train_transitions":len(ix),"fit_prompts":int(seq[train].unique().numel()),"arms":{}}
    prep=clock()
    center=h[train].mean(0)
    scale=(h[train]-center).square().mean(0).sqrt().clamp_min(.0001)
    x=(h-center)/scale
    _,_,basis=torch.pca_lowrank(x[train],q=144,center=False,niter=3)
    basis=basis[:,:128].contiguous()
    z=x@basis
    torch.save({"basis":basis,"center":center,"scale":scale,"embedding_scale":emb_scale},folder/"transform.pt")
    wp=(w*scale)@basis; bias=w@center
    out["pod_preprocessing_seconds"]=clock()-prep
    ew=128; hd=32
    dense=make_net(d,ew,hd)
    hp=round((size(dense)-128)/(2*128+ew+1))
    small=make_net(128,ew,hp)
    held=seq[~train].unique()[:64]
    anchor=torch.stack([torch.where((seq[:-5]==s)&(seq[5:]==s))[0][0] for s in held])
    assert len(held)==64 and (tok[anchor+1]==y[anchor]).all()
    out["evaluation_prompt_ids"]=held.tolist()
    for name,net,v,head in [("pod",small,z,wp),("dense",dense,x,w*scale)]:
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        g=torch.Generator().manual_seed(8713+a.seed-90147)
        ledger={"params":size(net),"width":net[0].out_features,"updates":a.steps,"batch":48,"calibration_input_dimension":v.shape[-1]}
        start=clock()
        for step in range(a.steps):
            rows=ix[torch.randint(len(ix),(48,),generator=g)]
            neg=torch.randint(len(ids),(256,),generator=g)
            target=inv[y[rows+1]]; valid=target>=0
            candidates=torch.cat([target.clamp_min(0),neg]).unique()
            pred=v[rows]+net(torch.cat((v[rows],emb[tok[rows+1]]),1))
            logits=F.linear(pred,head[candidates],bias[candidates])
            loss=F.cross_entropy(logits[valid],torch.searchsorted(candidates,target[valid]))+.15*F.mse_loss(pred,v[rows+1])/(v[rows+1].square().mean().detach()+1e-6)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        ledger["optimizer_seconds"]=clock()-start
        ledger["replay"]={}
        with torch.inference_mode():
            for b in [1,4]:
                accepted=[]
                for rows in anchor.split(b):
                    state=v[rows]; token=y[rows]; alive=torch.ones_like(token,dtype=torch.bool); count=torch.zeros_like(token)
                    for k in range(1,5):
                        state=state+net(torch.cat([state,emb[token]],1))
                        token=ids[F.linear(state,head,bias).argmax(1)]
                        alive=alive & token.eq(y[rows+k]) & y[rows+k-1].eq(tok[rows+k])
                        count+=alive
                    accepted+=count.tolist()
                ledger["replay"][str(b)]={"per_prompt":accepted,"mean":statistics.mean(accepted)}
        out["arms"][name]=ledger
        torch.save({"net":net.state_dict(),"width":ledger["width"],"prompt_ids":held,"shortlist":ids},folder/(name+".pt"))
        (folder/"paired.json").write_text(json.dumps(out,indent=2))
        print(name,ledger["params"],ledger["optimizer_seconds"],flush=True)
    torch.save({"pod_head":wp.bfloat16(),"dense_head":w.bfloat16(),"pod_bias":bias.bfloat16()},folder/"heads.pt")
if __name__=="__main__": main()

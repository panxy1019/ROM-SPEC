"""Prospective paired 16-token greedy decoding with exact four-draft verification."""
import argparse, json, statistics, time, torch
import torch.nn.functional as F
from benchmarks.final_dense_control import make_net, OUT
from benchmarks.paired_rom import load_model, load_suites, group_prompts, padded, stop_ids, pad_id_for

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument("--offset",type=int,default=0);p.add_argument("--tokens",type=int,default=16);a=p.parse_args()
    model,tok=load_model("models/Qwen3-8B","bfloat16","cuda","sdpa")
    ends=stop_ids(model,tok);pad=pad_id_for(tok,ends)
    read=lambda name: torch.load(OUT/(name+".pt"),weights_only=True,map_location="cuda")
    transform=read("transform");basis=transform["basis"];center=transform["center"];scale=transform["scale"]
    arms={}
    emb=model.model.embed_tokens.weight[:,:128].float().contiguous()/transform["embedding_scale"]
    for name in ["pod","dense"]:
        c=read(name); ids=c["shortlist"];d=basis.shape[1] if name=="pod" else len(center)
        net=make_net(d,128,c["width"]).cuda().eval();net.load_state_dict(c["net"])
        head=model.lm_head.weight[ids].float();bias=head@center
        head=head*scale
        arms[name]=(net,(head@basis if name=="pod" else head).contiguous(),bias,ids)
    suites,meta=load_suites(["gsm8k","humaneval"],32,[1,4],a.offset); rows=next(iter(suites.values()))
    assert len(rows)==64 and all(sum(r["dataset"]==ds for r in rows)==32 for ds in ["gsm8k","humaneval"]), "Expected 32 prompts per domain"
    out={"model":"Qwen3-8B","datasets":meta,"max_new_tokens":a.tokens,"order":"AB/BA across groups","head_microseconds":{},"rows":[],"native":[]}
    for b in [1,4]:
        # Randomized interleaved blocks, time 100 launches per block after warmup.
        for dtype in (torch.bfloat16,torch.float32):
            banks={}
            for name,(_,weight,bias,_) in arms.items():
                x=torch.randn((b,weight.shape[-1]),device="cuda",dtype=dtype)
                banks[name]=(x,weight.to(dtype),bias.to(dtype))
                for _ in range(100): F.linear(*banks[name])
            torch.cuda.synchronize();times={name:[] for name in arms}
            for k in range(24):
                for name in (["dense","pod"] if k%2 else ["pod","dense"]):
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(100): F.linear(*banks[name])
                    end.record();end.synchronize(); times[name].append(start.elapsed_time(end)*10)
            out["head_microseconds"][f"{b}/{dtype}"]=times
    for b in [4,1]:
        for off in range(0,64,b):
            group=rows[off:off+b]
            seqs=[group_prompts(tok,[r],pad)[0][0].tolist() for r in group]
            pre_ids,pre_mask=padded(seqs,pad)
            batch_ids=model.generate(input_ids=pre_ids.cuda(),attention_mask=pre_mask.cuda(),do_sample=False,max_new_tokens=a.tokens,pad_token_id=pad)
            native=[]
            for generated in batch_ids[:,pre_ids.shape[1]:].tolist():
                stop=next((i+1 for i,t in enumerate(generated) if t in ends),len(generated))
                native.append(generated[:stop])
            out["native"].append({"batch_size":b,"offset":off,"generated":native})
            for name in (["dense","pod"] if (off//b)%2 else ["pod","dense"]):
                net,head,bias,ids=arms[name]
                emitted=[[] for _ in group]; accepted=[0]*b; activepasses=[0]*b; passes=0
                inputs,mask=padded(seqs,pad);inputs,mask=inputs.cuda(),mask.cuda()
                pre=model.model(input_ids=inputs,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=True)
                h=pre.last_hidden_state[:,-1,:]; cache=pre.past_key_values
                while True:
                    active=[len(s)<a.tokens and (not s or s[-1] not in ends) for s in emitted]
                    if not any(active): break
                    anchor=model.lm_head(h).argmax(-1);proposal=[anchor]
                    state=(h.float()-center)/scale
                    if name=="pod":state=state@basis
                    for _ in range(4):
                        state=state+net(torch.cat([state,emb[proposal[-1]]],dim=1))
                        proposal.append(ids[F.linear(state,head,bias).argmax(-1)])
                    q=torch.stack(proposal,1)
                    # Target logits after root and after its first three draft tokens.
                    extended=torch.cat([mask,torch.ones_like(q)],1)
                    verified=model.model(input_ids=q,attention_mask=extended,position_ids=(extended.cumsum(-1)-1)[:,-5:],past_key_values=cache,use_cache=True)
                    hs=verified.last_hidden_state;cache=verified.past_key_values
                    gold=model.lm_head(hs[:,:4]).argmax(-1).cpu().tolist();proposed=q.cpu().tolist()
                    depths=[0]*b
                    for i in range(b):
                        if not active[i]:continue
                        activepasses[i]+=1
                        emitted[i].append(proposed[i][0]);depths[i]=1
                        for target,draft in zip(gold[i],proposed[i][1:]):
                            if emitted[i][-1] in ends or len(emitted[i])>=a.tokens or target!=draft:break
                            emitted[i].append(draft);accepted[i]+=1;depths[i]+=1
                    kept=torch.tensor(depths,device=q.device)
                    mask=torch.cat([mask,(torch.arange(5,device=q.device)[None,:]<kept[:,None]).long()],1)
                    h=hs[torch.arange(b,device=q.device),(kept-1).clamp_min(0)]
                    passes+=1
                out["rows"].append(dict(batch_size=b,offset=off,arm=name,ids=[r["id"] for r in group],target_rounds=passes,active_passes=activepasses,accepted=accepted,generated=emitted))
            (OUT/"online.part").write_text(json.dumps(out));(OUT/"online.part").replace(OUT/"online.json")
            if off%16==0:print(b,off,flush=True)
if __name__=="__main__":main()

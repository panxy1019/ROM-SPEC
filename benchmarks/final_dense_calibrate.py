"""Isolate same-data post-fit margin calibration on exact held-out states."""
import json,math,statistics,time
import torch
import torch.nn.functional as F
from benchmarks.final_dense_control import OUT,shard,make_net
torch.set_num_threads(6)
@torch.inference_mode()
def main():
    load=lambda p:torch.load(p,weights_only=True,map_location="cpu")
    bank=load("artifacts/qwen-states.pt");tr=load(OUT/"transform.pt")
    seq,token,label=(bank[k] for k in ("seq","token","greedy"))
    groups=seq[bank["split"].gt(0)].unique()
    anchor=torch.stack([torch.where((seq[:-5]==i)&(seq[5:]==i))[0][0] for i in groups])
    scores=bank["final"][anchor[:,None]+torch.arange(1,5)].float()
    t=time.perf_counter()
    w=shard("lm_head.weight").float()
    ref=F.linear(scores.flatten(0,1),w).reshape(len(anchor),4,-1)
    ref_pair=ref.topk(2,-1);ref_ids,ref_top=ref_pair.indices,ref_pair.values
    common=time.perf_counter()-t
    emb=shard("model.embed_tokens.weight")[:,:128].float().contiguous()/tr["embedding_scale"]
    x=(bank["final"][anchor].float()-tr["center"])/tr["scale"]
    pack={}
    for name in ["pod","dense"]:
        c=load(OUT/(name+".pt"));ids=c["shortlist"];h=w[ids]*tr["scale"];bias=w[ids]@tr["center"]
        state=x
        if name=="pod":h=h@tr["basis"];state=x@tr["basis"]
        net=make_net(state.shape[-1],128,c["width"]);net.load_state_dict(c["net"]);net.eval()
        pack[name]=(state,h,bias,net,ids)
    def evaluate(name,sel):
        state,h,bias,net,ids=pack[name];state=state[sel];a=anchor[sel]
        maxima=torch.zeros(len(a));n=0; live=torch.ones(len(a),dtype=torch.bool)
        for k in range(4):
            # Force the exact preceding archived token: measure conditional state rollout errors.
            state=state+net(torch.cat([state,emb[token[a+k+1]]],1))
            v,ix=F.linear(state,h,bias).topk(2);i=ids[ix[:,0]]
            truth=ref[sel,k,i]
            rival=torch.where(i==ref_ids[sel,k,0],ref_top[sel,k,1],ref_top[sel,k,0])
            err=((v[:,0]-v[:,1])-(truth-rival)).clamp_min(0)/2
            maxima=torch.maximum(maxima,err);n+=len(a)
        return maxima
    cal=torch.where(bank["split"][anchor]==1)[0];test=torch.where(bank["split"][anchor]==2)[0]
    out={"shared_reference_96x4_full_head_seconds":common,"calibration_problems":len(cal),"test_problems":len(test),"protocol":"four teacher-forced exact input tokens from each sequence's first anchor. Problem-wise max one-sided margin erosion. Calibration and evaluation problem-disjoint.","arms":{}}
    for name in pack: evaluate(name,cal)
    times={k:[] for k in pack}
    for rep in range(12):
        for name in (["dense","pod"] if rep%2 else ["pod","dense"]):
            t=time.perf_counter();errs=evaluate(name,cal)
            q=errs.sort().values[math.ceil(.95*(len(cal)+1))-1].item()
            times[name].append(time.perf_counter()-t)
            checks=evaluate(name,test)
            out["arms"][name]={"threshold":q,"test_covered":int((checks<=q).sum()),"calibration_seconds":times[name],"median_s":statistics.median(times[name])}
    (OUT/"calibration.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":main()

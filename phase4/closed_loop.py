"""Score genuine free draft continuations and reachable cap-limited target paths."""
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from phase4.draft import accepted, beam, trees
from phase4.indexed_bank import OFFSETS


def known(model, bank, anchors, donor=None, span=None):
    if not model.use_cache:
        return None
    idx, positions = bank.history(anchors, model.arch.history)
    if donor is not None:
        idx, donor_pos = bank.history(donor, model.arch.history)
        positions = positions.masked_fill(donor_pos.lt(0), -1)
    if span is not None:
        positions = positions.masked_fill(positions < bank.d["position"][anchors,None] - span+1, -1)
    return model.encode_history(bank.d["z"][idx].float(),bank.d["layers"][idx].float(),bank.d["token"][idx],positions)


def donor_map(bank, rows, history):
    offset = bank.from_root[rows].tolist()
    _, pos = bank.history(rows,history)
    count = pos.ge(0).sum(-1).tolist()
    trajectory = bank.trajectory[rows].tolist()
    groups = defaultdict(list)
    for i,(j,k,n) in enumerate(zip(trajectory,offset,count,strict=True)):
        groups[bank.records[j]["domain"],k,n].append(i)
    permutation = list(range(len(rows)))
    for n in groups.values():
        if len(n)>1:
            for i, j in zip(n,n[1:]+n[:1],strict=True):
                permutation[i] = j
    return rows[rows.new_tensor(permutation)], sum(x!=j for x,j in enumerate(permutation))


def finish(records,horizon,*,oracle_full,oracle_hidden):
    def summary(cases):
        n = len(cases)
        if not n:
            return None
        avail = np.asarray([r["available"] for r in cases],dtype=bool)
        def at(key, prefix=False):
            a = np.asarray([r[key] for r in cases],dtype=bool)
            if prefix:
                a=np.logical_and.accumulate(a,axis=1)
            return [float((a[:,i]&avail[:,i]).sum()/avail[:,i].sum()) if avail[:,i].sum() else None
                    for i in range(horizon)]
        names=dict(shortlist_coverage="covered",true_pod_shortlist="oracle_true_pod_short")
        if oracle_full:
            names["true_pod_full"]="oracle_true_pod_full"
        if oracle_hidden:
            names.update(full_hidden_shortlist="oracle_hidden_short",full_hidden_full="oracle_hidden_full")
        return dict(anchors=n,available_by_depth=avail.sum(0).tolist(),
                    chain_prefix=float(np.mean([sum(r["chain"]) for r in cases])),
                    survival=at("chain"),top1_when_replayed=at("teacher_forced_latent_top1"),
                    **{display:at(field) for display,field in names.items()},
                    oracle_prefix_survival={display:at(field,prefix=True) for display,field in names.items()},
                    tree_accepted=float(np.mean([r["accepted"] for r in cases])),
                    effective_drafted_nodes=float(np.mean([r["drafted"] for r in cases])),
                    target_known_anchor_excluded=True, primary_chain_first=True)
    groups = {"all":records,
              "late_offsets_128plus":[r for r in records if r["offset"]>=128]}
    groups.update({f"offset_{value}":[r for r in records if r["offset"]==value]
                   for value in sorted({r["offset"] for r in records})})
    groups.update({f"domain_{value}":[r for r in records if r["domain"]==value]
                   for value in sorted({r["domain"] for r in records})})
    return {group:summary(cases) for group,cases in groups.items()}


@torch.inference_mode()
def evaluate(model,bank,*,horizon=8,depth=4,cap=6,lanes=2,batch=64,max_prompts=None,mode="normal",
             short_index=0,full_projection=None):
    d = bank.d
    seed, seq, available = bank.roots(OFFSETS,horizon)
    if max_prompts:
        ids = torch.randperm(len(bank.records),generator=torch.Generator().manual_seed(10511))[:max_prompts]
        pick = torch.isin(bank.trajectory[seed],ids.to(seed.device))
        seed,seq,available = seed[pick],seq[pick],available[pick]
    if not len(seed):
        raise ValueError("No complete verified prefix anchor for evaluation")
    swapped = 0
    donors = None
    if mode=="shuffle" and model.use_cache:
        donors, swapped = donor_map(bank,seed,model.arch.history)
    prev = model.predicted_cache
    if mode=="no-branch":
        model.predicted_cache=False
    records, secs = [], 0.
    eos = set(bank.eos.tolist())
    inverse = torch.zeros((len(model.embed),),device=seed.device,dtype=torch.bool)
    inverse[model.shortlist]=True
    try:
        for start in range(0,len(seed),batch):
            sel=slice(start,start+batch)
            a, f, valid = seed[sel],seq[sel],available[sel]
            c = known(model,bank,a,donor=donors[sel] if donors is not None else None,
                      span=32 if mode=="short-history" else None)
            latent, root, pos = d["z"][a].float(),d["winner"][a],d["position"][a]
            if latent.is_cuda:
                torch.cuda.synchronize()
            begin = perf_counter()
            packed=beam(model,latent,root,pos,c,root.new_full(root.shape,depth),depth=depth,lanes=lanes)
            if latent.is_cuda:
                torch.cuda.synchronize()
            secs+=perf_counter()-begin
            plans=trees(packed,root,depth=depth,lanes=lanes,cap=cap)
            pred_state, pred_token, true_state, true_token = latent,root,latent,root
            rb, tb = None,None
            hits, teacher = [], []
            targets = d["winner"][f]
            live = torch.ones(len(root),device=root.device,dtype=torch.bool)
            for k in range(horizon):
                pred_state,new = model.advance(pred_state,pred_token,pos+k+1,c,rb)
                if model.predicted_cache:
                    rb = new if rb is None else rb.append(new)
                pred_token=model.shortlist[model.logits(pred_state).argmax(-1)]
                live = live & valid[:,k] & pred_token.eq(targets[:,k])
                hits.append(live)
                live = live & (~torch.isin(targets[:,k],bank.eos))
                true_state,new = model.advance(true_state,true_token,pos+k+1,c,tb)
                if model.predicted_cache:
                    tb = new if tb is None else tb.append(new)
                teacher.append(valid[:,k] & model.shortlist[model.logits(true_state).argmax(-1)].eq(targets[:,k]))
                true_token=targets[:,k].clamp_min(0)
            hits,teacher=torch.stack(hits,1),torch.stack(teacher,1)
            covered = inverse[targets.clamp_min(0)] & valid
            true_pod_short = model.shortlist[model.logits(d["z"][f].float()).argmax(-1)].eq(targets)&valid
            h_short = (d["short_top"][f,short_index].eq(targets)&valid) if "short_top" in d else torch.zeros_like(hits)
            h_full = (d["replay_winner"][f].eq(targets)&valid) if "replay_winner" in d else torch.zeros_like(hits)
            true_pod_full = torch.zeros_like(hits)
            if full_projection is not None:
                wh,bh=full_projection
                zones=d["z"][f].reshape(-1,model.arch.rank).float()
                top=torch.cat([F.linear(x,wh,bh).argmax(-1) for x in zones.split(64)]).view_as(targets)
                true_pod_full=top.eq(targets)&valid
            items = (a, targets, valid, hits, teacher, covered, true_pod_short, true_pod_full, h_short, h_full)
            j = bank.trajectory[a].tolist()
            offsets = bank.from_root[a].tolist()
            for item in zip(*(x.tolist() for x in items),plans,j,offsets,strict=True):
                row,out,avail,hit,tt,cov,pod_s,pod_f,h_s,h_f,plan,pid,off=item
                rec=bank.records[pid]
                records.append(dict(prompt_id=rec["id"],group=rec["group"],domain=rec["domain"],offset=off,
                                    available=avail,chain=hit,teacher_forced_latent_top1=tt,covered=cov,
                                    oracle_true_pod_short=pod_s,oracle_true_pod_full=pod_f,
                                    oracle_hidden_short=h_s,oracle_hidden_full=h_f,
                                    accepted=accepted(plan,out,avail,eos),drafted=len(plan.tokens)-1))
    finally:
        model.predicted_cache=prev
    return dict(metrics=finish(records,horizon,oracle_full=full_projection is not None,oracle_hidden="short_top" in d),
                mode=mode,shuffled=swapped,depth=depth,lanes=lanes,cap=cap,
                authority="full_hidden_full" if "replay_winner" in d else "historical label",
                full_projected_oracle_observed=full_projection is not None,
                hidden_oracles_observed="short_top" in d,
                eager_seconds_per_anchor=secs/len(records)),records

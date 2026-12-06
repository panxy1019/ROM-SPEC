"""Measure same-prefix width-allocation headroom without changing the verified trajectory."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import inspect
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks import paired_rom as p
from benchmarks.next_legacy import frozen_inputs
from benchmarks.next_collect_dev import PANEL
from src import tensor_beam
from src.target_graph import TargetGraphArena

BUDGET, COMPACT, WIDE, CAPACITY = 64,16,28,640


@contextmanager
def record_rounds(decode):
    core = inspect.unwrap(inspect.getclosurevars(decode).nonlocals.get("variant_decode",decode))
    env = core.__globals__
    stage, follow, pack = (env[key] for key in ("_stage","_follow","_pack"))
    expand = tensor_beam.expand_tensor_tree
    rounds, pending = [], {}

    def observe_root(rom,state,anchors,widths,plans,**kwargs):
        result = expand(rom,state,anchors,widths,plans,**kwargs)
        z,_ = rom._advance(state.z,state.ema,anchors)
        if kwargs["prepared_head"] is None:
            w,b = rom._head(kwargs["shortlist"])
        else:
            w,b,_ = kwargs["prepared_head"]
        logits = F.linear(z,w,b).float()
        top = logits.topk(2).values
        margin = top[:,0]-top[:,1]
        logp = logits.log_softmax(-1)
        entropy = -(logp.exp()*logp).sum(-1)
        estimate = kwargs["certificate"].predict(z,top,1)
        ratio = estimate/margin.clamp_min(1e-8)
        signals = torch.stack([margin,logp.max(-1).values.exp(),entropy,ratio],dim=-1).tolist()
        pending["signals"] = [[x if math.isfinite(x) else None for x in row] for row in signals]
        return result

    def capture_stage(ids,mask,lengths,offsets,frontiers,start,plans,pad,dtype,static_width=None):
        tokens,pos,attention = stage(ids,mask,lengths,offsets,frontiers,start,plans,pad,dtype,static_width)
        pending["live_rows"] = [j for j,plan in enumerate(plans) if plan.tokens]
        pending["queries"] = [len(plan.tokens) for plan in plans]
        pending["physical_width"] = tokens.shape[1]
        pending["observed"] = []
        return tokens,pos,attention

    def compare(plan,predictions,remaining,eos):
        wide = follow(plan,predictions,remaining,eos)
        compact = replace(plan,tokens=plan.tokens[:COMPACT],parents=plan.parents[:COMPACT])
        if any(parent>=i for i,parent in enumerate(compact.parents)):
            raise ValueError("The compact subset broke ancestor closure")
        small = follow(compact,predictions[:COMPACT],remaining,eos)
        if small[0] != wide[0][:len(small[0])] or len(small[0])>len(wide[0]):
            raise ValueError("The compact subset must emit a prefix of the evaluated wide tree")
        pending["observed"].append(dict(
            remaining=remaining,wide_tokens=len(wide[0]),compact_tokens=len(small[0]),
            wide_matched=wide[2],compact_matched=small[2]))
        return wide

    def capture_pack(cache,paths,frontiers,start,width):
        if width not in (COMPACT,WIDE):
            raise ValueError("Only 16/28-query verification is eligible for this diagnostic")
        if len(pending["observed"])!=len(pending["live_rows"]):
            raise ValueError("The round accounting did not cover each active row")
        rows=[]
        signals=pending.get("signals")
        for row,value in zip(pending["live_rows"],pending["observed"],strict=True):
            raw=signals[row] if signals is not None else [None]*4
            rows.append(dict(slot=row,logical_queries=pending["queries"][row],**value,
                             **dict(zip(("margin","top1_prob","entropy","ratio"),raw))))
        rounds.append(dict(actual_physical_width=width,physical_rows=len(paths),live=rows))
        pending.clear()
        return pack(cache,paths,frontiers,start,width)

    env["_stage"],env["_follow"],env["_pack"] = capture_stage,compare,capture_pack
    tensor_beam.expand_tensor_tree = observe_root
    try:
        yield rounds
    finally:
        env["_stage"],env["_follow"],env["_pack"] = stage,follow,pack
        tensor_beam.expand_tensor_tree = expand


def review(group):
    rounds=group["rounds"]
    n=len(rounds)
    k=math.floor(n/3+.5)
    add=np.array([sum(r["wide_tokens"]-r["compact_tokens"] for r in x["live"]) for x in rounds])
    compact=sum(r["compact_tokens"] for x in rounds for r in x["live"])
    signals={}
    for key,direction in (("margin",1),("top1_prob",1),("entropy",-1),("ratio",-1)):
        values = [[r[key] for r in x["live"] if r[key] is not None and math.isfinite(r[key])] for x in rounds]
        signals[key]=np.array([direction*np.mean(v) if v else -np.inf for v in values])
    independent=np.array([int(hashlib.sha256(f"{group['ids']}-{j}".encode()).hexdigest()[:12],16) for j in range(n)])
    controls = {"independent_budget":independent,**signals,"observed_oracle":add}
    outcomes={key:int(compact+add[np.argsort(-value,kind="stable")[:k]].sum()) for key,value in controls.items()}
    return dict(**outcomes,wide_reserved=k,rounds=n,wide_all=int(compact+add.sum()),compact_all=compact,
                query_slots=group["batch"]*(n*COMPACT+k*(WIDE-COMPACT)))


def summaries(groups):
    results=[]
    for b in (1,4):
        matches=[g for g in groups if g["batch"]==b]
        tallies=[review(g) for g in matches]
        cells = [j for j in tallies[0] if j not in ("wide_reserved","rounds","query_slots")]
        vals={j:np.array([r[j] for r in tallies]) for j in (*cells,"rounds","query_slots","wide_reserved")}
        rng=np.random.default_rng(60898+b)
        strata=[]
        for source in sorted({x["source"] for x in matches}):
            members=np.array([i for i,x in enumerate(matches) if x["source"]==source])
            strata.append(rng.choice(members,size=(10000,len(members)),replace=True))
        draws=np.concatenate(strata,axis=1)
        rounds=vals["rounds"].sum()
        slots=vals["query_slots"].sum()
        arms={}
        for name in cells:
            x=vals[name]
            delta=x-vals["independent_budget"]
            dist=delta[draws].sum(1)/vals["rounds"][draws].sum(1)/b
            arms[name]=dict(commits=int(x.sum()),commits_per_physical_row_pass=float(x.sum()/rounds/b),
                            difference_from_budget_control=float(delta.sum()/rounds/b),
                            paired_ci95=np.quantile(dist,[.025,.975]).tolist())
        results.append(dict(batch=b,problem_groups=len(matches),rounds=int(rounds),
                            wide_reserved=int(vals["wide_reserved"].sum()),common_query_slots=int(slots),arms=arms))
    return results


@torch.inference_mode()
def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    _,_,args=frozen_inputs(out)
    args.adaptive_tree_budget=None
    if args.tree_query_budget!=WIDE:
        raise ValueError("The frozen wide tree cap changed")
    dev=torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    model,tok=p.load_model(args.model,args.dtype,dev,args.attn_implementation)
    rom,meta=p.load_rom(args,dev)
    cert=p.configure_tree(rom,meta,args,dev)
    decode,digest=p.verifier_decoder(args)
    prompts=json.loads(PANEL.read_text())["selected"]
    if len(prompts)!=64:
        raise ValueError("Unexpected development cohort size")
    all_rows=[]
    pad=p.pad_id_for(tok,p.stop_ids(model,tok))
    for b in (1,4):
        # The non-adaptive verifier checks a conservative unconstrained beam bound
        # before the first pass. The call-time hook requires every replay to be 16/28.
        setup_bound=1+args.tree_width*args.k
        arena=TargetGraphArena(model,b,CAPACITY,sorted({COMPACT,WIDE,setup_bound}))
        for i in range(0,len(prompts),b):
            block=prompts[i:i+b]
            inputs=tuple(z.to(dev) for z in p.padded([tok.encode(x["prompt"],add_special_tokens=True) for x in block],pad))
            with record_rounds(decode) as rounds:
                _, stats=p.measure(model,decode,rom,inputs,dev,BUDGET,args.k,True,
                                   tree_certificate=cert,tree_prune_ratio=args.tree_prune_ratio,
                                   fixed_shortlist=args.fixed_shortlist,tree_protected_depth=args.tree_protected_depth,
                                   tree_rank_routing=args.tree_rank_routing,target_graph=arena)
            if sum(r["wide_tokens"] for x in rounds for r in x["live"])!=stats["committed_by_verification"]:
                raise ValueError("Target pass commits differ from the frozen verifier counters")
            row=dict(batch=b,source=block[0]["id"].split("/")[0],ids=[x["id"] for x in block],rounds=rounds)
            all_rows.append(row)
            if (i+b)%16==0:
                print(f"B={b}: traced {i+b}/64 prompts",flush=True)
                p.save_json(out/"progress.json",all_rows)
    p.save_json(out/"rounds.json",all_rows)
    p.save_json(out/"summary.json",dict(verifier_sha256=digest,rom=meta,cohort_sha256=p.file_digest(PANEL),
                assumptions="Compact tree keeps first 16 ancestor-closed nodes; both scored on identical wide-pass logits. "
                            "A width choice applies to a whole static batch. Fixed one-third budget reserves 28, remaining 16. "
                            "Counterfactual comparisons share the observed reference path; no rollout feedback or measured latency.",
                horizon=BUDGET,cells=summaries(all_rows),rounds_sha256=p.file_digest(out/"rounds.json")))


if __name__=="__main__":
    main()

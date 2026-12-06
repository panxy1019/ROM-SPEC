"""Equal-draw rollout training with conditional sparse distillation and free-prefix selection."""
import argparse
from dataclasses import asdict, replace
import json
from math import cos, pi
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import save_output
from phase4.attention_rom import Architecture, AttentionROM, grow_closure
from phase4.closed_loop import evaluate, known
from phase4.indexed_bank import Bank
from phase4.teacher_bank import ORIGINAL, SIZES
from phase5.shared_data_index import common_training_requests
from src.rom import ROMSpec

# kind, CE proportion, distribution objective, latent regression coefficient
ARMS = {
    "A0": ("base",1.,"none",0.), "A1": ("base",1.,"none",.15),
    "A3": ("base",1.,"none",0.), "A4": ("base",.5,"kl",0.),
    "A4TV": ("base",.25,"tv",0.), "AR1M": ("ar1",1.,"none",.15),
    "AR1CE": ("ar1",1.,"none",0.), "AR1": ("ar1",.5,"kl",0.),
    "AR2CE": ("ar2",1.,"none",0.), "AR2": ("ar2",.5,"kl",0.),
    "AR2TV": ("ar2",.25,"tv",0.), "AR2W": ("ar2",.5,"kl",.03),
    "AR3CE": ("ar3",1.,"none",0.), "AR3": ("ar3",.5,"kl",0.),
    "C2CE": ("transformer",1.,"none",0.), "C2": ("transformer",.5,"kl",0.),
    "C2G": ("transformer",.5,"kl",0.), "C2Local": ("transformer",.5,"kl",0.),
    "C3": ("pool",.5,"kl",0.), "C3CE": ("pool",1.,"none",0.),
}


def coarse(logq, teacher_ids, teacher_logit, teacher_lse, inverse, mode):
    """Condition on same shortlist, retain known subset and a mathematically exact other bin."""
    columns = inverse[teacher_ids.long().clamp_min(0)]
    included = (teacher_ids>=0) & (columns>=0)
    logp = teacher_logit.float() - teacher_lse[:,None]
    p = logp.exp().masked_fill(~included,0.)
    qlog = logq.gather(-1,columns.clamp_min(0))
    q = qlog.exp().masked_fill(~included,0.)
    tail_p = (1.-p.sum(-1)).clamp(0.,1.)
    # Do not scatter invalid indices onto a valid shortlist column.
    n = logq.shape[-1]
    selected = torch.where(included, columns, n)
    not_selected = torch.ones((len(logq),n+1),device=logq.device,dtype=torch.bool)
    not_selected.scatter_(1,selected,False)
    tail_qlog = logq.masked_fill(~not_selected[:,:n], torch.finfo(logq.dtype).min).logsumexp(-1)
    if mode == "tv":
        return (p-q).abs().sum(-1)+(tail_p-tail_qlog.exp()).abs()
    return (p*(logp-qlog)).sum(-1) + torch.special.xlogy(tail_p,tail_p) - tail_p*tail_qlog


def inverse_ids(model):
    result = torch.full((len(model.embed),),-1,device=model.embed.device,dtype=torch.long)
    result[model.shortlist] = torch.arange(len(model.shortlist),device=result.device)
    return result


def schedule(windows, other, batch, seed, device, controlled):
    generator = torch.Generator(device=device).manual_seed(seed)
    even = min(round(batch*controlled),batch-1) if len(other) else 0
    for _ in iter(int, 1):
        normal = windows[torch.randint(len(windows),(batch-even,),generator=generator,device=device)]
        if even:
            normal = torch.cat((normal,other[torch.randint(len(other),(even,),generator=generator,device=device)]))
        yield normal


def training_loss(model, bank, a, offsets, target, inverse, short_slot, objectives, norms):
    d = bank.d
    ce_weight, kind, lam = objectives
    ce_norm,kd_norm,z_norm,w = norms
    z, pos = d["z"][a].float(),d["position"][a]
    c = known(model,bank,a)
    mem = None
    cepart=kdpart=zpart=z.new_zeros(())
    for k in range(offsets.shape[1]):
        j=offsets[:,k]
        z,new=model.advance(z,d["token"][j],pos+k+1,c,mem)
        if new is not None:
            mem=new if mem is None else mem.append(new)
        logq=F.log_softmax(model.logits(z).float(),dim=-1)
        ce = F.nll_loss(logq,target[:,k],reduction="sum",ignore_index=-1)
        cepart=cepart+w[k]*ce
        if kind!="none":
            kd = coarse(logq,d["top_ids"][j],d["top_logit"][j],d["short_lse"][j,short_slot],inverse,kind)
            kdpart=kdpart+w[k]*(kd*d["distill"][j]).sum()
        if lam:
            zpart=zpart+w[k]*(z.float()-d["z"][j].float()).square().mean(-1).sum()
    return torch.stack((cepart/ce_norm,kdpart/kd_norm,zpart/z_norm))


def batch_training_loss(model, bank, a, offsets, target, inverse, short_slot, objectives, norms):
    """The same causal rollout and weighted losses with one projected-head GEMM per microbatch."""
    d=bank.d
    _,kind,lam=objectives
    ce_norm,kd_norm,z_norm,w=norms
    latent,positions=d["z"][a].float(),d["position"][a]
    committed=known(model,bank,a)
    predicted=None
    steps=[]
    for k in range(offsets.shape[1]):
        latent,frame=model.advance(latent,d["token"][offsets[:,k]],positions+k+1,committed,predicted)
        if frame is not None:
            predicted=frame if predicted is None else predicted.append(frame)
        steps.append(latent)
    states=torch.stack(steps,dim=1)
    lp=model.logits(states.flatten(0,1)).float().log_softmax(-1)
    weights=w.expand_as(offsets).flatten()
    ce=(F.nll_loss(lp,target.flatten(),reduction="none",ignore_index=-1)*weights).sum()
    kd=z=ce.new_zeros(())
    if kind!="none":
        j=offsets.flatten()
        kd=(coarse(lp,d["top_ids"][j],d["top_logit"][j],d["short_lse"][j,short_slot],inverse,kind)*
            d["distill"][j]*weights).sum()
    if lam:
        z=((states.float()-d["z"][offsets].float()).square().mean(-1)*w).sum()
    return torch.stack((ce/ce_norm,kd/kd_norm,z/z_norm))


def gradient_batch(model,bank,anchors,depth,inv,short_slot,settings,micro,depth_gamma,objective):
    ce_mix,kd_kind,lam=settings
    device=anchors.device
    rows=anchors[:,None]+torch.arange(1,depth+1,device=device)
    labels=bank.d["winner"][rows]
    target=inv[labels.clamp_min(0)].masked_fill(labels.lt(0),-1)
    w=(-torch.arange(depth,device=device)/depth_gamma).exp() if depth_gamma else torch.ones(depth,device=device)
    ce_count=((target>=0)*w).sum()
    kd_count=(bank.d["distill"][rows]*w).sum() if kd_kind!="none" else ce_count.new_zeros(())
    z_count=w.sum()*len(anchors)
    denom=(ce_count.clamp_min(1),kd_count.clamp_min(1),z_count,w)
    accumulated=torch.zeros(3,device=device)
    for i in range(0,len(anchors),micro):
        batch=slice(i,i+micro)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=model.embed.is_cuda):
            values=objective(model,bank,anchors[batch],rows[batch],target[batch],inv,short_slot,settings,denom)
            loss=ce_mix*values[0]+(1-ce_mix)*values[1]+lam*values[2]
        loss.backward()
        accumulated+=values.detach()
    counts=torch.stack((ce_count.detach(),kd_count.detach(),z_count.detach(),torch.full_like(ce_count,len(anchors)*depth)))
    return accumulated,counts


def train(model, bank, dev, arm, settings, arg, out, eligible=None):
    ce_mix, kd_kind, lam = settings
    if kd_kind!="none" and "distill" not in bank.d:
        raise ValueError("This training objective needs actual teacher distributions")
    if not arg.updates:
        return [],None
    trainable=[v for v in model.parameters() if v.requires_grad]
    inherited = list(model.closure.parameters()) if model.closure is not None else []
    old_ids={id(v) for v in inherited if v.requires_grad}
    fresh = [v for v in trainable if id(v) not in old_ids]
    groups=[dict(params=fresh,base_lr=arg.lr)] if fresh else []
    if any(id(v) in old_ids for v in trainable):
        groups.append(dict(params=[v for v in inherited if v.requires_grad],base_lr=arg.lr*
                           (arg.closure_lr_ratio if fresh else 1.)))
    opt=torch.optim.AdamW(groups,lr=arg.lr,weight_decay=.01,fused=(model.embed.is_cuda))
    inv=inverse_ids(model)
    short_slot=SIZES.index(arg.shortlist)
    objective=batch_training_loss if arg.batched_loss else training_loss
    on, off=bank.train_window_sets(arg.rollout)
    if eligible is not None:
        on=on[eligible[bank.trajectory[on]]]
        off=off[eligible[bank.trajectory[off]]]
        if not len(on):
            raise ValueError("The shared requests give no complete verified rollout windows")
    if arg.late_draw_fraction:
        offset=bank.from_root[on]+bank.inherited_offsets[bank.trajectory[on]]
        late=offset>=arg.late_min_offset
        short,long=on[~late],on[late]
        if not len(short) or not len(long):
            raise ValueError("Both predeclared sampling strata must be nonempty")
        source=(short,long)
        fraction=arg.late_draw_fraction
    else:
        source=(on,off)
        fraction=arg.controlled
    exposure = dict(eligible_greedy_windows=len(on), eligible_controlled_windows=len(off),
                    main_pool=len(source[0]), second_pool=len(source[1]),
                    second_pool_role="late" if arg.late_draw_fraction else "controlled",
                    second_pool_fraction=(min(round(arg.batch*fraction),arg.batch-1)/arg.batch if len(source[1]) else 0.),
                    requested_second_pool_fraction=fraction, late_min_offset=arg.late_min_offset,
                    requested_windows=arg.batch*arg.updates)
    if arg.late_draw_fraction:
        exposure["windows_by_min_offset"] = {
            str(threshold): int((offset >= threshold).sum())
            for threshold in sorted({0, arg.late_min_offset, 512, 1024})
        }
    save_json(out/f"{arm}-exposure.json", exposure)
    draws=schedule(*source,arg.batch,arg.data_seed,model.embed.device,fraction)
    warm=max(1,round(.04*arg.updates))
    curve=[]
    best=None
    measures=torch.zeros(4,device=model.embed.device)
    valid_acc=torch.zeros(4,device=model.embed.device)
    record_start=perf_counter()
    model.train()
    graphed={}
    for step in range(1,arg.updates+1):
        anchors = next(draws)
        depth = min(4,arg.rollout) if step<=arg.warm_rollout_updates else arg.rollout
        ratio = step/warm if step<=warm else .1+.9*(1+cos(pi*(step-warm)/max(1,arg.updates-warm)))/2
        for group in opt.param_groups:
            group["lr"]=ratio*group["base_lr"]
        if arg.gradient_graph:
            from functools import partial
            from phase4.train_graph import GradientReplay

            if depth not in graphed:
                fn=partial(gradient_batch,model,bank,depth=depth,inv=inv,short_slot=short_slot,
                           settings=settings,micro=arg.micro,depth_gamma=arg.depth_gamma,objective=objective)
                graphed[depth]=GradientReplay(trainable,anchors,fn)
            batch_stats,counts=graphed[depth](anchors)
        else:
            opt.zero_grad(set_to_none=True)
            batch_stats,counts=gradient_batch(model,bank,anchors,depth,inv,short_slot,settings,arg.micro,
                                             arg.depth_gamma,objective)
        norm=torch.nn.utils.clip_grad_norm_(trainable,1.)
        opt.step()
        measures+=torch.cat((batch_stats,norm.detach().reshape(1)))
        valid_acc+=counts
        if step % arg.log_every ==0 or step==arg.updates:
            scores=measures.tolist()
            if not np_finite(scores):
                raise ValueError(f"Nonfinite loss or gradient in {arm} step {step}")
            steps = step - (curve[-1]["update"] if curve else 0)
            value=dict(update=step, ce=scores[0]/steps,kd=scores[1]/steps,z=scores[2]/steps,
                       grad_norm=scores[3]/steps,
                       weighted_ce_kd_and_positions=valid_acc.tolist(),elapsed_seconds=perf_counter()-record_start)
            curve.append(value)
            measures.zero_(); valid_acc.zero_()
            print(arm,json.dumps(value),flush=True)
        at_final_update = step == arg.updates
        if arg.eval_every and (step % arg.eval_every == 0 or (at_final_update and arg.retain_best)):
            model.eval()
            p,_=evaluate(model,dev,max_prompts=min(arg.periodic_prompts,len(dev.records)),depth=arg.tree_depth,
                         lanes=arg.tree_lanes,cap=arg.tree_cap,short_index=short_slot,batch=arg.eval_batch)
            model.train()
            save_json(out/f"{arm}-val-{step:05d}.json",p)
            metric=p["metrics"]["all"]
            score=(metric["tree_accepted"],metric["chain_prefix"])
            if arg.retain_best and (best is None or score>best["score"]):
                best=dict(update=step,score=score)
                # Interim scores use the same prespecified dev subset across the full schedule.
                save_output(out/f"{arm}-best-weights.pt",
                            dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()}))
            print(arm,step,"dev_accept",metric["tree_accepted"],flush=True)
    return curve,best


def np_finite(values):
    from math import isfinite
    return all(isfinite(x) for x in values)


def base_and_basis(path,device="cuda"):
    rom=ROMSpec.load(ORIGINAL,device=device,dtype=torch.float32)
    basis=torch.load(path,map_location="cpu",mmap=True,weights_only=True) if path else None
    if basis and basis["original_weight_sha256"]!=file_digest(ORIGINAL):
        raise ValueError("Basis depends on another frozen ROM")
    return rom,basis


def save_model(path,model,arm,args,train_bank,initial):
    config=dict(architecture=asdict(model.arch),arm=arm,seed=args.seed,shortlist_count=args.shortlist,
                base_sha256=file_digest(ORIGINAL),basis_sha256=file_digest(args.basis) if args.basis else None,
                basis_path=str(args.basis),train_bank=train_bank.identity,
                warm_start_sha256=file_digest(initial) if initial else None,
                closure_warm_growth=bool(args.grow_closure and model.with_closure and not initial),
                tree=dict(depth=args.tree_depth,lanes=args.tree_lanes,cap=args.tree_cap))
    if hasattr(model,"memory"):
        config["memory"]=asdict(model.memory)
    save_output(path,dict(config=config,weights={name:value.cpu() for name,value in model.state_dict().items()}))
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",type=Path,nargs="+")
    parser.add_argument("--dev-bank",type=Path,nargs="+",help="Explicit disjoint evaluation shards")
    parser.add_argument("--train-index",type=Path,help="Restrict rollout draws to the measured three-family index")
    parser.add_argument("--basis",type=Path)
    parser.add_argument("--d0",action="store_true")
    parser.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    parser.add_argument("--updates",type=int,default=1500)
    parser.add_argument("--rank",type=int,choices=(128,256,512),default=128)
    parser.add_argument("--width",type=int,default=128)
    parser.add_argument("--heads",type=int,default=4)
    parser.add_argument("--kv-heads",type=int,default=2)
    parser.add_argument("--layers",type=int,default=1)
    parser.add_argument("--ffn",type=int,default=512)
    parser.add_argument("--history",type=int,default=32)
    parser.add_argument("--local-history",type=int,default=192)
    parser.add_argument("--history-chunk",type=int,default=64)
    parser.add_argument("--history-summaries",type=int,default=16)
    parser.add_argument("--rollout",type=int,default=8)
    parser.add_argument("--warm-rollout-updates",type=int,default=300)
    parser.add_argument("--shortlist",type=int,choices=SIZES,default=8192)
    parser.add_argument("--batch",type=int,default=224)
    parser.add_argument("--micro",type=int,default=112)
    parser.add_argument("--seed",type=int,default=881)
    parser.add_argument("--data-seed",type=int,default=9793)
    parser.add_argument("--lr",type=float,default=3e-4)
    parser.add_argument("--closure-lr-ratio",type=float,default=.3)
    parser.add_argument("--freeze-closure",action="store_true")
    parser.add_argument("--grow-closure",action="store_true",
                        help="Embed the inherited SwiGLU in the widened nested POD state before training")
    parser.add_argument("--log-every",type=int,default=150)
    parser.add_argument("--eval-every",type=int,default=750)
    parser.add_argument("--eval-batch",type=int,default=64)
    parser.add_argument("--periodic-prompts",type=int,default=96)
    parser.add_argument("--controlled",type=float,default=.15)
    parser.add_argument("--late-draw-fraction",type=float,default=0.)
    parser.add_argument("--late-min-offset",type=int,default=128)
    parser.add_argument("--depth-gamma",type=float,default=4.)
    parser.add_argument("--tree-depth",type=int,default=4)
    parser.add_argument("--tree-lanes",type=int,default=2)
    parser.add_argument("--tree-cap",type=int,default=6)
    parser.add_argument("--ablations",action="store_true")
    parser.add_argument("--gradient-graph",action="store_true",
                        help="Replay the identical causal objective with static gradient buffers")
    parser.add_argument("--batched-loss",action="store_true",
                        help="Batch the output projection across the same recursive training positions")
    parser.add_argument("--retain-best",action="store_true",
                        help="Also save the best periodic checkpoint, selected on dev only")
    parser.add_argument("--init",nargs="*",default=[],help="Optional ARM=path checkpoint on the same basis")
    args=parser.parse_args()
    if args.d0 == bool(args.bank) or (not args.d0 and not args.basis) or (args.d0 and (args.dev_bank or args.train_index)):
        parser.error("Use --d0 or --bank together with its --basis")
    if not 0 <= args.late_draw_fraction < 1 or (args.d0 and args.late_draw_fraction) or args.late_min_offset<1:
        parser.error("Stratified long-offset sampling uses actual D1 path positions")
    if not 0 <= args.controlled <1 or min(args.micro,args.batch,args.rollout,args.log_every)<1:
        parser.error("Invalid effective batch, rollout or sample mixture")
    if not 2<=args.tree_cap<=1+args.tree_depth*args.tree_lanes:
        parser.error("Invalid physical query cap")
    initial={k:Path(v) for k,v in (x.split("=",1) for x in args.init)}
    out=Path(os.environ["ROM_NEXT_RUN"])
    started=perf_counter()
    torch.set_float32_matmul_precision("high")
    dev=Bank(args.dev_bank or args.bank,"dev",rank=args.rank,device="cuda",want_teacher=False,use_d0=args.d0)
    bank=Bank(args.bank,"train",rank=args.rank,device="cuda",want_teacher=any(
                  ARMS[a][2]!="none" for a in args.arms),use_d0=args.d0)
    if {r["group"] for r in dev.records} & {r["group"] for r in bank.records}:
        raise ValueError("A training parent document repeats in development")
    if args.basis and {bank.basis_sha, dev.basis_sha}!={file_digest(args.basis)}:
        raise ValueError("Training and eval banks must use the supplied basis/vocabulary")
    eligible=None
    if args.train_index:
        common=common_training_requests(args.train_index,args.bank,"c2")
        available={r["id"] for r in bank.records}
        if not common<=available:
            raise ValueError("The matched official teacher requests are missing from the C2 bank")
        eligible=torch.tensor([r["id"] in common for r in bank.records],device=bank.device)
    rom,basis=base_and_basis(args.basis)
    by_arm={}
    recipe=vars(args).copy()
    recipe.update(basis=str(args.basis),bank=list(map(str,args.bank or [])),
                  dev_bank=list(map(str,args.dev_bank or args.bank or [])),
                  train_index=str(args.train_index) if args.train_index else None,
                  train_index_sha256=file_digest(args.train_index) if args.train_index else None,
                  train_positions=len(bank.trajectory),dev_prompts=len(dev.records),train_prompts=len(bank.records),
                  eligible_train_prompts=int(eligible.sum()) if eligible is not None else len(bank.records))
    save_json(out/"fit_protocol.json",recipe)
    for arm in args.arms:
        torch.manual_seed(args.seed)
        kind,c,kd,lam=ARMS[arm]
        cfg=Architecture(kind=kind,rank=args.rank,width=args.width,query_heads=args.heads,
                         kv_heads=args.kv_heads,layers=args.layers,ffn=args.ffn,
                         history=args.local_history if arm=="C2Local" else args.history)
        make=AttentionROM
        extra={}
        if arm=="C2G":
            from phase5.multiscale import Memory, MultiScaleC2
            make=MultiScaleC2
            extra["memory"]=Memory(args.local_history,args.history_chunk,args.history_summaries)
        model=make(rom,cfg,teacher_basis=basis,shortlist_count=args.shortlist,**extra).cuda()
        if args.grow_closure and model.closure is not None and arm not in initial:
            grow_closure(model.closure,rom.residual,rom.rank,args.rank)
        for _,p in model.named_parameters():
            p.requires_grad_(True)
        if args.freeze_closure and model.closure is not None:
            model.closure.requires_grad_(False)
        if arm in initial:
            item=torch.load(initial[arm],weights_only=True,map_location="cpu")
            if item["config"]["basis_sha256"]!=(file_digest(args.basis) if args.basis else None):
                raise ValueError("Warm start requires the same frozen basis")
            if arm=="C2G":
                model.load_c2(item["weights"])
            else:
                model.load_state_dict(item["weights"],strict=True)
        curve,best=train(model,bank,dev,arm,(c,kd,lam),args,out,eligible) if arm!="A0" else ([],None)
        model.eval()
        settings=dict(depth=args.tree_depth,cap=args.tree_cap,lanes=args.tree_lanes,
                      short_index=SIZES.index(args.shortlist),batch=args.eval_batch)
        summary,rows=evaluate(model,dev,**settings)
        model_file=out/f"{arm}.pt"
        config=save_model(model_file,model,arm,args,bank,initial.get(arm))
        summary.update(config=config,curve=curve,params=sum(p.numel() for p in model.parameters()),
                       trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       weights_sha256=file_digest(model_file),weights_bytes=model_file.stat().st_size)
        if args.ablations and model.use_cache:
            modes=["shuffle","short-history"]+(["no-branch"] if model.predicted_cache else [])
            summary["ablations"]={mode:evaluate(model,dev,mode=mode,**settings)[0] for mode in modes}
        if best is not None:
            tmp=out/f"{arm}-best-weights.pt"
            model.load_state_dict(torch.load(tmp,map_location="cpu",weights_only=True)["weights"])
            picked, _ = evaluate(model,dev,**settings)
            destination=out/f"{arm}-periodic-best.pt"
            save_model(destination,model,arm,args,bank,initial.get(arm))
            tmp.unlink()
            summary["periodic_best_dev"] = dict(**best,weights_sha256=file_digest(destination),
                                                tree_accepted=picked["metrics"]["all"]["tree_accepted"],
                                                chain_prefix=picked["metrics"]["all"]["chain_prefix"])
        by_arm[arm]=summary
        with (out/f"{arm}-rows.jsonl").open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row,separators=(",",":"))+"\n")
        save_json(out/"fit_summary.json",dict(arms=by_arm,seed=args.seed,elapsed_seconds=perf_counter()-started))
        print(arm,summary["metrics"]["all"],flush=True)
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()

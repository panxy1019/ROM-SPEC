"""Match optimizer/data budgets for learned and POD-initialized teacher students."""

import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, replace
from math import cos, isfinite, pi, prod
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors import safe_open

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import save_output
from phase5.context_subspace import rebase_context_weights
from phase5.eagle_capture import TEACHER
from phase5.reproject_context import load_context_override, open_sidecar
from phase5.shared_data_index import common_training_requests
from phase5.students import Compact, Student
from phase5.teacher_capture import DSPARK, ROOT, accepted


PILOT=ROOT/"P5-R1-dspark-teacher-head-001"
EAGLE=ROOT/"P5-R1-eagle-teacher-head-001"
VOCAB=151936


class _SegmentedContext:
    """Read history windows directly from the memory-mapped teacher records."""

    def __init__(self, features):
        self.parts = tuple(part for part in features if len(part))
        if not self.parts:
            raise ValueError("The teacher context has no feature rows")
        width = self.parts[0].shape[1]
        self.starts = [0]
        self.dtype = self.parts[0].dtype
        for part in self.parts:
            if part.ndim != 2 or part.shape[1] != width:
                raise ValueError("Incompatible teacher context shapes")
            self.starts.append(self.starts[-1] + len(part))
            self.dtype = torch.promote_types(self.dtype, part.dtype)
        self.shape = (self.starts[-1], width)

    def windows(self, roots, history):
        stops = roots.cpu().tolist()
        windows = torch.empty((len(stops), history, self.shape[1]), dtype=self.dtype, device="cpu")
        for window, stop in zip(windows, stops, strict=True):
            start = max(0, stop - history)
            written = history - (stop - start)
            if written:
                # Match the clamped global gather, including masked left padding.
                window[:written].copy_(self.parts[0][0])
            part = bisect_right(self.starts, start) - 1
            while start < stop:
                end = min(stop, self.starts[part + 1])
                count = end - start
                local = start - self.starts[part]
                window[written:written + count].copy_(self.parts[part][local:local + count])
                written += count
                start = end
                part += 1
        return windows


class TeacherBank:
    def __init__(self,directories,split,device,*,eagle=(),teacher_latent=False,requests=None,contexts=None,
                 context_on_cpu=False):
        features=[]
        token_sets=[]
        anchor_sets=[]
        anchor_parents=[]
        parent_index={}
        teacher_source=[]
        labels=[]
        offset=0
        seen=set()
        for i,root in enumerate(directories):
            path=root/f"{split}-draft-teacher.pt"
            records=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
            related={}
            if eagle:
                witness=eagle[i]/f"{split}-eagle-teacher.pt"
                related={r["id"]:r for r in torch.load(witness,map_location="cpu",mmap=True,weights_only=True)}
                if set(related)!={r["id"] for r in records}:
                    raise ValueError("EAGLE and the shared target archives must represent exactly the same prefixes")
            selected = records if requests is None else [r for r in records if r["id"] in requests]
            projected = load_context_override(contexts, root, split, selected)
            for row in selected:
                if row["id"] in seen:
                    raise ValueError("Repeated trajectory in the effective student training cohort")
                seen.add(row["id"])
                document=parent_index.setdefault(row["document"],len(parent_index))
                anchor_parents.append(row["anchors"].new_full(row["anchors"].shape,document))
                observed = row["context"] if projected is None else projected[row["id"]]
                if observed.ndim != 3 or observed.shape[:2] != row["context"].shape[:2]:
                    raise ValueError("The projected feature rows must preserve the consumed path and layer count")
                feature=observed.flatten(-2)
                features.append(feature)
                token_sets.append(row["tokens"])
                anchor_sets.append(torch.stack([row["anchors"]+offset,row["offsets"],
                                               row["anchors"].new_full(row["anchors"].shape,offset)],dim=1))
                supervised={k:row[k] for k in ("previous","truth","valid","aligned")}
                if teacher_latent:
                    if "draft_latent" not in row:
                        raise ValueError("Auxiliary direction supervision requires actual matched draft states")
                    supervised["draft_latent"]=row["draft_latent"]
                labels.append(supervised)
                official=related.get(row["id"])
                if official is not None and (not torch.equal(row["anchors"],official["anchors"])
                    or not torch.equal(row["truth"],official["truth"]) or
                    not torch.equal(row["valid"],official["valid"])):
                    raise ValueError("Draft distributions differ in prefix identity or token shift")
                teacher_source.append(dict(target=row["target"],draft=official["eagle_forced"] if official else row["draft_forced"],
                                           proposal=official["eagle_proposal"] if official else row["draft_proposal"]))
                offset+=len(feature)
        if requests is not None and requests != seen:
            raise ValueError(f"The {split} teacher files lack {len(requests-seen)} shared requests")
        if not features:
            raise ValueError(f"There is no measured {split} teacher data")
        self.context = _SegmentedContext(features) if context_on_cpu else torch.cat(features).to(device)
        self.tokens=torch.cat(token_sets).to(device)
        self.geometry=torch.cat(anchor_sets).to(device)
        self.parents=torch.cat(anchor_parents).to(device)
        self.parent_documents=tuple(parent_index)
        self.labels={name:torch.cat([r[name] for r in labels]).to(device) for name in labels[0]}
        self.distributions={k:{name:torch.cat([r[k][name] for r in teacher_source]).to(device)
                               for name in teacher_source[0][k]} for k in ("target","draft")}
        self.proposal=torch.cat([r["proposal"] for r in teacher_source]).to(device)
        self.prompts=len(seen)
        self.source_ids=seen
        self.counts=Counter()
        for row in labels:
            self.counts["candidate_positions"]+=int(row["valid"].sum())
            self.counts["aligned_target"]+=int(row["aligned"].sum())

    def batch(self,pick,history):
        root,offset,start=self.geometry.index_select(0,pick).unbind(-1)
        position=root-start
        before=torch.arange(-history,0,device=root.device)[None]
        indices=(root[:,None]+before).clamp_min(0)
        if isinstance(self.context, _SegmentedContext):
            obs = self.context.windows(root, history).to(root.device)
        else:
            obs = self.context[indices]
        absolute=position[:,None]+before
        # In a masked pad row the late history state cannot reach the attention output.
        tags=absolute.clamp_min(-1)
        labels={k:v.index_select(0,pick) for k,v in self.labels.items()}
        support={k:{n:v.index_select(0,pick) for n,v in dist.items()} for k,dist in self.distributions.items()}
        shifted_ids=self.tokens[(indices+1).clamp_max(len(self.tokens)-1)].long()
        return obs,tags,position,offset,labels,support,shifted_ids


def shortlist(train, count):
    if not 256<=count<=VOCAB:
        raise ValueError("The shortlist must contain legal target IDs")
    truth=train.labels["truth"].long()[train.labels["valid"]]
    weights=torch.bincount(truth,minlength=VOCAB).float()
    weights+=torch.bincount(train.proposal.long().reshape(-1),minlength=VOCAB).float()*.7
    # Smooth with the previously fitted training vocabulary and preserve target special IDs.
    prior=torch.load(PILOT.parent/"P4-R1-D1-bank-core-001/basis.pt",map_location="cpu",mmap=True,weights_only=True)["shortlist"].to(weights.device)
    weights[prior]+=torch.linspace(.4,.1,len(prior),device=weights.device)
    weights[151643:]+=weights.max()+1
    order=torch.argsort(weights,descending=True,stable=True)
    return order[:count].contiguous()


def load_initial(model,teacher,draft_map,method,context_path):
    with safe_open(str(teacher/"model.safetensors"),framework="pt",device="cpu") as file:
        ids=model.ids.cpu()
        w=file.get_tensor("lm_head.weight").index_select(0,ids).to(model.head.weight)
        known=model.head.out_features-1
        with torch.no_grad():
            model.head.bias.zero_()
            model.head.bias[-1]=-5
            if method in ("pod","operator"):
                mu=draft_map["mean"].to(model.head.weight)
                D=draft_map["basis"][:,:model.config.rank].to(model.head.weight)
                if D.shape!=(w.shape[-1],model.config.rank):
                    raise ValueError("Not enough official drafter basis columns")
                model.input.weight.copy_(D.T)
                model.head.weight[:known].copy_(w@D)
                model.head.bias[:known].copy_(w@mu)
            else:
                nn_std=float(w.square().mean().sqrt())
                model.head.weight[:known].normal_(std=nn_std)
            if model.config.family=="dspark":
                fact=file.get_tensor("markov_head.markov_w2.weight").index_select(0,ids).to(model.markov.weight)
                model.markov.weight[:-1].copy_(fact)
                model.markov.weight[-1].zero_()
                original=file.get_tensor("embed_tokens.weight")[151669:151670].to(model.input.weight)
                model.mask.copy_(model.input(original)[0])
            if method=="operator":
                from phase5.operator_init import initialize
                context=torch.load(context_path,map_location="cpu",mmap=True,weights_only=True)
                initialize(model,file,{**draft_map,"context_maps":context["context_maps"]})


def support_kl(logp, teacher, inverse):
    """An explicit common partition of the observed IDs and the remaining probability."""
    ids=teacher["ids"].long()
    idx=inverse[ids.clamp_min(0)]
    keep=(ids>=0)&(idx>=0)
    p=(teacher["logits"].float()-teacher["normalizer"].unsqueeze(-1)).exp().masked_fill(~keep,0.)
    chosen=logp.gather(-1,idx.clamp_min(0))
    q=chosen.exp().masked_fill(~keep,0.)
    floor=1e-7
    tail_p=(1-p.sum(-1)).clamp(floor,1.)
    tail_q=(1-q.sum(-1)).clamp(floor,1.)
    return (p*(p.clamp_min(floor).log()-chosen)).sum(-1)+tail_p*(tail_p.log()-tail_q.log())


def loss(model,batch,inverse,weight,self_fed,latent_weight=0.):
    known,position,anchor,_,labels,support,shifted_ids=batch
    previous=labels["previous"].long()
    valid=labels["valid"]
    if self_fed:
        with torch.no_grad():
            proposed=model.propose(known,position,anchor,previous[:,0],shifted_ids)
        correct=(proposed.eq(labels["truth"])&valid).cumprod(-1).bool()
        before=F.pad(correct[:,:-1],(1,0),value=True)
        valid=valid&before
        previous=torch.cat((previous[:,:1],proposed[:,:-1]),dim=1)
    result=model.forced(known,position,anchor,previous,shifted_ids,include_latent=bool(latent_weight))
    logit,confidence=result[:2]
    logp=logit.float().log_softmax(-1)
    labels_index=inverse[labels["truth"].long()]
    ce=-logp.gather(-1,labels_index.masked_fill(labels_index<0,logp.shape[-1]-1).unsqueeze(-1)).squeeze(-1)
    mask=weight*valid
    primary=(mask*ce).sum()/mask.sum().clamp_min(1.)
    aligned=mask*labels["aligned"]
    target=(support_kl(logp,support["target"],inverse)*aligned).sum()/aligned.sum().clamp_min(1.)
    draft=(support_kl(logp,support["draft"],inverse)*mask).sum()/mask.sum().clamp_min(1.)
    total=.5*primary+.35*target+.15*draft
    if latent_weight:
        predicted=result[2]
        reference=labels["draft_latent"][...,:predicted.shape[-1]]
        if reference.shape!=predicted.shape:
            raise ValueError("Projected teacher directions must match the student width")
        error=1-F.cosine_similarity(reference.float(),predicted.float(),dim=-1)
        total=total+latent_weight*(error*mask).sum()/mask.sum().clamp_min(1.)
    if confidence is not None:
        confirmed=model.ids[logit.detach()[...,:-1].argmax(-1)].eq(labels["truth"])
        score=F.binary_cross_entropy_with_logits(confidence.float(),confirmed.float(),reduction="none")
        total=total+.06*(score*mask).sum()/mask.sum().clamp_min(1.)
    return total,total.detach().new_tensor(valid.numel()),valid.sum(),mask.sum()


def draws(regular,late,rng,count,late_fraction):
    device=regular.device
    nlate=round(count*late_fraction)
    if not len(late) or not len(regular):
        return torch.randint(len(regular)+len(late),(count,),device=device,generator=rng)
    normal=regular[torch.randint(len(regular),(count-nlate,),device=device,generator=rng)]
    special=late[torch.randint(len(late),(nlate,),device=device,generator=rng)]
    return torch.cat((normal,special))


@torch.inference_mode()
def evaluate(model,bank,history,batch=24):
    data=[]
    for part in torch.arange(len(bank.geometry),device=bank.geometry.device).split(batch):
        known,pos,anchor,offset,labels,_,shifted_ids=bank.batch(part,history)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            proposal=model.propose(known,pos,anchor,labels["previous"][:,0].long(),shifted_ids)
        teacher=bank.proposal.index_select(0,part)
        truth=labels["truth"]
        valid=labels["valid"]
        a=accepted(proposal,truth,valid)
        b=accepted(teacher,truth,valid)
        data.append(torch.stack((a,b,offset),1))
    metrics={}
    total=torch.cat(data)
    depths = torch.arange(1, model.config.steps + 1, device=total.device)
    for name,eligible in (("all",total[:,2]>=0),("early_128",total[:,2]<128),
                          ("late_128",total[:,2]>=128),("late_512",total[:,2]>=512),
                          ("offset_512",total[:,2]==512),("offset_1024",total[:,2]==1024)):
        part=total[eligible]
        if not len(part):
            continue
        lengths = part[:, :2]
        a,b=lengths.float().mean(0).tolist()
        survival, teacher_survival = (lengths[..., None] >= depths).float().mean(0).tolist()
        metrics[name]=dict(anchors=len(part),A=a,teacher_A=b,retention=a/b if b else None,
                           survival=survival,teacher_survival=teacher_survival)
    return metrics


def prepare_components(family):
    teacher=DSPARK if family=="dspark" else TEACHER
    with safe_open(str(teacher/"model.safetensors"),framework="pt",device="cpu") as file:
        embedding=file.get_tensor("embed_tokens.weight").cuda()
        markov=(file.get_tensor("markov_head.markov_w1.weight").cuda() if family=="dspark" else None)
    fitted=(PILOT/"dspark_drafter_basis.pt" if family=="dspark" else EAGLE/"eagle_drafter_basis.pt")
    return teacher,embedding,markov,torch.load(fitted,map_location="cpu",mmap=True,weights_only=True)["normalized_draft"]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--family",choices=("dspark","eagle"),required=True)
    cli.add_argument("--bank",type=Path,nargs="+",default=[PILOT])
    cli.add_argument("--dev-bank",type=Path,nargs="+")
    cli.add_argument("--train-index",type=Path,help="Use the measured training requests from the sealed shared index")
    cli.add_argument("--latent-direction-weight",type=float,default=0.)
    cli.add_argument("--context-replay",type=Path)
    cli.add_argument("--context-method",choices=("pod512","joint512"))
    cli.add_argument("--eagle",type=Path,nargs="+",default=[EAGLE])
    cli.add_argument("--dev-eagle",type=Path,nargs="+",help="EAGLE-3 witnesses for the explicit development banks")
    cli.add_argument("--arms",choices=("pod","learned","operator"),nargs="+",default=["pod","learned"])
    cli.add_argument("--rank",type=int,default=1024)
    cli.add_argument("--layers",type=int,default=3)
    cli.add_argument("--heads",type=int,default=16)
    cli.add_argument("--kv-heads",type=int,default=4)
    cli.add_argument("--history",type=int,default=384)
    cli.add_argument("--shortlist",type=int,default=32768)
    cli.add_argument("--steps",type=int,default=1400)
    cli.add_argument("--batch",type=int,default=104)
    cli.add_argument("--micro",type=int,default=26)
    cli.add_argument("--eval-every",type=int,default=350)
    cli.add_argument("--lr",type=float,default=3e-4)
    cli.add_argument("--late",type=float,default=.38)
    cli.add_argument("--seed",type=int,default=85133)
    cli.add_argument("--initial-eval",action="store_true")
    cli.add_argument("--eagle-shifted",action="store_true")
    cli.add_argument("--resume-arm",action="append",default=[],metavar="ARM=PATH",
                     help="Continue a completed arm on a new cohort using its unchanged vocabulary")
    cli.add_argument("--data-seed",type=int,default=80215)
    cli.add_argument("--self-fed-every",type=int,default=8)
    cli.add_argument("--train-context-on-cpu", action="store_true",
                     help="Read selected histories from memory-mapped host archives and transfer each batch")
    args=cli.parse_args()
    if min(args.batch,args.micro,args.history,args.steps,args.eval_every)<1 or not 0<=args.late<=1:
        cli.error("Invalid batch, horizon, sampling ratio or update count")
    if args.family=="eagle":
        if len(args.eagle)!=len(args.bank):
            cli.error("Every shared archive needs its aligned EAGLE teacher archive")
        if bool(args.dev_bank)!=bool(args.dev_eagle) or (args.dev_eagle and len(args.dev_bank)!=len(args.dev_eagle)):
            cli.error("Each explicit development bank also needs its aligned EAGLE teacher")
    elif args.dev_eagle:
        cli.error("DSpark development uses the witnesses in its shared archives")
    init={name:Path(path) for name,path in (entry.split("=",1) for entry in args.resume_arm)}
    if set(init)-set(args.arms) or (args.family=="eagle" and "operator" in args.arms and not args.eagle_shifted):
        cli.error("Select supported initialized arms only")
    out=Path(os.environ["ROM_NEXT_RUN"])
    torch.set_float32_matmul_precision("high")
    train_eagle=args.eagle if args.family=="eagle" else ()
    dev_eagle=args.dev_eagle or train_eagle
    if args.latent_direction_weight<0 or (args.latent_direction_weight and args.family!="dspark"):
        cli.error("This auxiliary training endpoint needs observed DSpark draft coordinates")
    if bool(args.context_replay) != bool(args.context_method) or (args.context_replay and not args.train_index):
        cli.error("The paired context replay needs its method and exact common training index")
    contexts = open_sidecar(args.context_replay, args.context_method, args.train_index)
    requests=None
    if args.train_index:
        requests=common_training_requests(args.train_index,args.bank,"dspark")
        if train_eagle and requests!=common_training_requests(args.train_index,train_eagle,"eagle"):
            raise ValueError("Recursive and parallel students need the same observed shared requests")
    bank=TeacherBank(args.bank,"train","cuda",teacher_latent=bool(args.latent_direction_weight),
                     eagle=train_eagle,requests=requests,contexts=contexts,context_on_cpu=args.train_context_on_cpu)
    dev=TeacherBank(args.dev_bank or args.bank,"dev","cuda",eagle=dev_eagle,contexts=contexts)
    if (bank.source_ids.intersection(dev.source_ids)
            or set(bank.parent_documents).intersection(dev.parent_documents)):
        raise ValueError("Training requests or source documents leaked into development")
    teacher,embedding,markov,fit=prepare_components(args.family)
    legacy_path=PILOT/"target_context_basis.pt"
    legacy_sha=file_digest(legacy_path)
    context_path, context_sha = contexts[:2] if contexts is not None else (legacy_path, legacy_sha)
    for part in {*args.bank,*(args.dev_bank or ())}:
        if file_digest(part/"target_context_basis.pt")!=legacy_sha:
            raise ValueError("The original shared archive does not use the expected target feature basis")
    initial={name:torch.load(path,map_location="cpu",mmap=True,weights_only=True)
             for name,path in init.items()}
    vocabulary=next(iter(initial.values()))["state"]["ids"].to("cuda") if initial else shortlist(bank,args.shortlist)
    if len(vocabulary)!=args.shortlist or any(not torch.equal(rec["state"]["ids"],vocabulary.cpu()) for rec in initial.values()):
        raise ValueError("Paired continuation needs a single exact shared draft vocabulary")

    inverse=vocabulary.new_full((VOCAB,),-1)
    inverse[vocabulary]=torch.arange(len(vocabulary),device="cuda")
    config=Student(args.family,args.rank,args.layers,args.heads,args.kv_heads,bank.context.shape[-1],
                   eagle_shifted=args.eagle_shifted)
    recipe=vars(args).copy()
    for key in ("bank","eagle","dev_bank","dev_eagle"):
        if recipe[key] is not None:
            recipe[key]=[str(path) for path in recipe[key]]
    recipe["train_index"]=str(args.train_index) if args.train_index else None
    recipe["train_index_sha256"]=file_digest(args.train_index) if args.train_index else None
    recipe["context_replay"]=str(args.context_replay) if args.context_replay else None
    recipe["context_basis_sha256"]=context_sha
    recipe["context_replay_sha256"]=(file_digest(args.context_replay/"context_replay.json")
                                      if args.context_replay else None)
    stats=dict(architecture=asdict(config),train_prompts=bank.prompts,dev_prompts=dev.prompts,
               train_anchors=len(bank.geometry),dev_anchors=len(dev.geometry),eligible_training_positions=bank.counts,
               recipe=recipe,arms={},
               initial_weights={name:file_digest(path) for name,path in init.items()})
    decay=torch.exp(-torch.arange(config.steps,device="cuda")/5.)
    offsets = bank.geometry[:, 1]
    regular = torch.where(offsets < 128)[0]
    late = torch.where(offsets >= 128)[0]
    late_draws = round(args.batch * args.late)
    if not len(late):
        late_draws = 0
    elif not len(regular):
        late_draws = args.batch
    stats["sampling"] = dict(
        anchors_by_min_offset={"0": len(offsets), "128": len(late),
                               "512": int((offsets >= 512).sum()), "1024": int((offsets >= 1024).sum())},
        late_min_offset=128, late_draws_per_batch=late_draws, requested_draws_per_arm=args.batch * args.steps,
    )
    stats["training_context"] = dict(
        storage="mapped_host_windows" if args.train_context_on_cpu else "cuda",
        shape=list(bank.context.shape),
        logical_bytes=prod(bank.context.shape) * torch.empty((), dtype=bank.context.dtype).element_size(),
    )
    for method in args.arms:
        torch.cuda.reset_peak_memory_stats()
        shared_allocated = torch.cuda.memory_allocated()
        torch.manual_seed(args.seed)
        rng=torch.Generator(device="cuda").manual_seed(args.data_seed)
        model=Compact(config,vocabulary,embedding,markov).cuda()
        if method in initial:
            record=initial[method]
            previous=Student(**record["config"])
            state=record["state"]
            if record["context_basis_sha256"]!=context_sha:
                if contexts is None or record["context_basis_sha256"]!=legacy_sha:
                    raise ValueError("Continuation requires a recorded re-expression of the original target context")
                old_maps = torch.load(legacy_path,map_location="cpu",mmap=True,weights_only=True)["context_maps"]
                new_maps = torch.load(context_path,map_location="cpu",mmap=True,weights_only=True)["context_maps"]
                state = rebase_context_weights(state, old_maps, new_maps)
                previous = replace(previous, context_dim=state["context.weight"].shape[1])
            if previous!=config:
                raise ValueError("Continuation needs matching draft architecture and vocabulary")
            model.load_state_dict(state)
        else:
            load_initial(model,teacher,fit,method,context_path)
        if args.initial_eval:
            start_quality=evaluate(model,dev,args.history)
            print(args.family,method,{"step":0,"eval":start_quality},flush=True)
        else:
            start_quality=None
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,fused=True)
        start=perf_counter()
        best=None
        fields=[]
        norm=torch.zeros(3,device="cuda")
        total_positions=0
        warm=max(1,round(.04*args.steps))
        for step in range(1,args.steps+1):
            optimizer.zero_grad(set_to_none=True)
            choice=draws(regular,late,rng,args.batch,args.late)
            self_fed=bool(args.self_fed_every and step>=max(200,args.steps//3) and step%args.self_fed_every==0)
            for ids in choice.split(args.micro):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    val,_,count,mass=loss(model,bank.batch(ids,args.history),inverse,decay,self_fed,
                                          args.latent_direction_weight)
                (val*len(ids)/len(choice)).backward()
                norm+=torch.stack((val.detach()*len(ids)/len(choice),count,mass))
            scale=step/warm if step<=warm else .10+.90*(1+cos(pi*(step-warm)/max(1,args.steps-warm)))/2
            optimizer.param_groups[0]["lr"]=args.lr*scale
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            if step%args.eval_every==0 or step==args.steps:
                loss_sum,count,effective=norm.tolist()
                size=step-(fields[-1]["step"] if fields else 0)
                if not isfinite(loss_sum):
                    raise ValueError(f"Nonfinite draft loss at update {step}")
                total_positions+=int(count)
                norm.zero_()
                model.eval()
                metrics=evaluate(model,dev,args.history)
                model.train()
                check=metrics["all"]["A"]*.4+metrics.get("late_128",metrics["all"])["A"]*.6
                state=dict(step=step,mean_training_loss=loss_sum/size,scored_training_positions=total_positions,
                           weighted_positions_since_eval=effective,eval=metrics,seconds=perf_counter()-start)
                fields.append(state)
                if best is None or check>best[0]:
                    best=check,step
                    save_output(out/f"{method}-best.pt",dict(
                        config=asdict(config),training_history=args.history,step=step,recipe=stats["recipe"],
                        context_basis_sha256=context_sha,
                        state={k:v.detach().cpu() for k,v in model.state_dict().items()}))
                print(args.family,method,state,flush=True)
        checkpoint=out/f"{method}-best.pt"
        stats["arms"][method]=dict(trainable_parameters=sum(p.numel() for p in model.parameters()),
                                  weights_sha256=file_digest(checkpoint),checkpoint_bytes=checkpoint.stat().st_size,
                                  best_step=best[1],curves=fields, initial_dev=start_quality,
                                  cuda_memory=dict(
                                      shared_allocated_bytes=shared_allocated,
                                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                  ))
        save_json(out/"student_fit.json",stats)
        del model,optimizer
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()

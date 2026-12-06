"""Capture full-prefix DSpark distillation targets and train-only feature subspaces."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture, pad_tokens, save_output
from phase4.corpus import TARGET
from phase4.teacher_bank import bucket, input_rows, project_hidden, to_basis_device
from phase5.shared_data_index import MIN_TEACHER_OUTPUT_TOKENS


ROOT = Path("results/raw")
PHASE4 = ROOT/"P4-R1-D1-bank-core-001"
SOURCES = tuple(ROOT/name/"trajectories.jsonl" for name in (
    "P4-R0-D1-generate-001","P4-R1-D1-generate-rest-001","P4-R2-D1L-generate-001"))
DEEPSPEC = Path("external/DeepSpec-005e03b81cec38b7da6399833d609ee89a2587f2")
DSPARK = Path("checkpoints/dspark_qwen3_8b_block7")
LAYERS = (1, 9, 17, 25, 33)
OFFSETS = (0, 12, 32, 128, 256, 512, 1024)
STEP = 7


def load_sources(paths):
    all_rows, receipts = {}, []
    for path in paths:
        rows, info = input_rows([path])
        if set(rows) & all_rows.keys():
            raise ValueError(f"Duplicate trajectory identities in {path}")
        all_rows.update(rows)
        receipts.extend(info)
    return list(all_rows.values()), receipts


def choose(rows, split, count, tag):
    domains = {name: [] for name in sorted({r["domain"] for r in rows if r["split"] == split})}
    for row in rows:
        if row["split"] == split and len(row["output_ids"]) >= MIN_TEACHER_OUTPUT_TOKENS:
            domains[row["domain"]].append(row)
    ranked = [sorted(items,key=lambda r:sha256(f"{tag}/{r['id']}".encode()).digest())
              for items in domains.values()]
    total = 0
    for i in range(max(map(len,ranked),default=0)):
        for stream in ranked:
            if i < len(stream):
                yield stream[i]
                total += 1
                if count and total == count:
                    return


def target_replay(capture, rows, pad, *, timings=None):
    ids, mask = pad_tokens([row["consumed"] for row in rows], pad, "cuda")
    pos = (mask.cumsum(1)-1).clamp_min(0)
    if timings is not None:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
    final, _ = capture.forward(ids, mask, pos, cached=False)
    if timings is not None:
        end.record()
        timings.append((start, end, sum(len(r["consumed"]) for r in rows), ids.numel()))
    for i,row in enumerate(rows):
        n = len(row["consumed"])
        middle = [layer[i,-n:] for layer in capture.features]
        yield row, final[i,-n:], middle


def target_replay_resource_report(timings):
    if timings:
        timings[-1][1].synchronize()
    return dict(batches=len(timings),
                target_forward_gpu_seconds=sum(start.elapsed_time(end) for start, end, _, _ in timings) / 1000,
                consumed_tokens=sum(actual for _, _, actual, _ in timings),
                padded_tokens=sum(padded for _, _, _, padded in timings))


def pca(data, rank):
    data=data.float()
    mean=data.mean(0)
    if min(data.shape) < rank:
        raise ValueError(f"Only {tuple(data.shape)} calibration dimensions for rank {rank}")
    _,_,basis=torch.pca_lowrank(data-mean,q=min(rank+16,min(data.shape)),niter=2,center=False)
    return dict(mean=mean,basis=basis[:,:rank].contiguous())


def fit_context(capture, rows, pad, rank, args):
    samples=[[] for _ in LAYERS]
    ids=[]
    for group in bucket(rows,args.token_budget,args.batch):
        for row, _, hidden in target_replay(capture,group,pad):
            keep=torch.linspace(0,len(hidden[0])-1,min(144,len(hidden[0])),device="cuda").long().unique()
            for collection, layer in zip(samples,hidden,strict=True):
                collection.append(layer[keep].cpu())
            ids.append(row["id"])
    basis=[]
    for rows in samples:
        data=torch.cat(rows).cuda()
        basis.append({k:v.cpu() for k,v in pca(data,rank).items()})
    return dict(layers=list(LAYERS), context_maps=basis, training_ids=ids, rows=sum(map(len,samples[0])))


def official_dspark():
    sys.path.insert(0,str(DEEPSPEC.resolve(strict=True)))
    from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel

    model=Qwen3DSparkModel.from_pretrained(DSPARK,local_files_only=True,dtype=torch.bfloat16,
                                           attn_implementation="sdpa").eval().to("cuda")
    if (tuple(model.target_layer_ids)!=LAYERS or model.block_size!=STEP
        or model.config.markov_head_type!="vanilla" or model.markov_head is None
        or model.confidence_head is None or model.lm_head.weight.shape!=(151936,4096)):
        raise ValueError("DSpark model differs from the pinned Qwen3-8B block-7 checkpoint")
    return model


def anchor_geometry(row, device, training_extra=0):
    all_ids=torch.tensor(row["input_ids"]+row["output_ids"],device=device)
    generated=len(row["output_ids"])
    origin=len(row["input_ids"])
    offsets=[j for j in OFFSETS if j+1 < generated]
    if training_extra and row["split"]=="train":
        import random
        rng=random.Random(int(sha256(row["id"].encode()).hexdigest()[:16],16))
        used=set(offsets)
        for start,stop in ((1,33),(33,128),(128,512),(512,generated-1)):
            possible=[x for x in range(start,min(stop,generated-1)) if x not in used]
            if possible:
                offsets.extend(rng.sample(possible,min(training_extra,len(possible))))
        offsets.sort()
    anchors=torch.tensor([origin+j for j in offsets],device=device)
    step=torch.arange(STEP,device=device)
    indices=anchors[:,None]+step
    legal=indices+1 < len(all_ids)
    previous=all_ids[indices.clamp_max(len(all_ids)-1)]
    truth=all_ids[(indices+1).clamp_max(len(all_ids)-1)]
    return offsets, anchors, legal, previous, truth


def parallel_hidden(model, observations, anchors, anchor_tokens, fused_observations=None):
    """Official fixed block geometry with only already consumed target rows visible."""
    device=anchors.device
    context_len=observations.shape[1]
    context=torch.arange(context_len,device=device)
    steps=torch.arange(STEP,device=device)
    n=len(anchors)
    block=torch.arange(n,device=device).repeat_interleave(STEP)
    proposal_pos=(anchors[:,None]+steps).reshape(-1)
    allowed_context=context[None,:] < anchors[block,None]
    allowed=torch.cat((allowed_context,block[:,None]==block[None,:]),dim=1)
    embeddings=model.embed_tokens(torch.where(steps[None,:]==0, anchor_tokens[:,None],model.mask_token_id).flatten()[None])
    positions=torch.cat((context,proposal_pos))[None]
    mask=torch.zeros_like(allowed,dtype=embeddings.dtype).masked_fill(~allowed,torch.finfo(embeddings.dtype).min)[None,None]
    if fused_observations is None:
        values=model._forward_backbone(position_ids=positions,noise_embedding=embeddings,
                                       target_hidden_states=observations,attention_mask=mask)
    else:
        values=embeddings
        rotary=model.rotary_emb(values,positions)
        for layer in model.layers:
            values=layer(hidden_states=values,target_hidden_states=fused_observations,attention_mask=mask,
                         position_ids=positions,position_embeddings=rotary,use_cache=False)
        values=model.norm(values)
    return values.reshape(n,STEP,-1)


def sparse_support(logits, top):
    values, ids=logits.topk(top,dim=-1)
    return dict(ids=ids.int().cpu(), logits=values.cpu(),
                normalizer=torch.logsumexp(logits.float(),dim=-1).cpu())


def greedy_from_base(model, base, initial):
    proposals, supported = [], []
    previous=initial
    for k in range(STEP):
        scores=model.markov_head.apply_step_logits(base[:,k],token_ids=previous,hidden_states=None)
        proposals.append(scores.argmax(-1))
        supported.append(scores)
        previous=proposals[-1]
    return torch.stack(proposals,1),torch.stack(supported,1)


def accepted(proposals, truth, valid):
    return (proposals.eq(truth)&valid).cumprod(1).sum(1)


def observation_row(model,target,row,final,layers,context_maps,basis,top,keep_states,training_extra=0,
                    teacher_latent=None):
    offsets, anchors, legal, previous, truth=anchor_geometry(row,final.device,training_extra)
    inherited=row.get("inherited_output_tokens",0)
    if inherited and (row["split"]!="train" or inherited<0
                      or inherited+row["original_prompt_length"]!=len(row["input_ids"])):
        raise ValueError(f"Invalid verified training continuation offset for {row['id']}")
    raw=torch.cat(layers,dim=-1)[None]
    hidden=parallel_hidden(model,raw,anchors,previous[:,0])
    base=model.compute_logits(hidden)
    proposal, free_logits=greedy_from_base(model,base,previous[:,0])
    forced=model.markov_head.apply_step_logits(base,token_ids=previous,hidden_states=None)
    pos=(anchors[:,None]+torch.arange(STEP,device=final.device)).clamp_max(len(final)-1)
    teacher=target.lm_head(final[pos])
    weights=teacher.argmax(-1)
    confidence=[]
    for k in range(STEP):
        last=previous[:,0] if k==0 else proposal[:,k-1]
        confidence.append(model.predict_confidence_step(hidden[:,k],last).reshape(len(anchors)))
    context=torch.stack([((x.float()-p["mean"])@p["basis"]).bfloat16()
                         for x,p in zip(layers,context_maps,strict=True)],dim=-2)
    record=dict(id=row["id"], document=row["document"], domain=row["domain"],split=row["split"],
                prompt_length=len(row["input_ids"]),tokens=torch.tensor(row["consumed"],dtype=torch.int32),
                context=context.cpu(), z=project_hidden(basis,final).bfloat16().cpu(),
                anchors=anchors.cpu(), offsets=torch.tensor(offsets)+inherited,
                previous=previous.int().cpu(), truth=truth.int().cpu(),
                valid=legal.cpu(),aligned=(weights.eq(truth)&legal).cpu(), draft_proposal=proposal.int().cpu(),
                draft_forced=sparse_support(forced,top), draft_free=sparse_support(free_logits,top),
                draft_confidence=torch.stack(confidence,1).float().cpu(), target=sparse_support(teacher,top))
    if teacher_latent is not None and row["split"]=="train":
        D,center=teacher_latent
        record["draft_latent"]=((hidden.float()-center)@D).bfloat16().cpu()
    if not keep_states:
        return record,None,None
    center=model.hidden_norm(model.fc(raw))[0]
    sample_count=min(96,len(center))
    sample=torch.linspace(0,len(center)-1,sample_count,device=center.device).long().unique()
    return record,hidden.cpu(),center[sample].cpu()


def oracle(model, records, states, draft, ranks):
    hidden=torch.cat(states).cuda()
    previous=torch.cat([r["previous"][:,0] for r in records]).long().cuda()
    valid=torch.cat([r["valid"] for r in records]).cuda()
    truth=torch.cat([r["truth"] for r in records]).long().cuda()
    offset=torch.cat([r["offsets"] for r in records]).cuda()
    original=torch.cat([r["draft_proposal"] for r in records]).cuda()
    m=draft["mean"].cuda()
    D=draft["basis"].cuda()
    w=model.lm_head.weight
    bias=F.linear(m[None],w.float()).squeeze(0).bfloat16()
    stats={}
    for rank in ranks:
        d=D[:,:rank].contiguous()
        E=d.bfloat16()
        P=(w.float()@d).bfloat16()
        pieces=[]
        for vector, first in zip(hidden.split(12),previous.split(12),strict=True):
            state=torch.matmul(vector-m.bfloat16(),E)
            draft_logits=F.linear(state,P,bias)
            pieces.append(greedy_from_base(model,draft_logits,first)[0])
        proposal=torch.cat(pieces)
        natural=accepted(proposal,truth,valid)
        reference=accepted(original,truth,valid)
        group={}
        for label,where in (("all",offset>=0),("late_128",offset>=128)):
            raw=reference[where].float().mean().item()
            projected=natural[where].float().mean().item()
            group[label]=dict(anchors=int(where.sum()),teacher_A=raw,projected_A=projected,
                              keep_A=projected/raw if raw else None,
                              teacher_first_agreement=proposal[where,0].eq(original[where,0]).float().mean().item(),
                              projected_survival=[(natural[where]>=j).float().mean().item() for j in range(1,STEP+1)])
        timings=[]
        for batch in (1,4,16):
            x=hidden[:batch].contiguous()
            functions={"official":lambda: F.linear(x,w),
                       "projected":lambda:F.linear((x-m.bfloat16())@E,P,bias)}
            for fn in functions.values():
                for _ in range(4):
                    fn()
            trials={name:[] for name in functions}
            for i in range(10):
                names=tuple(functions)
                for name in names if i%2==0 else reversed(names):
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    begin.record()
                    for _ in range(8):
                        functions[name]()
                    end.record()
                    end.synchronize()
                    trials[name].append(begin.elapsed_time(end)/8)
            from statistics import median
            timings.append(dict(batch=batch,median_ms={k:median(v) for k,v in trials.items()},samples=trials))
        stats[rank]=dict(groups=group,timing=timings)
        print("DSpark projected output",rank,group["all"],flush=True)
    return stats


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("generated",type=Path,nargs="*",default=SOURCES)
    cli.add_argument("--fit-context-count",type=int,default=80)
    cli.add_argument("--context-rank",type=int,default=256)
    cli.add_argument("--train-count",type=int,default=240)
    cli.add_argument("--dev-count",type=int,default=80)
    cli.add_argument("--top",type=int,default=64)
    cli.add_argument("--training-extra",type=int,default=0,help="Extra anchors per available training horizon band")
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--token-budget",type=int,default=8192)
    cli.add_argument("--ranks",type=int,nargs="+",default=[256,512,1024,2048])
    cli.add_argument("--context-basis",type=Path)
    cli.add_argument("--capture-only",action="store_true")
    cli.add_argument("--confirm-only",action="store_true")
    opt=cli.parse_args()
    if opt.confirm_only and (not opt.capture_only or not opt.context_basis):
        cli.error("Confirmation requires already frozen projections and only records new teacher observations")
    if opt.capture_only and opt.training_extra and not opt.context_basis:
        cli.error("Aligned draft coordinates require an existing training-only subspace")
    if min(opt.ranks)<1 or max(opt.ranks)>4096:
        cli.error("Invalid DSpark projection rank")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(552019)
    start=perf_counter()
    out=Path(os.environ["ROM_NEXT_RUN"])
    rows,receipts=load_sources(opt.generated)
    train=list(choose(rows,"train",opt.train_count,"training"))
    dev=list(choose(rows,"dev",opt.dev_count,"development"))
    groups={"confirm":list(choose(rows,"confirm",0,"confirmation"))} if opt.confirm_only else {"train":train,"dev":dev}
    if (opt.confirm_only and not groups["confirm"]) or (not opt.confirm_only and
        (not train or (not dev and not opt.capture_only))):
        raise ValueError("Missing actual eligible trajectories for the requested teacher split")
    config=json.loads((TARGET/"config.json").read_text())
    pad=config.get("pad_token_id") or 151643
    target=AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,dtype=torch.bfloat16,
                                                attn_implementation="sdpa").eval().to("cuda")
    capture=Capture(target,None,LAYERS)
    if opt.context_basis:
        ctx=torch.load(opt.context_basis,map_location="cpu",weights_only=True)
        if tuple(ctx["layers"])!=LAYERS:
            raise ValueError("Context map has different target layers")
    else:
        ctx=fit_context(capture,list(choose(train,"train",opt.fit_context_count,"POD")),pad,opt.context_rank,opt)
    context_path=out/"target_context_basis.pt"
    if opt.context_basis:
        copyfile(opt.context_basis,context_path)
    else:
        save_output(context_path,ctx)
    context_maps=[{k:v.cuda() for k,v in layer.items()} for layer in ctx["context_maps"]]
    basis=to_basis_device(torch.load(PHASE4/"basis.pt",map_location="cpu",weights_only=True,mmap=True),"cuda")
    dspark=official_dspark()
    teacher_coordinates=None
    coordinates_sha=None
    if opt.capture_only and opt.training_extra and not opt.confirm_only:
        basis_file=opt.context_basis.with_name("dspark_drafter_basis.pt")
        coordinates=torch.load(basis_file,map_location="cpu",mmap=True,weights_only=True)["normalized_draft"]
        teacher_coordinates=(coordinates["basis"].cuda(),coordinates["mean"].cuda())
        coordinates_sha=file_digest(basis_file)
    counts, reports, reservoirs=Counter(), {}, {}
    replay_timings = []
    for label, chosen in groups.items():
        stats=[]; records=[]; states=[]; context_rows=[]
        for group in bucket(chosen,opt.token_budget,opt.batch):
            for row,final,layers in target_replay(capture,group,pad,timings=replay_timings):
                record,draft,context=observation_row(dspark,target,row,final,layers,context_maps,basis,opt.top,
                                                      keep_states=not opt.capture_only,training_extra=opt.training_extra,
                                                      teacher_latent=teacher_coordinates)
                records.append(record)
                if not opt.capture_only:
                    states.append(draft)
                    context_rows.append(context)
                counts[label]+=1
                stats.append([record["valid"].sum().item(),record["aligned"].sum().item(),len(record["anchors"])])
                if counts[label]%32==0:
                    print(label,counts[label],"shared prefixes audited",flush=True)
        bundle=out/f"{label}-draft-teacher.pt"
        save_output(bundle,records)
        reports[label]=dict(trajectories=len(records), anchors=sum(m[2] for m in stats),
                            candidates=sum(m[0] for m in stats),aligned_target=sum(m[1] for m in stats),
                            file=str(bundle),sha256=file_digest(bundle))
        reservoirs[label]=(records,states,context_rows)
    capture.close()
    del target
    measurements,basis_hash={},None
    if not opt.capture_only:
        _, train_states, train_context=reservoirs["train"]
        heldout, heldout_states, _=reservoirs["dev"]
        draft_pod={k:v.cpu() for k,v in pca(torch.cat(train_states).flatten(end_dim=1).cuda(),max(opt.ranks)).items()}
        fused_pod={k:v.cpu() for k,v in pca(torch.cat(train_context).cuda(),max(opt.ranks)).items()}
        path=out/"dspark_drafter_basis.pt"
        save_output(path,dict(normalized_draft=draft_pod,fused_target_context=fused_pod,train_ids=[r["id"] for r in train],
                              head_weight_shape=list(dspark.lm_head.weight.shape)))
        measurements=oracle(dspark,heldout,heldout_states,draft_pod,opt.ranks)
        basis_hash=file_digest(path)
    save_json(out/"teacher_capture.json",dict(inputs=receipts, reports=reports, outcomes=measurements,
              target_layers=list(LAYERS), head_context_basis_sha256=file_digest(context_path),
              teacher_path=str(DSPARK.resolve()), teacher_config_sha256=file_digest(DSPARK/"config.json"),
              draft_basis_sha256=basis_hash, teacher_latent_basis_sha256=coordinates_sha,
              target_replay_resources=target_replay_resource_report(replay_timings),
              wall_s=perf_counter()-start,
              scope="Official DSpark block-7 offline on actual frozen-target prefixes. "
                    "Full target and drafter teacher probabilities are archived separately as sparse support plus true lognormalizer. "
                    "Only the non-padding, aligned target locations are eligible for target distribution distillation."))


if __name__ == "__main__":
    main()

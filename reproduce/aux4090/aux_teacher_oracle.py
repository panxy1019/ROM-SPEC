"""Evaluate the two exact public draft teachers on one independent verified trajectory bank."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from transformers import DynamicCache
from aux_target_bank import ROOT,LAYERS,digest
from stage_public_teachers import PIN

OFFSETS=(0,12,32,64,96)
STEPS=7
RANKS=(256,512,1024,2048)

def cases(row):
    source=torch.cat((row["initial"],row["generated"])).long().cuda()
    relative=[i for i in OFFSETS if i+1<len(row["generated"])]
    anchors=torch.tensor([row["prompt"]+i for i in relative],device="cuda",dtype=torch.long)
    offsets=torch.tensor(relative,device="cuda",dtype=torch.long)
    positions=anchors[:,None]+torch.arange(STEPS,device="cuda")
    legal=positions+1<len(source)
    previous=source[positions.clamp_max(len(source)-1)]
    truth=source[(positions+1).clamp_max(len(source)-1)]
    history=row["history"].flatten(1).cuda()[None]
    return source,offsets,anchors,legal,previous,truth,history

def parallel(model,history,anchors,initial,history_window=None):
    ctx_len=history.shape[1]
    position=torch.arange(ctx_len,device="cuda")
    block=torch.arange(len(anchors),device="cuda").repeat_interleave(STEPS)
    offsets=torch.arange(STEPS,device="cuda")
    after=(anchors[:,None]+offsets).flatten()
    visible=position[None]<anchors[block,None]
    if history_window is not None:
        visible &= position[None]>=anchors[block,None]-history_window
    allow=torch.cat((visible,block[:,None]==block[None,:]),dim=1)
    X=model.embed_tokens(torch.where(offsets[None]==0,initial[:,None],model.mask_token_id).flatten()[None])
    mask=torch.zeros_like(allow,dtype=X.dtype).masked_fill(~allow,torch.finfo(X.dtype).min)[None,None]
    all_pos=torch.cat((position,after))[None]
    return model._forward_backbone(position_ids=all_pos,noise_embedding=X,target_hidden_states=history,
                                  attention_mask=mask).reshape(len(initial),STEPS,-1)

def markov(model,base,anchor):
    outputs=[]
    for i in range(STEPS):
        current=model.markov_head.apply_step_logits(base[:,i],token_ids=anchor,hidden_states=None)
        anchor=current.argmax(-1)
        outputs.append(anchor)
    return torch.stack(outputs,1)

def recursive(model,source,history,anchors,truth,teacher_forced):
    prefix=DynamicCache()
    position=torch.arange(history.shape[1],device="cuda")[None]
    verified=model(hidden_states=history,input_ids=source[1:][None],position_ids=position,
                   past_key_values=prefix,use_cache=True,attention_mask=torch.ones_like(position))
    states,selected=[],[]
    for pos,words in zip(anchors.tolist(),truth,strict=True):
        lease=deepcopy(prefix)
        remove=lease.get_seq_length()-pos
        if remove<0:
            raise ValueError("Requested EAGLE anchor is outside the verified prefix cache")
        if remove:
            lease.crop(-remove)
        state=verified[:,pos-1:pos]
        h,chosen=[],[]
        for depth in range(STEPS):
            latent=model.norm(state)
            token=model.lm_head(latent).argmax(-1)
            h.append(latent[0,0])
            chosen.append(token.reshape(()))
            if depth+1<STEPS:
                word=words[depth] if teacher_forced else token
                state=model(hidden_states=state,input_ids=word.reshape(1,1),
                            position_ids=source.new_full((1,1),pos+depth),past_key_values=lease,use_cache=True)
        states.append(torch.stack(h))
        selected.append(torch.stack(chosen))
    return torch.stack(states),torch.stack(selected)

def cond_accept(proposal,truth,legal):
    return (proposal.eq(truth)&legal).cumprod(-1).sum(-1)

@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family",choices=("dspark","eagle"))
    args=cli.parse_args()
    start=perf_counter()
    name=next(key for key in PIN if key.startswith(args.family))
    verify=json.loads((ROOT/"official_teacher_aux_receipt.json").read_text())
    weights=ROOT/name/"model.safetensors"
    if digest(weights)!=PIN[name][1] or verify[name]["canonical_hf_revision"]!=PIN[name][0]:
        raise ValueError("The archived draft does not match the exact official teacher")
    bank=json.loads((ROOT/"target_bank_receipt.json").read_text())
    if tuple(bank["layers"])!=LAYERS:
        raise ValueError("Target auxiliary layers do not match")
    sys.path.insert(0,str((ROOT/"DeepSpec-pinned").resolve(strict=True)))
    if args.family=="dspark":
        from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel as Draft
    else:
        from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model as Draft
    model=Draft.from_pretrained(ROOT/name,local_files_only=True,dtype=torch.bfloat16,
                                attn_implementation="sdpa").cuda().eval()
    assert tuple(model.target_layer_ids)==LAYERS
    torch.manual_seed(814241)
    torch.set_float32_matmul_precision("high")
    training,dev=[],[]
    for split in ("train","development"):
        path=ROOT/f"target_bank_{split}.pt"
        if digest(path)!=bank["files"][split]["sha256"]:
            raise ValueError("An independently captured prefix archive changed")
        for i,row in enumerate(torch.load(path,mmap=True,map_location="cpu",weights_only=True)):
            source,offset,anchors,valid,previous,truth,features=cases(row)
            if not len(anchors):
                continue
            if args.family=="dspark":
                hidden=parallel(model,features,anchors,previous[:,0])
                official=None if split=="train" else markov(model,model.compute_logits(hidden),previous[:,0])
            else:
                hidden,_=recursive(model,source,features,anchors,truth,True)
                official=None if split=="train" else recursive(model,source,features,anchors,truth,False)[1]
            if split=="train":
                training.append(hidden[valid].cpu())
            else:
                dev.append(dict(id=row["id"],offset=offset.cpu(),truth=truth.cpu(),valid=valid.cpu(),
                                initial=previous[:,0].cpu(),official=official.cpu(),hidden=hidden.cpu()))
            if (i+1)%24==0:
                print(args.family,split,i+1,flush=True)
    fit=torch.cat(training).float().cuda()
    center=fit.mean(0)
    _,_,vectors=torch.pca_lowrank(fit-center,q=max(RANKS)+16,niter=2,center=False)
    width=model.lm_head.weight
    bias=(width.float()@center).to(width)
    W=width.float()
    outcome={}
    all_heads=torch.cat([m["hidden"] for m in dev]).cuda()
    initial=torch.cat([m["initial"] for m in dev]).cuda()
    truth=torch.cat([m["truth"] for m in dev]).cuda()
    legal=torch.cat([m["valid"] for m in dev]).cuda()
    offset=torch.cat([m["offset"] for m in dev]).cuda()
    original=cond_accept(torch.cat([m["official"] for m in dev]).cuda(),truth,legal)
    for rank in RANKS:
        D=vectors[:,:rank].contiguous()
        Wp=(W@D).to(width)
        guesses=[]
        for batch,tokens in zip(all_heads.split(24),initial.split(24),strict=True):
            z=(batch-center.to(batch))@D.to(batch)
            logits=z@Wp.T+bias
            guesses.append(markov(model,logits,tokens) if args.family=="dspark" else logits.argmax(-1))
        changed=cond_accept(torch.cat(guesses),truth,legal)
        for label,scope in (("all",offset>=0),("late64",offset>=64)):
            value,reference=(float(y[scope].float().mean()) for y in (changed,original))
            outcome.setdefault(str(rank),{})[label]=dict(anchors=int(scope.sum()),A_projected=value,A_official=reference,
                                                         retention=value/reference if reference else None)
        print(args.family,rank,outcome[str(rank)],flush=True)
    report=dict(family=args.family,official=verify[name],teacher_source="005e03b81cec38b7da6399833d609ee89a2587f2",
                train_positions=len(fit),development_prompts=len(dev),anchors=len(offset),outcomes=outcome,
                elapsed_seconds=perf_counter()-start,auxiliary_target_receipt_sha256=digest(ROOT/"target_bank_receipt.json"),
                scope="Same observed RTX 4090 target prompts and valid next-token labels. Official blocks compare "
                      "full-vocabulary draft projections with their intact verification-directed proposals. "
                      "The EAGLE projection is evaluated on the target path up to the first mismatch.")
    file=ROOT/f"{args.family}_teacher_oracle_4090.json"
    file.write_text(json.dumps(report,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

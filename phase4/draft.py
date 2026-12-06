"""Prefix-closed device plans under the established Q6 beam policy."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from phase4.latent_kv import BranchScratch, KV
from src.tensor_beam import _place_primary_chain_first


def beam(model, latent, pending, consumed_pos, committed, widths, *, depth=4, lanes=2,
         margin_limit=6., scratch=None):
    """The root is a target-known pending token. It is never counted as a drafted token."""
    b = len(pending)
    z, frame = model.step(latent[:, None], pending[:, None], consumed_pos[:, None]+1, committed)
    if model.predicted_cache:
        if scratch is None:
            scratch = BranchScratch(b, 1+depth*lanes, model.arch.layers, model.arch.kv_heads, model.head_dim,
                                    device=z.device, dtype=frame.key.dtype)
        scratch.reset()
        root = pending.new_zeros((b,1))
        scratch.write(root, root-1, frame)
    scores = torch.zeros((b,1),device=z.device,dtype=torch.float32)
    live = widths[:,None].gt(0)
    nodes, links, validity, work = [], [], [], []
    for step in range(1,depth+1):
        logit = model.logits(z).float()
        top, best = logit.topk(2,dim=-1)
        can_branch = top[...,0]-top[...,1] <= margin_limit
        candidate = scores.unsqueeze(-1) + (top - logit.logsumexp(-1,keepdim=True))
        allowed = torch.stack((live, live & can_branch),dim=-1)
        flat = candidate.masked_fill(~allowed, float("-inf")).flatten(1)
        scores, pick = flat.topk(min(lanes,flat.shape[1]),dim=-1)
        if pick.shape[1] < lanes:
            pad = lanes-pick.shape[1]
            scores = F.pad(scores,(0,pad),value=float("-inf"))
            pick = F.pad(pick,(0,pad),value=0)
        token = model.shortlist[best.flatten(1).gather(1,pick)]
        which = pick//2
        parents = torch.zeros_like(which) if step==1 else (step-2)*lanes+1+which
        valid = scores.isfinite()
        continues = valid & (widths[:, None] > step)
        work.append((live.sum(1),continues.sum(1)))
        nodes.append(token)
        links.append(parents)
        validity.append(valid)
        if step < depth:
            origin = z.gather(1,which[:,:,None].expand(-1,-1,z.shape[-1]))
            pos = (consumed_pos[:, None] + step+1).expand(-1,lanes)
            history = scratch.gather(parents,step) if model.predicted_cache else None
            z, frame = model.step(origin,token,pos,committed,history)
            if model.predicted_cache:
                number = (step-1)*lanes+1+torch.arange(lanes,device=z.device)[None,:].expand(b,-1)
                frame = KV(frame.key,frame.value,frame.position.masked_fill(~valid,-1))
                scratch.write(number,parents,frame)
        live = continues
    drafts = (widths>0).long() + sum(post for _,post in work[:-1])
    heads = sum(pre for pre,_ in work)
    table = torch.stack((torch.cat(nodes,1),torch.cat(links,1),torch.cat(validity,1).long()),dim=1)
    return torch.cat((table.flatten(1),torch.stack((drafts,heads),dim=1)),dim=1)


def trees(packed, pending, *, depth=4, lanes=2, cap=6):
    """Independent host implementation of Phase II primary-first cap for scoring."""
    n = depth*lanes
    plans = []
    for anchor, row in zip(pending.tolist(),packed.tolist(),strict=True):
        plan = SimpleNamespace(tokens=[anchor],parents=[-1])
        remap = {0:0}
        for i,(tok,parent,active) in enumerate(zip(row[:n],row[n:2*n],row[2*n:3*n],strict=True),1):
            if active:
                remap[i]=len(plan.tokens)
                plan.tokens.append(tok)
                plan.parents.append(remap[parent])
        _place_primary_chain_first(plan)
        del plan.tokens[cap:]
        del plan.parents[cap:]
        plans.append(plan)
    return plans


def accepted(plan, target, available, eos):
    p, n = 0, 0
    for out, valid in zip(target,available,strict=True):
        if not valid:
            break
        q = next((i for i in range(1,len(plan.tokens)) if plan.parents[i]==p and plan.tokens[i]==out),None)
        if q is None:
            break
        n+=1
        if out in eos:
            break
        p=q
    return n

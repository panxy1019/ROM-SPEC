"""Test whether a fixed last-verified latent improves matched-budget dynamics."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks import next_full_representations as f
from benchmarks.next_dynamics import HORIZON, SwiGLU
from benchmarks.next_rollout_decomposition import FIT
from benchmarks.paired_rom import file_digest, save_json

BASES = ("POD","LearnedLinear")


def update(rolling, token, anchor, affine, closure):
    features = torch.cat((rolling, token), dim=-1)
    res_features = torch.cat((features,anchor),dim=-1)
    return features @ affine[0] + affine[1] + closure(res_features)


def train(anchor_net, affine, latent, draws, labels, token_ids, embedding, head, bias):
    optimizer = torch.optim.AdamW(anchor_net.parameters(),lr=.0008)
    torch.cuda.synchronize()
    started = perf_counter()
    for batch, starts in enumerate(draws):
        anchor=latent[starts]
        state=anchor
        objective=0
        for i in range(1,HORIZON+1):
            where = starts+i
            state = update(state,embedding[token_ids[where]],anchor,affine,anchor_net)
            labels_i = labels[where]
            ce = F.cross_entropy(F.linear(state,head,bias),labels_i,reduction="sum",ignore_index=-100)
            ce /= labels_i.ne(-100).sum().clamp_min(1)
            objective += (ce+.15*F.mse_loss(state,latent[where]))/(i**.5)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(anchor_net.parameters(),2)
        optimizer.step()
        if batch==int(.7*len(draws)):
            optimizer.param_groups[0]["lr"] *= .35
    torch.cuda.synchronize()
    if not torch.isfinite(objective):
        raise ValueError("Anchor-aware fit diverged")
    return perf_counter()-started, float(objective.detach())


@torch.no_grad()
def evaluate(closure, model, data, embed, ids):
    anchor = (data["initial"]-model["mean"])@model["encoder"]
    state = anchor
    predictions = []
    for tokens in data["input"].T:
        state=update(state,embed[tokens],anchor,model["affine"],closure)
        logits = F.linear(state,model["head_weight"],model["head_bias"])
        predictions.append(ids[logits.argmax(-1)])
    prediction = torch.stack(predictions,dim=1)
    hit = prediction.eq(data["target"])
    prefix = hit.long().cumprod(dim=1).sum(dim=1)
    return dict(top1=float(hit.float().mean()),mean_prefix=float(prefix.float().mean()),
                hits_by_depth=hit.sum(dim=0).tolist(),prefix_counts=prefix.tolist(),
                predictions=prediction.tolist())


def comparisons(fits, controls, dev):
    results = []
    for anchor,data in dev.items():
        boot = f.resampling(data["tags"],88433+anchor)
        for basis in BASES:
            candidates = np.array([fits[(basis,s)]["anchors"][str(anchor)]["prefix_counts"] for s in f.SEEDS])
            refs = np.array([controls[(basis,s)]["anchors"][str(anchor)]["prefix_counts"] for s in f.SEEDS])
            delta=candidates-refs
            ci = np.quantile(delta.mean(axis=0)[boot].mean(axis=1),[.025,.975]).tolist()
            results.append(dict(anchor=anchor,basis=basis,candidate_prefix=float(candidates.mean()),
                                control_prefix=float(refs.mean()),delta=float(delta.mean()),
                                relative=float(delta.mean()/refs.mean()),ci95=ci,
                                gsm8k_delta=float(delta[:,:32].mean()),mbpp_delta=float(delta[:,32:].mean()),
                                seed_delta=delta.mean(axis=1).tolist()))
    return results


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    device=torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    source = json.loads((FIT/"summary.json").read_text())
    controls = {(r["basis"],r["seed"]):r for r in source["results"]
                if r["basis"] in BASES and r["dynamics"]=="RidgeClosure"}
    if len(controls)!=len(BASES)*len(f.SEEDS):
        raise ValueError("Missing a matched full-bank control")
    shared=torch.load(FIT/"shared.pt",map_location=device,weights_only=True)
    states,ledger,starts,window_hash,archive_receipts=f.full_state_bank(device)
    if window_hash!=source["window_ids_sha256"] or archive_receipts!=source["full_replay_sha256"]:
        raise ValueError("Window IDs or source archives changed")
    embedding=shared["embedding"]
    ids=shared["shortlist"]
    labels=torch.full((max(int(ledger["greedy"].max()),int(ids.max()))+1,),-100,
                      device=device,dtype=torch.long)
    labels[ids]=torch.arange(len(ids),device=device)
    labels=labels[ledger["greedy"]]
    dev=f.development(device)
    fits={}
    for (basis,seed),control in controls.items():
        path=FIT/f"{basis}-RidgeClosure-{seed}.pt"
        if file_digest(path)!=control["sha256"]:
            raise ValueError("A frozen control fit changed")
        model=torch.load(path,map_location=device,weights_only=True)
        latent=torch.cat([(block.float()-model["mean"])@model["encoder"] for block in states.split(8192)])
        draws=f.positions_for_training(starts,seed)
        rank=latent.shape[1]
        features=rank*2+embedding.shape[1]
        hidden=(control["closure_parameters"]-rank)//(2*features+rank+2)
        torch.manual_seed(seed)
        closure=SwiGLU(features,hidden,rank).to(device)
        elapsed,loss=train(closure,model["affine"],latent,draws,labels,ledger["token"],embedding,
                           model["head_weight"],model["head_bias"])
        anchors={str(a):evaluate(closure,model,d,embedding,ids) for a,d in dev.items()}
        checkpoint=out/f"{basis}-AnchorClosure-{seed}.pt"
        torch.save(dict(closure={k:v.cpu() for k,v in closure.state_dict().items()},
                        frozen_control_sha256=control["sha256"],hidden=hidden),checkpoint)
        fits[(basis,seed)]=dict(seed=seed,basis=basis,loss=loss,seconds=elapsed,hidden=hidden,
                               closure_parameters=sum(w.numel() for w in closure.parameters()),
                               control_parameters=control["closure_parameters"],anchors=anchors,
                               checkpoint_sha256=file_digest(checkpoint))
        save_json(out/"progress.json",list(fits.values()))
        print(basis,seed,round(elapsed,2),[x["mean_prefix"] for x in anchors.values()],flush=True)
    save_json(out/"summary.json",dict(window_ids_sha256=window_hash,
              control_summary_sha256=file_digest(FIT/"summary.json"),legal_windows=int(len(starts)),
              matched_source_draws=True,paired=comparisons(fits,controls,dev),results=list(fits.values())))


if __name__ == "__main__":
    main()

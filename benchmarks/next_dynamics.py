"""Three-seed matched nonlinear budget screen on the fixed v0 rank-128 basis."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.fit_rom import load_states
from benchmarks.next_oracle import ARCHIVE, ROM, development_rows
from benchmarks.next_output_metric import BANKS, PANEL, resampling
from benchmarks.paired_rom import file_digest, save_json
from src.rom import ROMSpec, SwiGLU

SEEDS = (98171, 98173, 98177)
STEPS, BATCH, HORIZON, HIDDEN = 420, 128, 4, 512
INITIAL = Path("artifacts/qwen-ridge.pt")
EVALS = {
    0: Path("results/raw/E3-Q8-dev-oracle-001/summary.json"),
    12: Path("results/raw/E3-Q8-dev-offset12-oracle-001/summary.json"),
}


def apply(z, embedding, net, affine):
    features = torch.cat((z,embedding),dim=-1)
    if net is None:
        return features @ affine[0] + affine[1]
    residual = net(features)
    return residual if affine is None else features @ affine[0] + affine[1] + residual


def train(net, affine, draws, z, token, label, w, b, embedding):
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0008)
    torch.cuda.synchronize()
    t0 = perf_counter()
    for i, starts in enumerate(draws):
        prediction = z[starts]
        objective = 0
        for depth in range(1,HORIZON+1):
            idx = starts+depth
            prediction = apply(prediction, embedding[token[idx]], net, affine)
            logits = F.linear(prediction,w,b)
            cross_entropy = F.cross_entropy(logits,label[idx],reduction="sum",ignore_index=-100)
            cross_entropy = cross_entropy / label[idx].ne(-100).sum().clamp_min(1)
            objective = objective+(cross_entropy+.15*F.mse_loss(prediction,z[idx]))/(depth**.5)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        optimizer.step()
        if i==int(.7*len(draws)):
            optimizer.param_groups[0]["lr"] *= .35
    torch.cuda.synchronize()
    if not torch.isfinite(objective):
        raise ValueError("A matching closure run diverged")
    return perf_counter()-t0, float(objective.detach())


def evaluations(rom):
    evaluated = {}
    for anchor, archive in BANKS.items():
        ref = json.loads(EVALS[anchor].read_text())
        if ref["archive_sha256"] != file_digest(archive):
            raise ValueError("Development state archive differs from the full-head reference")
        bank,path,consumed,valid,positions = development_rows(archive,PANEL)
        for true, prior in zip(positions, ref["eligible"]):
            if (true["problem"],true["depth"]) != (prior["problem"],prior["depth"]):
                raise ValueError("Development positions differ from the full-head reference")
        device = rom.basis.device
        target = torch.tensor([r["fp32_winner"] for r in ref["eligible"]],device=device).reshape(len(path),-1)
        state = rom.encode(bank["final"][path[:,0]].to(device))
        tags = [positions[i*target.shape[1]]["domain"] for i in range(len(path))]
        evaluated[anchor] = (state,consumed[:,1:].to(device),target,tags)
    return evaluated


@torch.no_grad()
def score(z, tokens, target, tags, embedding, ids, w, b, net, affine):
    results = []
    for depth, next_tokens in enumerate(tokens.T):
        z = apply(z,embedding[next_tokens],net,affine)
        results.append(ids[F.linear(z,w,b).argmax(-1)]==target[:,depth])
    correct = torch.stack(results,dim=1).cpu().numpy()
    prefix = np.cumprod(correct,axis=1).sum(axis=1)
    return dict(
        hits=int(correct.sum()), positions=correct.size, top1=float(correct.mean()),
        hits_by_depth=correct.sum(axis=0).tolist(), mean_prefix=float(prefix.mean()),
        math_prefix=float(prefix[np.array(tags)=="math"].mean()), code_prefix=float(prefix[np.array(tags)=="code"].mean()),
        prefix_counts=prefix.tolist())


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    rom = ROMSpec.load(ROM,device=device,dtype=torch.float32)
    initial = ROMSpec.load(INITIAL,device=device,dtype=torch.float32)
    for a in ("basis","feature_scale","latent_scale","center"):
        torch.testing.assert_close(getattr(rom,a),getattr(initial,a),atol=0,rtol=0)
    embedding = initial.embedding_lookup.detach()
    ids = rom.shortlist_ids(size=8192)
    w,b = rom._head(ids)
    train_bank = load_states(ARCHIVE)
    fit = train_bank["split"].eq(0)
    z = rom.encode(train_bank["final"][fit].to(device))
    token, seq, target = [train_bank[k][fit].long().to(device) for k in ("token","seq","greedy")]
    valid = seq[:-HORIZON].eq(seq[HORIZON:])
    starts = valid.nonzero().flatten()
    inv = torch.full((rom.head_weight.shape[0],),-100,dtype=torch.long,device=device)
    inv[ids] = torch.arange(len(ids),device=device)
    label = inv[target]
    edges = seq[1:].eq(seq[:-1])
    x = torch.cat((z[:-1][edges],embedding[token[1:][edges]]),dim=1)
    y = z[1:][edges]
    mu_x,mu_y = x.mean(0),y.mean(0)
    x,y = x-mu_x,y-mu_y
    t0 = perf_counter()
    coef = torch.linalg.solve(x.T@x+.001*torch.eye(x.shape[1],device=device),x.T@y)
    affine = (coef,mu_y-mu_x@coef)
    torch.cuda.synchronize()
    ridge_seconds = perf_counter()-t0
    eval_data = evaluations(rom)
    records = []
    for seed in SEEDS:
        rng = torch.Generator(device=device).manual_seed(seed)
        order = starts[torch.randperm(len(starts),generator=rng,device=device)]
        residual = torch.randint(len(starts),(STEPS*BATCH-len(order),),generator=rng,device=device)
        draws = torch.cat((order,starts[residual])).reshape(STEPS,BATCH)
        for method,add_affine in (("SwiGLU",False),("Ridge+SwiGLU",True)):
            torch.manual_seed(seed)
            net = SwiGLU(x.shape[1],HIDDEN,z.shape[1]).to(device)
            linear = affine if add_affine else None
            runtime,loss = train(net,linear,draws,z,token,label,w,b,embedding)
            checkpoint = out/f"{method}-{seed}.pt"
            torch.save(dict(state=net.cpu().state_dict(), affine=None if linear is None else [p.cpu() for p in linear]),
                       checkpoint)
            net.to(device)
            entry = dict(seed=seed,method=method,loss=loss,fit_seconds=runtime,
                         trainable_params=sum(v.numel() for v in net.parameters()), checkpoint_sha256=file_digest(checkpoint),
                         anchors={str(i):score(*obs,embedding,ids,w,b,net,linear) for i,obs in eval_data.items()})
            records.append(entry)
            print(seed,method,round(runtime,2),[(a,v["mean_prefix"]) for a,v in entry["anchors"].items()],flush=True)
    ridge = {str(i):score(*obs,embedding,ids,w,b,None,affine) for i,obs in eval_data.items()}
    paired = {}
    for anchor,(_,_,_,tags) in eval_data.items():
        by_method = {method:np.array([r['anchors'][str(anchor)]['prefix_counts'] for r in records if r['method']==method])
                     for method in ("SwiGLU","Ridge+SwiGLU")}
        delta = by_method["Ridge+SwiGLU"] - by_method["SwiGLU"]
        boot = resampling(tags,SEEDS[0]+anchor)
        ci = np.quantile(delta.mean(axis=0)[boot].mean(axis=1),[.025,.975]).tolist()
        paired[str(anchor)] = dict(ridge_minus_pure=float(delta.mean()),
                                   paired_problem_ci_conditional_on_seeds=ci,
                                   deltas_by_seed=delta.mean(axis=1).tolist())
    save_json(out/"summary.json",dict(
        phase="development_dynamics_screen", basis_sha256=file_digest(ROM), frozen_embedding_archive_sha256=file_digest(INITIAL),
        fit_archive_sha256=file_digest(ARCHIVE), windows=starts.numel(), transitions=int(edges.sum()), updates=STEPS,
        horizon=HORIZON, draws_per_seed=STEPS*BATCH, batch=BATCH, validation_anchors=list(eval_data),
        ridge_init_seconds=ridge_seconds, records=records, ridge=ridge, comparison=paired))


if __name__ == "__main__":
    main()

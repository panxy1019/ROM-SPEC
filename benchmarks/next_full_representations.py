"""Fit three rank-128 representations on the full replay bank and compare rollouts."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.fit_rom import load_frozen_head
from benchmarks.next_dynamics import EVALS, HIDDEN, INITIAL, SEEDS, score, train
from benchmarks.next_oracle import MODEL, ROM, development_rows
from benchmarks.next_output_metric import BANKS, PANEL, resampling
from benchmarks.paired_rom import file_digest, save_json, sha256
from benchmarks.upgrade_external_dense import BASE, ROWS, SHARDS, archive_identity, read, verify_plan_sources
from src.rom import ROMSpec, SwiGLU

RANK = 128
BATCH = 224
STEPS = 2600
DIRECTION_ROWS = 4096
METRIC_STRENGTH = 1.0
ARCHIVE = Path(__file__).resolve().parents[3] / "results/icml-upgrade/external"


def full_state_bank(device):
    provenance = json.loads((ARCHIVE/"replay_plan_receipt.json").read_text())
    verify_plan_sources(provenance, [BASE,ROM,*SHARDS])
    base = read(BASE)
    ledger, starts = archive_identity(base,[read(file) for file in SHARDS])
    identity = sha256(torch.stack((ledger["seq"][starts],starts),dim=1).numpy().tobytes())
    if identity != provenance["exact_window_ids_sha256"]:
        raise ValueError("The legal-window order differs from the frozen replay")
    fit = base["final"][base["split"].eq(0)]
    nrows, dimension = len(fit), fit.shape[1]
    states = torch.empty((ROWS,dimension),dtype=torch.bfloat16,device=device)
    states[:nrows].copy_(fit)
    sources = {}
    for i, original in enumerate(SHARDS):
        path = ARCHIVE/f"dense_full_state_{i}.pt"
        proof = json.loads(path.with_suffix(".json").read_text())
        digest = file_digest(path)
        if (proof["plan_sha256"] != provenance["plan_sha256"]
            or proof["archive_sha256"] != provenance["source_sha256"][str(original)]
            or digest != proof["sha256"]):
            raise ValueError(f"Full-state replay provenance failed for {path}")
        shard = read(path)["final"]
        if shard.dtype != torch.bfloat16 or list(shard.shape) != [proof["rows"],dimension]:
            raise ValueError(f"Full-state shape differs from its receipt: {path}")
        states[nrows:nrows+len(shard)].copy_(shard)
        nrows += len(shard)
        sources[str(path)] = digest
    assert nrows == ROWS and len(starts) == 533765
    return states, {key: ledger[key].to(device) for key in ("token","greedy","seq")},starts.to(device),identity,sources


def moments(states):
    n,d = states.shape
    mean = states.mean(dim=0,dtype=torch.float32)
    cov = torch.zeros(d,d,device=states.device,dtype=torch.float32)
    for block in states.split(8192):
        x = block.float() - mean
        cov.addmm_(x.T,x,alpha=1/n)
    return mean,cov


def pod_basis(cov):
    _, modes = torch.linalg.eigh(cov)
    return modes[:,-RANK:].flip(1).contiguous()


def output_metric(states, cov, weight, bias):
    rng = torch.Generator(device=states.device).manual_seed(28091)
    selected = torch.randperm(len(states),generator=rng,device=states.device)[:DIRECTION_ROWS]
    direction = []
    for indices in selected.split(64):
        top = F.linear(states[indices].float(),weight,bias).topk(2,dim=-1).indices
        direction.append(F.normalize(weight[top[:,0]]-weight[top[:,1]],dim=1))
    vectors = torch.cat(direction)
    spectrum, rotation = torch.linalg.eigh((vectors.T @ vectors)/len(vectors))
    scale = (1+METRIC_STRENGTH*states.shape[1]*spectrum.clamp_min(0)).sqrt()
    weighted_cov = scale[:,None]*(rotation.T@cov@rotation)*scale[None,:]
    basis = pod_basis(weighted_cov)
    encoding = rotation @ (scale[:,None]*basis)
    decoding = rotation @ (basis/scale[:,None])
    torch.testing.assert_close(encoding.T@decoding,torch.eye(RANK,device=states.device),atol=2e-4,rtol=2e-4)
    return encoding, decoding, sha256(selected.cpu().numpy().tobytes())


def positions_for_training(indices, seed):
    rng = torch.Generator(device=indices.device).manual_seed(seed)
    ordered = indices[torch.randperm(len(indices),generator=rng,device=indices.device)]
    rest = torch.randint(len(indices),(STEPS*BATCH-len(indices),),generator=rng,device=indices.device)
    return torch.cat((ordered,indices[rest])).view(STEPS,BATCH)


def fit_linear(states, mean, start_basis, rows, labels, w, offset, variance, seed):
    encoder = torch.nn.Parameter(start_basis.clone())
    decoder = torch.nn.Parameter(start_basis.clone())
    optimizer = torch.optim.AdamW([encoder,decoder],lr=8e-5)
    eye = torch.eye(RANK,device=states.device)
    starts = positions_for_training(rows,seed)
    torch.cuda.synchronize()
    t0 = perf_counter()
    for index, batch in enumerate(starts):
        x = states[batch].float()-mean
        z = x @ encoder
        reconstructed = z @ decoder.T
        logits = F.linear(z,w@decoder,offset)
        target = labels[batch]
        ce = F.cross_entropy(logits,target,reduction="sum",ignore_index=-100)
        ce /= target.ne(-100).sum().clamp_min(1)
        reconstruction = F.mse_loss(reconstructed,x)/variance
        consistency = (decoder.T@encoder-eye).square().sum()/RANK
        loss = ce + .15*reconstruction + .01*consistency
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([encoder,decoder],2)
        optimizer.step()
        if index==int(.7*STEPS):
            optimizer.param_groups[0]["lr"] *= .35
    torch.cuda.synchronize()
    if not torch.isfinite(loss):
        raise ValueError("The learned linear fit diverged")
    return encoder.detach(),decoder.detach(),perf_counter()-t0,float(loss.detach())


def development(device):
    result = {}
    for anchor, archive in BANKS.items():
        bank,path,consumed,valid,positions = development_rows(archive,PANEL)
        receipt = json.loads(EVALS[anchor].read_text())
        if receipt["archive_sha256"] != file_digest(archive):
            raise ValueError("Development archive changed since the full-head score")
        for ref, current in zip(receipt["eligible"],positions,strict=True):
            if (ref["problem"],ref["depth"]) != (current["problem"],current["depth"]):
                raise ValueError("Development archive positions differ from the oracle")
        targets = torch.tensor([r["fp32_winner"] for r in receipt["eligible"]],device=device).reshape(len(path),-1)
        tags = [positions[i*targets.shape[1]]["domain"] for i in range(len(path))]
        assert valid.all()
        result[anchor] = dict(initial=bank["final"][path[:,0]].float().to(device),
                              later=bank["final"][path[:,1:]].float().to(device),
                              input=consumed[:,1:].to(device), target=targets,tags=tags)
    return result


def ridge(z, embedding, tokens, seq):
    adjacent = seq[1:].eq(seq[:-1])
    x = torch.cat((z[:-1][adjacent],embedding[tokens[1:][adjacent]]),dim=1)
    y = z[1:][adjacent]
    mean_x,mean_y = x.mean(0),y.mean(0)
    x -= mean_x
    y -= mean_y
    coef = torch.linalg.solve(x.T@x+.001*torch.eye(x.shape[1],device=x.device),x.T@y)
    return coef, mean_y-mean_x@coef


def projected_training_state(states, mean, encoder, decoder, w):
    chunks = [((block.float()-mean)@encoder) for block in states.split(8192)]
    coords = torch.cat(chunks)
    scale = coords.square().mean(dim=0).sqrt().clamp_min(.0001)
    coords /= scale
    return coords,encoder/scale,decoder*scale,w@(decoder*scale)


def run_dynamics(out, name, kind, seed, code, decoder, mean, readout, bias, latent, draws, ledger, labels,
                 embedding, ids, evals, affine, basis_info):
    torch.manual_seed(seed)
    net = SwiGLU(latent.shape[1]+embedding.shape[1],HIDDEN,latent.shape[1]).to(latent.device)
    elapsed,loss = train(net,affine,draws,latent,ledger["token"],labels,readout,bias,embedding)
    record = dict(basis=name,dynamics=kind,seed=seed,fit_seconds=elapsed,loss=loss,
                  closure_parameters=sum(v.numel() for v in net.parameters()),basis_info=basis_info,anchors={})
    for anchor,data in evals.items():
        initial = (data["initial"]-mean)@code
        record["anchors"][str(anchor)] = score(initial,data["input"],data["target"],data["tags"],embedding,
                                              ids,readout,bias,net,affine)
        oracle_ids = ids[F.linear((data["later"]-mean)@code,readout,bias).argmax(-1)]
        record["anchors"][str(anchor)]["oracle_top1"] = float(oracle_ids.eq(data["target"]).float().mean())
    dest = out/f"{name}-{kind}-{seed}.pt"
    torch.save(dict(encoder=code.cpu(),decoder=decoder.cpu(),mean=mean.cpu(),head_weight=readout.cpu(),
                    head_bias=bias.cpu(),net={k:v.cpu() for k,v in net.state_dict().items()},
                    affine=None if affine is None else [v.cpu() for v in affine]),dest)
    record["sha256"] = file_digest(dest)
    print(name,kind,seed,round(elapsed,2),
          [(anchor,round(result["mean_prefix"],3),round(result["oracle_top1"],3)) for anchor,result in record["anchors"].items()],
          flush=True)
    return record


def paired_evidence(records, evals):
    comparisons = [
        (("OutputMetric","RidgeClosure"),("POD","RidgeClosure")),
        (("LearnedLinear","RidgeClosure"),("POD","RidgeClosure")),
        (("OutputMetric","RidgeClosure"),("LearnedLinear","RidgeClosure")),
        (("POD","RidgeClosure"),("POD","PureClosure")),
    ]
    output = []
    for anchor,data in evals.items():
        boot = resampling(data["tags"],88433+anchor)
        for a,b in comparisons:
            values = []
            for basis,dynamics in (a,b):
                ordered = sorted((x for x in records if x["basis"]==basis and x["dynamics"]==dynamics),
                                 key=lambda r:r["seed"])
                assert [x["seed"] for x in ordered] == sorted(SEEDS)
                values.append(np.array([x["anchors"][str(anchor)]["prefix_counts"] for x in ordered]))
            delta = values[0]-values[1]
            obs = delta.mean(axis=0)[boot].mean(axis=1)
            output.append(dict(anchor=anchor,method=list(a),control=list(b),mean_paired_delta=float(delta.mean()),
                               relative_to_control=None if not values[1].mean() else float(delta.mean()/values[1].mean()),
                               condition_on_fit_seeds_ci95=np.quantile(obs,[.025,.975]).tolist(),
                               first_32_gsm8k_delta=float(delta[:,:32].mean()),second_32_mbpp_delta=float(delta[:,32:].mean()),
                               per_seed_delta=delta.mean(axis=1).tolist()))
    return output


def main():
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    out = Path(os.environ["ROM_NEXT_RUN"])
    t0 = perf_counter()
    states, ledger, starts, window_hash, input_hashes = full_state_bank(device)
    initial = ROMSpec.load(INITIAL,device=device,dtype=torch.float32)
    embedding = initial.embedding_lookup.detach()
    ids = ROMSpec.load(ROM,device=device,dtype=torch.float32).shortlist_ids(size=8192)
    _, w_full, a_full = load_frozen_head(MODEL)
    w_full = w_full.to(device=device,dtype=torch.float32)
    a_full = None if a_full is None else a_full.to(device=device,dtype=torch.float32)
    w_short = w_full[ids]
    id_to_local = torch.full((len(w_full),),-100,device=device,dtype=torch.long)
    id_to_local[ids] = torch.arange(len(ids),device=device)
    labs = id_to_local[ledger["greedy"]]
    torch.cuda.synchronize()
    acquisition = perf_counter()-t0
    t0 = perf_counter()
    mean,cov = moments(states)
    shift = F.linear(mean,w_short,None if a_full is None else a_full[ids])
    pod = pod_basis(cov)
    torch.cuda.synchronize()
    basis_elapsed = perf_counter()-t0
    t0 = perf_counter()
    enc_metric,dec_metric,metric_rows = output_metric(states,cov,w_full,a_full)
    torch.cuda.synchronize()
    metric_elapsed = perf_counter()-t0
    del w_full, a_full
    evals = development(device)
    torch.save(dict(embedding=embedding.cpu(),shortlist=ids.cpu()),out/"shared.pt")
    records = []
    rows = torch.arange(len(states),device=device)
    for seed in SEEDS:
        # Every dynamics model sees exactly the same seeded windows within each fit seed.
        draws = positions_for_training(starts,seed)
        blin, dlin, seconds, basis_loss = fit_linear(
            states,mean,pod,rows,labs,w_short,shift,cov.diag().mean(),seed)
        for name, enc, dec, extras in (
            ("POD",pod,pod,dict(basis_seconds=basis_elapsed,gradient_parameters=0)),
            ("OutputMetric",enc_metric,dec_metric,dict(basis_seconds=basis_elapsed+metric_elapsed,gradient_parameters=0)),
            ("LearnedLinear",blin,dlin,dict(basis_seconds=basis_elapsed+seconds,gradient_parameters=2*pod.numel(),
                                         optimizer_loss=basis_loss)),
        ):
            lat,e,d,c = projected_training_state(states,mean,enc,dec,w_short)
            affine = ridge(lat,embedding,ledger["token"],ledger["seq"])
            options = [("RidgeClosure",affine)]
            if name=="POD":
                options.append(("PureClosure",None))
            for kind, dynamics in options:
                records.append(run_dynamics(out,name,kind,seed,e,d,mean,c,shift,lat,draws,ledger,labs,
                                            embedding,ids,evals,dynamics,extras))
                save_json(out/"progress.json",records)
    pairs = paired_evidence(records,evals)
    save_json(out/"summary.json",dict(
        cohort="development", rank=RANK, rows=ROWS, legal_windows=len(starts), window_ids_sha256=window_hash,
        full_replay_sha256=input_hashes, basis_sampling="one shuffled pass over all rows per seed before resampling",
        dynamics_sampling="one shuffled pass over all legal rollout starts per seed before resampling",
        fixed_embedding_sha256=file_digest(INITIAL), metric_fit_row_selection_sha256=metric_rows,
        metric_lambda=METRIC_STRENGTH, frozen_shortlist=len(ids), updates=STEPS, batch=BATCH,
        state_replay_audit_and_setup_seconds=acquisition, max_cuda_bytes=torch.cuda.max_memory_allocated(),
        seeds=list(SEEDS), results=records, paired=pairs))


if __name__ == "__main__":
    main()

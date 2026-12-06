"""Fit nested POD and capture real BF16 teacher support on observed SGLang prefixes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture, pad_tokens, save_output
from phase4.corpus import TARGET
from src.rom import ROMSpec

ORIGINAL = Path("artifacts/qwen-scaled.pt")
D0 = Path("results/raw/P3-R2-context-bank-001/bank.pt")
SIZES = (8192, 16384, 32768)
ANCHORS = (0, 12, 32, 128, 256, 512, 1024)
MAX_RANK = 512
TOPM = 128


def input_rows(paths):
    by_id, receipts = {}, []
    corpus_digest = set()
    for path in paths:
        receipt = json.loads(path.with_name("generation_receipt.json").read_text())
        if receipt["generated_sha256"] != file_digest(path):
            raise ValueError(f"Observed Native generation changed at {path}")
        corpus_digest.add(receipt["corpus_sha256"])
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        if set(receipt["included_ids"]) != {r["id"] for r in rows}:
            raise ValueError("The measured set differs from the generation manifest")
        for row in rows:
            if row["id"] in by_id:
                raise ValueError("Repeated trajectory across generation runs")
            # The last emitted token is pending (or EOS), not assigned a fake hidden row.
            row["consumed"] = [*row["input_ids"], *row["output_ids"][:-1]]
            by_id[row["id"]] = row
        receipts.append(dict(path=str(path), sha256=receipt["generated_sha256"]))
    if len(corpus_digest) != 1:
        raise ValueError("Data slices did not come from a single frozen D1 manifest")
    return by_id, receipts


def bucket(rows, token_budget, batch_size):
    group, cap = [], 0
    for row in sorted(rows, key=lambda x: (len(x["consumed"]), x["id"])):
        size = len(row["consumed"])
        if size > token_budget:
            raise ValueError("A trajectory exceeds the replay token budget")
        cap = max(cap, size)
        if group and (len(group) >= batch_size or (len(group)+1)*cap > token_budget):
            yield group
            group, cap = [], size
        group.append(row)
    if group:
        yield group


def observed(capture, rows, pad):
    ids, mask = pad_tokens([row["consumed"] for row in rows], pad, "cuda")
    positions = (mask.cumsum(1)-1).clamp_min(0)
    final, _ = capture.forward(ids, mask, positions, cached=False)
    return final


def project_hidden(basis, final, rank=None):
    r = rank or basis["max_rank"]
    w = basis["projection"]
    norm = (final.to(w["center"]) - w["center"]) / w["feature_scale"]
    return (norm @ w["basis"][:, :r]) / w["latent_scale"][:r]


def to_basis_device(fit, device):
    fit = fit.copy()
    fit["projection"] = {key: value.to(device) for key, value in fit["projection"].items()}
    fit["middle"] = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                     for key, value in fit["middle"].items()}
    return fit


@torch.inference_mode()
def fit_basis(model, rom, capture, train, middle, pad, args):
    rng = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    per_domain = []
    for domain in sorted({r["domain"] for r in train}):
        candidates = [x for x in train if x["domain"] == domain]
        ids = torch.randperm(len(candidates), generator=rng)[:args.fit_prompts//4]
        per_domain.extend(candidates[i] for i in ids.tolist())
    x, successor, token, count = [], [], [], 0
    for rows in bucket(per_domain,args.token_budget,args.batch):
        final = observed(capture,rows,pad)
        for i,row in enumerate(rows):
            p = len(row["input_ids"])-1
            n = len(row["consumed"])
            start = final.shape[1] - n
            span = n - p - 1
            if span < 1:
                continue
            offset = torch.randperm(span,generator=rng)[:48] + p
            j = offset.to(final.device) + start
            x.append(final[i,j].cpu())
            successor.append(final[i,j+1].cpu())
            token.extend(row["consumed"][k+1] for k in offset.tolist())
            count += len(j)
    f = torch.cat(x).cuda().float()
    g = torch.cat(successor).cuda().float()
    normalized = (f - rom.center) / rom.feature_scale
    original = rom.basis
    res = normalized - (normalized @ original) @ original.mT
    missing = MAX_RANK-rom.rank
    if len(f) < 2*missing:
        raise ValueError("Insufficient train-only calibration rows to extend original basis")
    _, _, trial = torch.pca_lowrank(res, q=missing+24, center=False, niter=2)
    trial = trial[:,:missing]
    trial = trial - original @ (original.mT @ trial)
    more, _ = torch.linalg.qr(trial,mode="reduced")
    sig = (res @ more).square().mean(0).clamp_min(1e-10).sqrt()
    projection = dict(center=rom.center, feature_scale=rom.feature_scale,
                      basis=torch.cat((original,more),1),
                      latent_scale=torch.cat((rom.latent_scale,sig)))
    fit = dict(max_rank=MAX_RANK, projection=projection, middle=middle,
               train_projection_ids=[r["id"] for r in per_domain], fit_transition_rows=count)
    z, y = project_hidden(fit,f), project_hidden(fit,g)
    e = rom.embedding_lookup[torch.tensor(token, device="cuda")]
    mix = {}
    for r in (256,512):
        inp, dst = torch.cat((z[:,:r],e),1), y[:,:r]
        u, v = inp.mean(0), dst.mean(0)
        a, b = inp-u, dst-v
        gram = a.mT @ a / len(a)
        gram.diagonal().add_(.002)
        matrix = torch.linalg.solve(gram, a.mT @ b / len(a))
        mix[r] = (matrix.cpu(), (v-u@matrix).cpu())

    frequency = torch.zeros(model.config.vocab_size, dtype=torch.long)
    for row in train:
        ids = torch.tensor(row["output_ids"], dtype=torch.long)
        frequency.scatter_add_(0,ids,torch.ones_like(ids))
    initial = rom.shortlist_ids(size=SIZES[0]).cpu()
    remaining = torch.argsort(frequency,descending=True,stable=True)
    remaining = remaining[~torch.isin(remaining,initial)]
    shortlist = torch.cat((initial,remaining[:SIZES[-1]-len(initial)])).cuda()
    # Only the projected head, not the high-dimensional LM head, is loaded by drafter.
    D = (rom.feature_scale[:,None]*more)*sig
    word = []
    for i, weight in enumerate(model.lm_head.weight.split(8192)):
        old = rom.head_weight[i*8192:(i+1)*8192]
        word.append(torch.cat((old,weight.float() @ D),1).to(torch.bfloat16).cpu())
    full = torch.cat(word)
    selected = full[shortlist.cpu()].float()
    selected[:,:rom.rank] = rom.head_weight[shortlist].cpu()
    fit.update(ridge=mix, shortlist=shortlist.cpu(), projected_vocab=selected,
               bias=rom.head_bias[shortlist].cpu(), full_projected_vocab=full,
               full_bias=rom.head_bias.cpu(), max_rank=MAX_RANK, sizes=SIZES,
               original_weight_sha256=file_digest(ORIGINAL),
               nested_basis_max_orth_error=float((projection["basis"].mT@projection["basis"]
                                                     -torch.eye(MAX_RANK,device="cuda")).abs().max()))
    return {**fit,"projection":{key:value.cpu() for key,value in projection.items()}}


def pack_trajectory(capture, fit, row, raw_final, layer_rows, prompt_history=256):
    device = raw_final.device
    n = len(row["consumed"])
    root = len(row["input_ids"])-1
    first = max(0,root+1-prompt_history)
    final = raw_final[first:]
    z = project_hidden(fit,final).bfloat16()
    middle = fit["middle"]
    mid = torch.stack([((features[first:].float() - mean) @ matrix).bfloat16()
                       for features, mean, matrix in zip(layer_rows,middle["mean"],middle["encoder"],strict=True)],
                      dim=1)
    emitted = torch.as_tensor(row["output_ids"], dtype=torch.int32, device=device)
    if len(emitted) != n-root:
        raise ValueError(f"Wrong target label shift at {row['id']}")
    count = len(z)
    prompt_rows = root-first
    top_ids = torch.full((count,TOPM),-1,device=device,dtype=torch.int32)
    top_logit = torch.zeros((count,TOPM),device=device,dtype=torch.bfloat16)
    full_lse = torch.zeros(count,device=device)
    short_lse = torch.zeros((count,len(SIZES)),device=device)
    short_top = torch.full((count,len(SIZES)),-1,device=device,dtype=torch.int32)
    replay_winner = torch.full((count,),-1,device=device,dtype=torch.int32)
    for t, block in enumerate(final[prompt_rows:].split(64)):
        sl = slice(prompt_rows+t*64,prompt_rows+t*64+len(block))
        raw = capture.model.lm_head(block)
        if raw.dtype != torch.bfloat16:
            raise ValueError("Teacher logits must be computed in frozen BF16")
        values, ids = raw.topk(TOPM,dim=-1)
        top_logit[sl], top_ids[sl] = values, ids.int()
        replay_winner[sl] = raw.argmax(-1).int()
        full_lse[sl] = raw.float().logsumexp(-1)
        restricted = raw.index_select(-1, fit["shortlist"].to(device))
        for j, s in enumerate(SIZES):
            logits = restricted[:,:s]
            short_lse[sl,j] = logits.float().logsumexp(-1)
            short_top[sl,j] = fit["shortlist"].to(device)[logits.argmax(-1)].int()
    winner = torch.cat((torch.full((prompt_rows,),-1,device=device,dtype=torch.int32),emitted))
    consumed = torch.as_tensor(row["consumed"][first:],dtype=torch.int32,device=device)
    position = torch.arange(first,n,dtype=torch.int32,device=device)
    return {k:v.cpu() for k,v in dict(z=z,layers=mid,token=consumed,position=position,winner=winner,
                   replay_winner=replay_winner,top_ids=top_ids,top_logit=top_logit,full_lse=full_lse,
                   short_lse=short_lse,short_top=short_top,distill=(winner>=0)&(winner==replay_winner)).items()}


@torch.inference_mode()
def extract(capture, fit, rows, out, pad, args):
    counters = Counter()
    files = []
    fit["shortlist"] = fit["shortlist"].cuda()
    for split in ("train","dev","confirm"):
        selected = [x for x in rows if x["split"] == split]
        for shard in range(0,len(selected),args.shard_prompts):
            chunks, rec, boundaries = [], [], [0]
            for group in bucket(selected[shard:shard+args.shard_prompts],args.token_budget,args.batch):
                final = observed(capture,group,pad)
                for i,row in enumerate(group):
                    length = len(row["consumed"])
                    block = pack_trajectory(capture,fit,row,final[i,-length:],
                                            [layer[i,-length:] for layer in capture.features],args.prompt_history)
                    chunks.append(block)
                    rec.append(dict(id=row["id"],group=row["document"],domain=row["domain"],
                                    prompt_length=len(row["input_ids"]),finish=row["finish_reason"],
                                    output_count=len(row["output_ids"]),
                                    inherited_output_tokens=row.get("inherited_output_tokens",0)))
                    boundaries.append(boundaries[-1]+len(block["z"]))
                    counters[f"{split}_prompts"] += 1
                    counters[f"{split}_positions"] += len(block["z"])
                    counters[f"{split}_greedy_labels"] += int((block["winner"]>=0).sum())
                    counters[f"{split}_kd_aligned"] += int(block["distill"].sum())
            path = out / f"{split}-{shard//args.shard_prompts:03d}.pt"
            save_output(path,dict(records=rec,boundaries=torch.tensor(boundaries),
                                   **{key:torch.cat([b[key] for b in chunks]) for key in chunks[0]}))
            files.append(dict(file=path.name, split=split, prompts=len(rec), rows=boundaries[-1],
                              bytes=path.stat().st_size))
            print(f"{split} shard {path.name}: cumulative {dict(counters)}",flush=True)
    return files, dict(counters)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("generated",type=Path,nargs="+")
    ap.add_argument("--basis",type=Path)
    ap.add_argument("--token-budget",type=int,default=8192)
    ap.add_argument("--batch",type=int,default=24)
    ap.add_argument("--fit-prompts",type=int,default=256)
    ap.add_argument("--shard-prompts",type=int,default=256)
    ap.add_argument("--prompt-history",type=int,default=256)
    ap.add_argument("--seed",type=int,default=66183)
    args = ap.parse_args()
    if args.prompt_history < 1:
        ap.error("At least one real prompt observation is required")
    started = perf_counter()
    out = Path(os.environ["ROM_NEXT_RUN"])
    by_id, receipts = input_rows(args.generated)
    rows = sorted(by_id.values(),key=lambda row:sha256(row["id"].encode()).digest())
    torch.set_float32_matmul_precision("high")
    base = ROMSpec.load(ORIGINAL,device="cuda",dtype=torch.float32)
    source = torch.load(D0,map_location="cpu",weights_only=True,mmap=True)
    middle = source["projection"]
    del source
    model = AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    capture = Capture(model,base,middle["layer_indices"])
    pad = model.generation_config.pad_token_id
    if pad is None:
        pad = model.config.eos_token_id
    if isinstance(pad,list):
        pad = pad[0]
    try:
        if args.basis is None:
            fit = fit_basis(model,base,capture,[r for r in rows if r["split"]=="train"],middle,int(pad),args)
            basis_path = out / "basis.pt"
            save_output(basis_path,fit)
            print(f"Fitted nested POD using {fit['fit_transition_rows']} real train positions",flush=True)
        else:
            basis_path = args.basis
            fit = torch.load(args.basis,map_location="cpu",weights_only=True,mmap=True)
            if fit["original_weight_sha256"] != file_digest(ORIGINAL):
                raise ValueError("Shared feature basis does not belong to the original ROM")
        files,counts = extract(capture,to_basis_device(fit,"cuda"),rows,out,int(pad),args)
    finally:
        capture.close()
    save_json(out/"bank_manifest.json",dict(inputs=receipts, counts=counts, files=files, basis_sha256=file_digest(basis_path),
        basis_path=str(basis_path), elapsed_seconds=perf_counter()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        topm=TOPM, shortlist_sizes=SIZES, layer_indices=middle["layer_indices"], prompt_history=args.prompt_history,
        semantics="winner is the Native emitted token. KD uses same-prefix masked replay only when BF16 replay winner agrees. Sparse support plus exact conditional tail at T=1."))
    print(f"Teacher replay complete: {counts}",flush=True)


if __name__ == "__main__":
    main()

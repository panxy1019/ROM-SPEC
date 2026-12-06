"""Separate rollout and output errors using saved full-bank fits on the same prefixes."""
import csv
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks import next_full_representations as f
from benchmarks.next_dynamics import HIDDEN, SwiGLU
from benchmarks.paired_rom import file_digest, save_json

FIT = Path("results/raw/E4-E5-Q8-full-bank-001")


def choices(y, ids, short_index, competitor, in_shortlist):
    dy = y.gather(-1, short_index.unsqueeze(-1)).squeeze(-1)
    dc = y.gather(-1, competitor.unsqueeze(-1)).squeeze(-1)
    return ids[y.argmax(-1)], (dy-dc).masked_fill(~in_shortlist, float("nan"))


def step(z, token_features, net, affine, include_closure):
    x = torch.cat((z,token_features),dim=-1)
    out = x @ affine[0] + affine[1] if affine is not None else torch.zeros_like(z)
    return out + net(x) if include_closure else out


def trace(seed, name, kind, device, embed, ids, rows, record):
    file = FIT/f"{name}-{kind}-{seed}.pt"
    if file_digest(file) != record["sha256"]:
        raise ValueError(f"Frozen fit has changed: {file}")
    model = torch.load(file,map_location=device,weights_only=True)
    enc, mean, w, b, affine = (model[key] for key in ("encoder","mean","head_weight","head_bias","affine"))
    net = SwiGLU(enc.shape[1]+embed.shape[1],HIDDEN,enc.shape[1]).to(device)
    net.load_state_dict(model["net"])
    results = []
    for anchor,data in rows.items():
        init = (data["initial"]-mean) @ enc
        exact = (data["later"]-mean) @ enc
        teacher = torch.cat((init[:,None],exact[:,:-1]),dim=1)
        u = embed[data["input"]]
        target = data["target"]
        exact_logits = F.linear(exact,w,b)
        lookup = torch.full((int(torch.maximum(ids.max(),target.max()))+1,),-1,dtype=torch.long,device=device)
        lookup[ids] = torch.arange(len(ids),device=device)
        index = lookup[target]
        covered = index.ge(0)
        index = index.clamp_min(0)
        best_two = exact_logits.topk(2).indices
        competitor = torch.where(best_two[...,0].eq(index),best_two[...,1],best_two[...,0])
        exact_winner, exact_margin = choices(exact_logits,ids,index,competitor,covered)
        single = step(teacher,u,net,affine,True)
        predictions = {"projection": exact, "reset_each_step": single}
        for label, use_net in (("rollout", True), ("linear_only", False)):
            if not use_net and affine is None:
                continue
            z = init
            states = []
            for at in range(u.shape[1]):
                z = step(z,u[:,at],net,affine,use_net)
                states.append(z)
            predictions[label] = torch.stack(states,dim=1)
        prefix = predictions["rollout"]
        reproduced = ids[F.linear(prefix,w,b).argmax(-1)].eq(target).long().cumprod(dim=1).sum(dim=1)
        if reproduced.tolist() != record["anchors"][str(anchor)]["prefix_counts"]:
            raise ValueError(f"The saved fit did not replay its source result for {name}/{kind}/{seed} anchor {anchor}")
        for label,z in predictions.items():
            winner, margin = choices(F.linear(z,w,b),ids,index,competitor,covered)
            offset = (margin-exact_margin).abs()
            rmse = (z-exact).square().mean(dim=-1).sqrt()
            for row,domain in enumerate(data["tags"]):
                for j in range(u.shape[1]):
                    results.append(dict(
                        anchor=anchor,seed=seed,basis=name,dynamics=kind,mode=label,prompt_row=row,domain=domain,
                        depth=j+1,covered=bool(covered[row,j]),hit=bool(winner[row,j]==target[row,j]),
                        projection_hit=bool(exact_winner[row,j]==target[row,j]),latent_rmse=float(rmse[row,j]),
                        pair_error=float(offset[row,j]) if covered[row,j] else None,
                        winner=int(winner[row,j]),target=int(target[row,j])))
    return results


@torch.inference_mode()
def main():
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    out = Path(os.environ["ROM_NEXT_RUN"])
    shared = torch.load(FIT/"shared.pt",map_location=device,weights_only=True)
    summary = json.loads((FIT/"summary.json").read_text())
    rows = f.development(device)
    results = []
    for rec in summary["results"]:
        results.extend(trace(rec["seed"],rec["basis"],rec["dynamics"],device,
                             shared["embedding"],shared["shortlist"],rows,rec))
    with (out/"position_rows.csv").open("w",newline="") as fh:
        writer = csv.DictWriter(fh,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    save_json(out/"receipt.json",dict(
        fit_summary_sha256=file_digest(FIT/"summary.json"),fit_shared_sha256=file_digest(FIT/"shared.pt"),
        csv_sha256=file_digest(out/"position_rows.csv"),position_rows=len(results),
        rollout_reproduced_four_fits_per_seed=True,
        reference="FP32 readout on archived same-prefix BF16 states",
        inputs="observed anchor token at every step. This is an offline rollout diagnostic, not an online acceptance measure.",
        competition="fixed per-position true winner vs exact projected best alternative; covered positions only",
        cohort="frozen development, two anchors, six depths, all three seeds"))
    print(f"Reproduced source fits and recorded {len(results)} per-position comparisons",flush=True)


if __name__ == "__main__":
    main()

"""Quantify the observed truncation of the training distribution within each shortlist."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase4.teacher_bank import SIZES, TOPM


def center(t):
    return dict(positions=int(t.numel()),mean=float(t.mean()),
                quantiles={str(p):float(torch.quantile(t,p)) for p in (.05,.5,.95)})


def inspect(stores,basis,stride):
    b=torch.load(basis,map_location="cpu",mmap=True,weights_only=True)
    order=torch.full((len(b["full_bias"]),),SIZES[-1],dtype=torch.long)
    order[b["shortlist"]]=torch.arange(len(b["shortlist"]))
    mass=defaultdict(list)
    recorded={}
    partitions={}
    for bank in stores:
        m=json.loads((bank/"bank_manifest.json").read_text())
        if m["basis_sha256"]!=file_digest(basis):
            raise ValueError("Teacher distribution and shortlist are not conditioned on the same support")
        for row in m["files"]:
            split=row["split"]
            if split=="confirm":
                continue
            f=bank/row["file"]
            raw=torch.load(f,map_location="cpu",mmap=True,weights_only=True)
            seen=raw["winner"]>=0
            eligible=(seen & raw["distill"]).nonzero().flatten()
            selected=eligible[::stride] if split=="train" else eligible
            recorded.setdefault(split,[0,0,0])
            sums=recorded[split]
            sums[0]+=int(seen.sum())
            sums[1]+=len(eligible)
            sums[2]+=len(selected)
            addresses=torch.searchsorted(raw["boundaries"][1:],selected,right=True)
            prompts=raw["records"]
            labels=sorted({r["domain"] for r in prompts})
            domain=torch.tensor([labels.index(r["domain"]) for r in prompts],dtype=torch.long)[addresses]
            offsets=raw["position"][selected]-torch.tensor([r["prompt_length"]-1 for r in prompts])[addresses]
            if min(offsets.tolist(),default=0)<0:
                raise ValueError("Found an impossible target position before generation began")
            ids=raw["top_ids"][selected]
            ranked=order[ids.clamp_min(0).long()]
            t=raw["top_logit"][selected].float()
            lse=raw["short_lse"][selected].float()
            choose={"all":torch.ones(len(selected),dtype=torch.bool),"late128":offsets>=128,
                    **{f"domain_{name}":domain==i for i,name in enumerate(labels)}}
            partitions[str(f)]=len(selected)
            true_tokens=raw["winner"][selected]
            for j,size in enumerate(SIZES):
                observable=(ids>=0)&(ranked<size)
                included=(t-lse[:,j,None]).exp().masked_fill(~observable,0.).sum(-1)
                if torch.any(included>1.00003):
                    raise ValueError("Conditional teacher mass exceeds one beyond arithmetic tolerance")
                tail=1-included.clamp(0.,1.)
                observed_winner_topm=(ids==true_tokens[:,None]).any(1)
                for group,mask in choose.items():
                    mass[split,size,group].append(torch.stack((tail[mask],observable.sum(-1)[mask].float(),
                                               (order[true_tokens[mask].long()]<size).float(),
                                               observed_winner_topm[mask].float()),dim=-1))
    result={}
    for (split,size,group),parts in mass.items():
        t=torch.cat(parts)
        if len(t):
            result.setdefault(split,{}).setdefault(size,{})[group]=dict(
                other_bucket=center(t[:,0]),known_bins_mean=float(t[:,1].mean()),
                winner_in_shortlist=float(t[:,2].mean()),replay_winner_in_stored_topm=float(t[:,3].mean()))
    return result,recorded,partitions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,nargs="+",required=True)
    p.add_argument("--basis",type=Path,required=True)
    p.add_argument("--train-stride",type=int,default=31)
    args=p.parse_args()
    points,counts,partitions=inspect(args.bank,args.basis,args.train_stride)
    out=Path(os.environ["ROM_NEXT_RUN"])/"teacher_mass.json"
    save_json(out,dict(top_m=TOPM,train_stride=args.train_stride,counts=counts,rows_sampled_by_shard=partitions,
                       basis_sha256=file_digest(args.basis),counts_order=["labeled","aligned","sampled_aligned"],
                       scope="Conditional BF16 teacher distributions at T=1, aligned winners only. All development rows and deterministic stride of training.",
                       statistics=points))
    print(counts,flush=True)
    for split,size in ((sp,s) for sp in points for s in SIZES):
        r=points[split][size]["all"]
        print(split,size,round(r["other_bucket"]["mean"],5),round(r["winner_in_shortlist"],5),flush=True)


if __name__=="__main__":
    main()

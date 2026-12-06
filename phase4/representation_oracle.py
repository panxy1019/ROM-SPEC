"""Same-path vocabulary and teacher-state oracle, with no learned continuation."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.paired_rom import file_digest, save_json
from phase4.indexed_bank import Bank, OFFSETS
from phase4.teacher_bank import SIZES


def denom_rates(hit, avail):
    assert hit.shape==avail.shape
    seq=np.logical_and.accumulate(hit,axis=1)
    n=avail.sum(axis=0)
    return dict(available=n.tolist(),
                top1=[float((hit[:,k]&avail[:,k]).sum()/x) if x else None for k,x in enumerate(n)],
                prefix=[float((seq[:,k]&avail[:,k]).sum()/x) if x else None for k,x in enumerate(n)])


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    bank=Bank([args.bank],"dev",rank=max(args.ranks),device=args.device)
    digest=file_digest(args.basis)
    if bank.basis_sha!=digest:
        raise ValueError("Mismatched train feature map and dev trajectories")
    basis=torch.load(args.basis,map_location="cpu",mmap=True,weights_only=True)
    a,f,avail=bank.roots(OFFSETS,8)
    rows=f[avail]
    unique,inverse=rows.unique(return_inverse=True)
    d=bank.d
    target=d["winner"][f]
    groups={"all":torch.ones_like(a,dtype=torch.bool)}
    groups["late_offsets_128plus"]=bank.from_root[a]>=128
    groups.update({f"offset_{k}":bank.from_root[a]==k for k in OFFSETS})
    topics=sorted({p["domain"] for p in bank.records})
    labels=torch.tensor([topics.index(row["domain"]) for row in bank.records],device=a.device)
    domain=labels[bank.trajectory[a]]
    groups.update({f"domain_{topic}":domain==i for i,topic in enumerate(topics)})

    def aggregate(hit):
        return {g:denom_rates(hit[m].cpu().numpy(),avail[m].cpu().numpy()) for g,m in groups.items()}

    def arrange(tok):
        h = torch.zeros_like(f)
        h[avail]=tok[inverse]
        return h.eq(target)&avail

    raw=dict(basis_sha256=digest,independent_dev_tasks=len(bank.records),distinct_score_positions=len(unique),
             scope="Same true Native prefixes. Teacher-state projection is a diagnosis, not an upper bound for task-trained latent predictors.",
             O0_target_full=aggregate(d["replay_winner"][f].eq(target)&avail),
             O1_target_short={s:aggregate(d["short_top"][f,i].eq(target)&avail) for i,s in enumerate(SIZES)},rank={})
    shortlist=basis["shortlist"].to(a.device)
    for s in SIZES:
        raw.setdefault("shortlist_coverage",{})[s]=aggregate(torch.isin(target,shortlist[:s])&avail)
    bias=basis["full_bias"].to(torch.device(args.device),torch.float32)
    for rank in args.ranks:
        W=basis["full_projected_vocab"][:,:rank].to(torch.device(args.device),torch.float32).contiguous()
        answers={s:[] for s in ("full",*SIZES)}
        for q in unique.split(args.batch):
            z=d["z"][q,:rank].float()
            full=F.linear(z,W,bias)
            answers["full"].append(full.argmax(-1))
            short=full.index_select(1,shortlist)
            for s in SIZES:
                answers[s].append(shortlist[short[:,:s].argmax(-1)])
        raw["rank"][rank]={s:aggregate(arrange(torch.cat(answers[s]))) for s in answers}
        for s in ("full",*SIZES):
            data=raw["rank"][rank][s]
            print(rank,s,[round(x or 0.,4) for x in (
                data["all"]["top1"][0],data["all"]["prefix"][7],
                data["late_offsets_128plus"]["top1"][0],data["late_offsets_128plus"]["prefix"][7])],flush=True)
        del W
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"oracle_depth.json",raw)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank",type=Path)
    p.add_argument("basis",type=Path)
    p.add_argument("--ranks",type=int,nargs="+",choices=(128,256,512),default=(128,256,512))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch",type=int,default=128)
    run(p.parse_args())


if __name__=="__main__":
    main()

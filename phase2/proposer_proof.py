"""Compare verifier metadata and check actual fixed-shape proposer graph replay."""

import argparse
import json
import os
from pathlib import Path
import random

import torch

from benchmarks.next_sglang_rom import ARCHIVE, tree_geometry
from benchmarks.paired_rom import save_json
from phase2.proposer import BUCKETS, CAPS, DrafterGraphs, compact_geometry
from src import tensor_beam
from src.rom import ROMSpec
from src.verify import _Proposal


def run_layout(device):
    rng = random.Random(67443)
    rows = 0
    for cap in CAPS:
        for batch in (1,3,8,16):
            plans, prefix = [], []
            for position in range(batch):
                n = rng.randrange(1,cap+1)
                parents = [-1] + [rng.randrange(i) for i in range(1,n)]
                plans.append(_Proposal([rng.randrange(99) for _ in range(n)],parents))
                prefix.append(rng.randrange(0,1024))
            expected = tree_geometry(plans,prefix,cap,device)
            actual = compact_geometry(plans,prefix,cap,device)
            assert all(torch.equal(a,b) for a,b in zip(expected,actual,strict=True))
            rows += batch*cap
    return rows


@torch.inference_mode()
def run_drafter(narrow=False):
    dev = torch.device("cuda:0")
    rom=ROMSpec.load(ARCHIVE,device=dev,dtype=torch.float32)
    weight,bias,shortlist=rom.prepare_head(rom.shortlist_ids(size=8192))
    eos=shortlist.new_empty(0)
    graph=DrafterGraphs(tensor_beam._roll)
    gen=torch.Generator(device=dev).manual_seed(44167)
    proof=[]
    for depth,lanes in (((4,2),(3,1)) if narrow else ((6,8),)):
        thresholds=torch.full((depth,),float("-inf"),device=dev)
        for bucket in BUCKETS:
            members=[n for n in sorted({bucket,max(1,bucket-1)}) if next(b for b in BUCKETS if n<=b)==bucket]
            for n in members:
                z=torch.randn((bucket,rom.rank),device=dev,generator=gen)
                anchors=torch.randint(len(rom.embedding_lookup),(bucket,),device=dev,generator=gen)
                widths=torch.zeros(bucket,device=dev,dtype=torch.long)
                widths[:n]=depth
                args=(weight,bias,shortlist,thresholds,eos,depth,lanes,6.)
                direct=tensor_beam._roll(rom,z,z,anchors,widths,*args)[:n]
                observed=graph(rom,z[:n],z[:n],anchors[:n],widths[:n],*args)
                if not torch.equal(observed,direct):
                    raise ValueError(f"Graph proposer disagrees with same-shape eager at {n}/{bucket}, depth {depth}, lanes {lanes}")
                proof.append(dict(active=n,bucket=bucket,depth=depth,lanes=lanes))
    return proof


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--narrow",action="store_true")
    args=parser.parse_args()
    device="cuda" if args.gpu else "cpu"
    data=dict(equal_metadata_query_rows=run_layout(device),
              same_shape_draft_graph=run_drafter(args.narrow) if args.gpu else None)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"proposer_proof.json",data)
    print(json.dumps(data),flush=True)


if __name__=="__main__":
    main()

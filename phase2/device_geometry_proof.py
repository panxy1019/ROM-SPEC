"""Compare exact tree geometry across varied inputs and time the qualified GPU path."""

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import time

import torch

from benchmarks.next_sglang_rom import ARCHIVE, tree_geometry
from benchmarks.paired_rom import save_json
from phase2.device_geometry import DevicePlans, geometry
from phase2.proposer import CAPS
from src.rom import ROMSpec
from src.tensor_beam import _place_primary_chain_first, _roll
from src.verify import _Proposal


def materialize(packed, anchors, depth, lanes, cap):
    size = depth * lanes
    trees = [_Proposal([token], [-1]) for token in anchors.tolist()]
    for row, tree in zip(packed.tolist(), trees, strict=True):
        indices = {0: 0}
        for slot, (token, parent, valid) in enumerate(zip(row[:size],row[size:2*size],row[2*size:3*size]), 1):
            if valid:
                indices[slot] = len(tree.tokens)
                tree.tokens.append(token)
                tree.parents.append(indices[parent])
        _place_primary_chain_first(tree)
        del tree.tokens[cap:]
        del tree.parents[cap:]
    return trees


def synthetic(rng, batch, depth, lanes, device):
    size = depth * lanes
    packed = torch.zeros((batch,size * 3 + 2),dtype=torch.long)
    span = [rng.randrange(0,1024) for _ in range(batch)]
    anchors = torch.arange(17,17+batch,device=device,dtype=torch.long)
    for r,row in enumerate(packed):
        active = [0] if r % 4 != 3 else []
        for step in range(depth):
            maximum = min(lanes,len(active)*2)
            count = maximum if r % 3 == 0 else rng.randint(0,maximum)
            slots = sorted(rng.sample(range(lanes),count))
            successors = rng.sample([p for p in active for _ in range(2)],count)
            active = []
            for local,parent in zip(slots,successors,strict=True):
                m = step * lanes + local
                row[m] = rng.randint(50,500)
                row[m+size] = parent
                row[m+2*size] = 1
                active.append(m+1)
    return packed.to(device),anchors,span


def compare(packed, anchors, span, depth, lanes, cap):
    paths = materialize(packed, anchors, depth, lanes, cap)
    device = packed.device
    plans = DevicePlans(packed, anchors, torch.tensor(span,device=device,dtype=torch.int32), depth, lanes)
    expected = tree_geometry(paths,span,cap,device)
    actual, ordered = geometry(plans,span,cap)
    for index, (a,b) in enumerate(zip(expected,actual,strict=True)):
        if not torch.equal(a,b):
            mismatch = (a!=b).flatten().nonzero()[0,0].item()
            raise ValueError(f"Q{cap} geometry array {index}, mismatch {mismatch} at B{len(paths)}xK{depth}xL{lanes}")
    count = int((ordered>=0).sum())
    assert count == sum(len(tree.tokens) for tree in paths)
    return plans, count


@torch.inference_mode()
def real_proof(out):
    from benchmarks.next_oracle import development_rows
    from benchmarks.next_output_metric import BANKS, PANEL

    device = torch.device("cuda")
    rom = ROMSpec.load(ARCHIVE,device=device,dtype=torch.float32)
    head, bias, vocab = rom.prepare_head(rom.shortlist_ids(size=8192))
    x = []
    for anchor, bank in sorted(BANKS.items()):
        states, paths, consumed, valid, _ = development_rows(bank,PANEL)
        if not valid.all():
            raise ValueError(f"Development material changed at {anchor}")
        # All contexts in this proof are artificial geometry stresses; only seeds and
        # anchor tokens come from the archived full-order trajectories.
        x.append((rom.encode(states["final"][paths[:,0]].to(device)), consumed[:,1].to(device,dtype=torch.long)))
    rows = []
    rng = random.Random(97363)
    for batch in (1,4,16):
        for cap, depth, lanes in ((4,3,1),(6,4,2),(8,6,8)):
            threshold = head.new_full((depth,), float("-inf"))
            empty = vocab.new_empty(0)
            exact = 0
            durations = {"reference": [], "resident": []}
            measure = []
            for latent, consumed in x:
                for start in range(0,len(latent),batch):
                    z, ids = latent[start:start+batch], consumed[start:start+batch]
                    valid = ids.new_full((len(z),),depth)
                    packed = _roll(rom,z,z,ids,valid,head,bias,vocab,threshold,empty,depth,lanes,6.)
                    span = [rng.randrange(120,952) for _ in range(len(z))]
                    plans, _ = compare(packed,ids,span,depth,lanes,cap)
                    measure.append((plans,span))
                    exact += len(z)
            for i, (plans,span) in enumerate((measure * 2)[:80]):
                def baseline():
                    return tree_geometry(materialize(plans.packed,plans.anchors,depth,lanes,cap),span,cap,device)
                def resident():
                    return geometry(plans,span,cap)
                calls = [("reference",baseline),("resident",resident)]
                if i % 2:
                    calls.reverse()
                for name, method in calls:
                    torch.cuda.synchronize()
                    t = time.perf_counter_ns()
                    method()
                    torch.cuda.synchronize()
                    durations[name].append((time.perf_counter_ns()-t)/1000)
            cell=dict(batch=batch,cap=cap,depth=depth,lanes=lanes,exact_real_rows=exact,
                      median_complete_us={k:statistics.median(v) for k,v in durations.items()},raw_us=durations)
            print({k:v for k,v in cell.items() if k!="raw_us"},flush=True)
            rows.append(cell)
    save_json(out/"device_geometry_real.json",dict(cells=rows,scope="Same packed draft to completed target geometry, including reference host transfer. Real latent/anchor, artificial prefix lengths."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",action="store_true")
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    rng=random.Random(89378)
    device=torch.device("cuda" if args.gpu else "cpu")
    shapes=((2,1,1),(3,1,2),(4,3,1),(6,4,2),(8,6,8),(12,6,2),(16,6,8),(28,6,8))
    if not args.gpu:
        shapes=shapes[::2]
    evidence=[]
    for cap,depth,lanes in shapes:
        assert cap in CAPS
        for batch in (1,3,16) if args.gpu else (1,3):
            packed,anchors,span=synthetic(rng,batch,depth,lanes,device)
            _,valid=compare(packed,anchors,span,depth,lanes,cap)
            evidence.append(dict(cap=cap,depth=depth,lanes=lanes,batch=batch,valid=valid))
    save_json(out/"device_geometry_synthetic.json",dict(backend=str(device),exact_cases=evidence))
    print(json.dumps(evidence),flush=True)
    if args.gpu:
        real_proof(out)


if __name__=="__main__":
    main()

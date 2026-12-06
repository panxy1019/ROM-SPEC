"""Compare committed ROM K/V reuse and exact re-encoding on actual held-out histories."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase4.draft import beam
from phase4.fit import base_and_basis
from phase4.indexed_bank import Bank, OFFSETS
from phase4.latent_kv import CommittedRing, KV
from phase4.qualify import new_model


def compare(model,bank,anchors,shape):
    depth,lanes,_=shape
    indices,positions=bank.history(anchors,model.arch.history)
    d=bank.d
    z=d["z"][indices].to(model.embed)
    encoded_layers=d["layers"][indices].to(model.embed)
    tokens=d["token"][indices]

    def rebuild():
        return model.encode_history(z,encoded_layers,tokens,positions)

    history=rebuild()
    # Keep the same arithmetic order in the comparison. The live ring can be
    # physically rotated since the visible positions travel with the K/V rows.
    batch=len(anchors)
    arch=model.arch
    ring=CommittedRing(batch+1,arch.history,arch.layers,arch.kv_heads,model.head_dim,
                       device=z.device,dtype=z.dtype)
    indexes=torch.arange(1,batch+1,device=z.device)
    ring.key[1:].copy_(history.key)
    ring.value[1:].copy_(history.value)
    ring.position[1:].copy_(history.position)

    def lookup():
        return KV(ring.key.index_select(0,indexes),ring.value.index_select(0,indexes),
                  ring.position.index_select(0,indexes))

    saved=lookup()
    for a,b in zip((history.key,history.value,history.position),(saved.key,saved.value,saved.position),strict=True):
        torch.testing.assert_close(a,b,rtol=0.,atol=0.)
    seed=d["z"][anchors].to(model.embed)
    pending=d["winner"][anchors]
    position=d["position"][anchors]
    widths=pending.new_full(pending.shape,depth)

    def proposal(prefix):
        return beam(model,seed,pending,position,prefix(),widths,depth=depth,lanes=lanes)

    torch.testing.assert_close(proposal(lookup),proposal(rebuild),rtol=0.,atol=0.)
    variants={"cached_history":lookup,"reencode_history":rebuild,
              "cached_proposal":lambda:proposal(lookup),"reencode_proposal":lambda:proposal(rebuild)}
    stream=torch.cuda.current_stream(device=z.device)
    graphs={}
    for name,method in variants.items():
        side=torch.cuda.Stream(device=z.device)
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            method()
            method()
        stream.wait_stream(side)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=side):
            result=method()
        graphs[name]=(graph,result)
    captured,out=graphs["cached_proposal"]
    captured.replay()
    torch.testing.assert_close(out,variants["cached_proposal"](),rtol=0.,atol=0.)
    measured={name:graph.replay for name,(graph,_) in graphs.items()}
    measured["eager_cached_proposal"]=variants["cached_proposal"]
    timed={name:[] for name in measured}
    names=list(measured)
    for i in range(7):
        for name in names if i%2==0 else names[::-1]:
            fn=measured[name]
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(32):
                fn()
            b.record()
            b.synchronize()
            timed[name].append(a.elapsed_time(b)/32)
    physical=sum(t[0].numel()*t.element_size() for t in (ring.key,ring.value,ring.position))
    return dict(batch=batch,kv_bytes_per_request=physical,kv_and_draft_packed_equal=True,
                weighted_visible_rows=int(positions.ge(0).sum()),timing={
                    name:dict(median_gpu_ms=median(t),trials_ms=t) for name,t in timed.items()})


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection",type=Path)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--basis",type=Path,required=True)
    args=p.parse_args()
    choice=json.loads(args.selection.read_text())["selected"]
    path=Path(choice["checkpoint"])
    if file_digest(path)!=choice["sha256"]:
        raise ValueError("The selected model bytes changed")
    base,basis=base_and_basis(args.basis)
    model,_=new_model(path,args.basis,base,basis)
    if not model.use_cache:
        raise ValueError("Committed-memory diagnostics require the final attention architecture")
    freq=model.frequency
    model.to(dtype=torch.bfloat16)
    model.frequency=freq
    bank=Bank([args.bank],"dev",rank=model.arch.rank,device="cuda")
    roots,_,_=bank.roots(OFFSETS,8)
    roots=roots[bank.from_root[roots]>=128]
    points=[compare(model,bank,roots[:B],choice["tree"]) for B in (1,4,16)]
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"cache_recompute.json",dict(
        selection_sha256=file_digest(args.selection),checkpoint_sha256=choice["sha256"],
        scope="Resident BF16 on identical verified inputs. Cache lookup/rebuild and proposal are compared within "
              "CUDA graphs. A separate paired interval measures the cached eager proposal on the same CUDA stream. "
              "Timed intervals include launch gaps. Incremental commit and target forward are outside this probe.",points=points))
    for point in points:
        print(point["batch"],{k:round(v["median_gpu_ms"],4) for k,v in point["timing"].items()},flush=True)


if __name__=="__main__":
    main()

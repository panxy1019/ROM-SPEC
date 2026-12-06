"""Apply the frozen ROM affine and SwiGLU through one packed input projection."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from benchmarks.next_sglang_rom import ARCHIVE
from benchmarks.paired_rom import file_digest, save_json
from src.rom import ROMSpec, SwiGLU


@triton.jit
def _packed_activation(in_ptr, shift_ptr, hidden_ptr, affine_ptr, rank: tl.constexpr,
                       width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    source = row * (rank + 2 * width)
    gate = tl.load(in_ptr + source + rank + cols, cols < width, other=0)
    value = tl.load(in_ptr + source + rank + width + cols, cols < width, other=0)
    gated = gate * tl.sigmoid(gate) * value
    tl.store(hidden_ptr + row * width + cols, gated, cols < width)
    base = tl.load(in_ptr + source + cols, cols < rank, other=0)
    shift = tl.load(shift_ptr + cols, cols < rank, other=0)
    tl.store(affine_ptr + row * rank + cols, base + shift, cols < rank)


class FusedTransition:
    def __init__(self, rom):
        if (rom.config["dynamics"]!="swiglu" or rom.requires_middle or rom.requires_history
                or not isinstance(rom.residual,SwiGLU) or rom.basis.dtype!=torch.float32):
            raise ValueError("The packed transition expects the original FP32 stateless SwiGLU ROM")
        self.rank = rom.rank
        self.width = rom.residual.down.in_features
        self.weight = torch.cat((rom.ridge_weight.T,rom.residual.up.weight)).contiguous()
        self.bias = torch.cat((rom.ridge_bias,rom.residual.up.bias)).contiguous()
        self.out_weight = rom.residual.down.weight.T
        self.out_bias = rom.residual.down.bias

    def __call__(self, rom, state, ema, tokens):
        features = torch.cat((state,rom.embedding_lookup.index_select(0,tokens)),dim=-1)
        projected = F.linear(features,self.weight,self.bias)
        nonlinear = projected.new_empty((len(state),self.width))
        affine = projected.new_empty((len(state),self.rank))
        _packed_activation[(len(state),)](projected,self.out_bias,nonlinear,affine,self.rank,self.width,
                                          triton.next_power_of_2(max(self.rank,self.width)),num_warps=4)
        state = torch.addmm(affine,nonlinear,self.out_weight)
        return state,state


def patch_frozen_worker(worker):
    original = worker.__init__

    def init(self,*args,**kwargs):
        original(self,*args,**kwargs)
        op = FusedTransition(self.rom)
        self.rom._advance = lambda state,ema,ids:op(self.rom,state,ema,ids)

    worker.__init__ = init


@torch.inference_mode()
def main():
    from src.tensor_beam import _roll
    from benchmarks.next_output_metric import BANKS
    from benchmarks.next_oracle import development_rows
    from benchmarks.next_output_metric import PANEL

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds",type=int,default=60)
    args=p.parse_args()
    if args.rounds < 3:
        p.error("Use at least three repetitions")
    device=torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    out=Path(os.environ["ROM_NEXT_RUN"])
    model=ROMSpec.load(ARCHIVE,device=device,dtype=torch.float32)
    origin=model._advance
    packed=FusedTransition(model)
    def replaced(z,memory,ids):
        return packed(model,z,memory,ids)
    head,bias,vocab=model.prepare_head(model.shortlist_ids(size=8192))
    thresholds=head.new_full((6,),float("-inf"))
    empty=vocab.new_empty(0)
    fitted=[]
    inputs=[]
    for anchor,source in sorted(BANKS.items()):
        states,paths,consumed,eligible,_=development_rows(source,PANEL)
        if not eligible.all():
            raise ValueError("Development state provenance differs")
        latent=model.encode(states["final"][paths[:,0]].to(device))
        ids=consumed[:,1].to(device,dtype=torch.long)
        a,_=origin(latent,latent,ids)
        b,_=replaced(latent,latent,ids)
        torch.testing.assert_close(a,b,rtol=1.e-4,atol=1.e-5)
        error=(a-b).abs().max()
        fitted.append(dict(anchor=anchor,rows=len(latent),max_abs_fp32=float(error)))
        inputs.append((latent,ids))
    stat=[]
    for n in (1,4,16):
        total=same=0
        samples={name:[] for name in ("unfused","fused")}
        stage={"unfused":origin,"fused":replaced}

        def call(impl, z, ids, width):
            model._advance=stage[impl]
            return _roll(model,z,z,ids,width,head,bias,vocab,thresholds,empty,6,8,6.)
        for latent,ids in inputs:
            width=ids.new_full((n,),6)
            for index in range(0,len(latent),n):
                z,t=latent[index:index+n],ids[index:index+n]
                orig=call("unfused",z,t,width)
                new=call("fused",z,t,width)
                same+=int((orig==new).all(dim=1).sum())
                total+=len(z)
            for method in samples:
                for _ in range(5):
                    call(method,latent[:n],ids[:n],width)
                torch.cuda.synchronize()
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                for _ in range(args.rounds):
                    wall=perf_counter()
                    start.record()
                    call(method,latent[:n],ids[:n],width)
                    end.record()
                    end.synchronize()
                    samples[method].append((start.elapsed_time(end)*1000,(perf_counter()-wall)*1.e6))
        stat.append(dict(batch=n, complete_tree_rows_identical=same, total_tree_rows=total,
                         median={key:dict(device_us=float(np.median(value,axis=0)[0]),
                                          host_completion_us=float(np.median(value,axis=0)[1]))
                                 for key,value in samples.items()}, raw=samples))
    save_json(out/"fusion_proof.json",dict(source_sha256=file_digest(ARCHIVE),numerical=fitted,cells=stat,
              scope="Same model, dtype and all development states. Timing measures complete six-depth proposal "
                    "including readout and selection. A disagreement is preserved for target verification diagnostics."))
    print(json.dumps([dict(batch=r["batch"], tree_matches=r["complete_tree_rows_identical"],
                          tree_rows=r["total_tree_rows"], median=r["median"]) for r in stat]),flush=True)


if __name__ == "__main__":
    main()

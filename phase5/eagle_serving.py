"""Deploy the trained recursive student on the unchanged full-visible-token tree verifier."""

from dataclasses import asdict
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from benchmarks.paired_rom import file_digest
from phase4.latent_kv import KV
from phase4.serving_runtime import Runtime, bytes_for
from phase5.students import Compact, Student


LOGGER=logging.getLogger(__name__)


def add_flags(parser):
    parser.add_argument("--phase5-eagle-student",type=Path)
    parser.add_argument("--phase5-eagle-basis",type=Path)
    parser.add_argument("--phase5-eagle-tree",type=int,nargs=3,metavar=("DEPTH","LANES","Q"),default=(5,1,6))


def configure(family,argv,env,receipt,args):
    env.pop("ROM_P5_EAGLE_CONTEXT",None)
    checkpoint=args.phase5_eagle_student
    if not checkpoint:
        if args.phase5_eagle_basis:
            raise ValueError("Provide the trained EAGLE student as well as its shared feature basis")
        return
    if family!="rom" or not args.phase5_eagle_basis or args.v3_checkpoint or args.checkpoint:
        raise ValueError("The compact EAGLE draft needs the ROM tree verifier and its own trained checkpoint")
    from phase2.proposer import CAPS
    from phase3.serving_deployment import set_option
    depth,lanes,q=args.phase5_eagle_tree
    if not 1<=depth<=8 or lanes not in (1,2) or q not in CAPS or q>depth*lanes+1:
        raise ValueError("Unsupported compact EAGLE tree")
    checkpoint=checkpoint.resolve(strict=True)
    basis=args.phase5_eagle_basis.resolve(strict=True)
    data=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=True)
    digest=file_digest(basis)
    if data["config"]["family"]!="eagle" or data["context_basis_sha256"]!=digest:
        raise ValueError("Mismatched trained recursive weights or target feature basis")
    env.update(ROM_V3_CHECKPOINT=str(checkpoint),ROM_P5_EAGLE_CONTEXT=str(basis),
               ROM_V3_GRAPH="1",ROM_PHASE2_DEPTH=str(depth),ROM_PHASE2_LANES=str(lanes))
    set_option(argv,"--speculative-num-draft-tokens",q)
    receipt["phase5_eagle_student"]=dict(architecture=data["config"],checkpoint_sha256=file_digest(checkpoint),
                                       basis_sha256=digest,history=data["training_history"],tree=[depth,lanes,q])


class Recursion(nn.Module):
    use_cache=True
    predicted_cache=True

    def __init__(self,student,history):
        super().__init__()
        self.student=student
        a=student.config
        self.arch=SimpleNamespace(kind="eagle",rank=a.rank,layers=a.layers,kv_heads=a.kv_heads,history=history)
        self.head_dim=a.rank//a.heads

    @property
    def embed(self):
        return self.student.token_source

    @property
    def shortlist(self):
        return self.student.ids

    def project(self,known,position):
        fused,caches=self.student.known(known,position)
        k=torch.stack([x[0].transpose(1,2) for x in caches],dim=2)
        v=torch.stack([x[1].transpose(1,2) for x in caches],dim=2)
        return fused,KV(k,v,position)

    def step(self,latent,token,absolute,committed,branch=None):
        batch,n=token.shape
        embedding=self.student.embed(token.flatten())
        hidden=latent.reshape(batch*n,-1)
        state=(hidden if self.student.config.eagle_shifted else hidden+embedding)[:,None]
        p=(absolute.reshape(-1)-1)[:,None]
        visible=(committed.position[:,None,:]>=0)&(committed.position[:,None,:]<absolute[:,:,None])
        visible=visible.flatten(0,1)
        parts_k,parts_v=[],[]
        for j,layer in enumerate(self.student.blocks):
            known=tuple(x[:,:,j].transpose(1,2).repeat_interleave(n,0) for x in (committed.key,committed.value))
            ancestry=None
            ancestry_valid=None
            if branch is not None:
                ancestry=tuple(x[:,:,:,j].flatten(0,1).transpose(1,2) for x in (branch.key,branch.value))
                ancestry_valid=(branch.position>=0)&(branch.position<absolute[:,:,None])
                ancestry_valid=ancestry_valid.flatten(0,1)
            state,records=layer(state,p,known,visible,self.student.frequency,ancestry,ancestry_valid,embedding=embedding[:,None])
            k,v=(x[:,:,-1].reshape(batch,n,self.arch.kv_heads,self.head_dim) for x in records)
            parts_k.append(k)
            parts_v.append(v)
        return state[:,0].reshape(batch,n,-1),KV(torch.stack(parts_k,2),torch.stack(parts_v,2),absolute)

    def logits(self,z):
        return self.student.head(self.student.final_norm(z))[...,:-1]


class StudentRuntime(Runtime):
    def __init__(self,worker,model,middle):
        super().__init__(worker,model,None,middle)
        self.latest=model.embed.new_zeros((self.pool.size+1,model.arch.rank))
        self.fused_rows=None

    def encode(self,hidden):
        # The next-state seed is set from the actual five captured layer rows after verification.
        return hidden.new_zeros((len(hidden),self.model.arch.rank))

    def extracted(self,index,expected):
        ids,final,layers=self.pending
        self.pending=None
        if len(ids)!=expected or len(final)!=expected or any(len(x)!=expected for x in layers):
            raise ValueError("The compressed EAGLE observations did not come from the verified forward")
        take=index.flatten()
        known=torch.cat([(x.index_select(0,take).float()-center)@P for x,center,P in
                         zip(layers,self.mean,self.encoder,strict=True)],dim=-1)
        known=known.reshape(*index.shape,-1).to(self.model.embed)
        return known,ids.index_select(0,take).reshape(index.shape),layers

    def observations(self,index,position,expected):
        known,_,_=self.extracted(index,expected)
        self.fused_rows,cache=self.model.project(known,position)
        return cache

    def prefill(self,requests,ends):
        super().prefill(requests,ends)
        slots=self.ring.position.new_tensor([req.req_pool_idx for req in requests])
        self.latest.index_copy_(0,slots,self.fused_rows[:,-1])
        self.fused_rows=None

    def commit(self,requests,before,after,accepted,cap):
        super().commit(requests,before,after,accepted,cap)
        slots=self.ring.position.new_tensor([req.req_pool_idx for req in requests])
        take=slots.new_tensor([b-a for a,b in zip(before,after,strict=True)]).cumsum(0)-1
        self.latest.index_copy_(0,slots,self.fused_rows[0].index_select(0,take))
        self.fused_rows=None

    def prepare(self,batch,prefix):
        from phase2.device_geometry import DevicePlans
        _,anchors,width,_=self.worker.prepare_inputs(batch,prefix)
        depth,lanes=self.worker.settings.depth,self.worker.settings.width
        leases=self.leases(batch.reqs,prefix)
        slots=anchors.new_tensor([lease.slot for lease in leases])
        z=self.model.student.root(self.latest.index_select(0,slots))
        if max(width):
            known=self.ring.read(leases)
            if self.model.student.config.eagle_shifted:
                cutoff=batch.seq_lens[:,None]-self.model.arch.history
                known=KV(known.key,known.value,known.position.masked_fill(known.position<=cutoff,-1))
            packed=self.replay(z,anchors,batch.seq_lens.long()-1,anchors.new_tensor(width),known)
        else:
            packed=anchors.new_zeros((len(anchors),3*depth*lanes+2))
        return DevicePlans(packed,anchors,batch.seq_lens,depth,lanes)


class ShiftedRuntime(StudentRuntime):
    """Cache EAGLE's shifted token/feature pairs only after their tokens are consumed."""

    def __init__(self,worker,model,middle):
        super().__init__(worker,model,middle)
        self.previous_at_starts=None

    def commit(self,requests,before,after,accepted,cap):
        count=[b-a for a,b in zip(before,after,strict=True)]
        slots=self.ring.position.new_tensor([req.req_pool_idx for req in requests])
        starts=slots.new_tensor(count).cumsum(0)-slots.new_tensor(count)
        self.previous_at_starts=(starts,self.latest.index_select(0,slots))
        try:
            super().commit(requests,before,after,accepted,cap)
        finally:
            self.previous_at_starts=None

    def observations(self,index,position,expected):
        known,token,raw=self.extracted(index,expected)
        student=self.model.student
        current=student.fuse(known)
        if self.previous_at_starts is None:
            previous_index=(index.flatten()-1).clamp_min(0)
            prior=torch.cat([(x.index_select(0,previous_index).float()-center)@weight
                            for x,center,weight in zip(raw,self.mean,self.encoder,strict=True)],dim=-1)
            previous=student.fuse(prior.reshape(*index.shape,-1).to(self.model.embed))
        else:
            starts,seeds=self.previous_at_starts
            previous=current.roll(1,dims=1)
            previous[0].index_copy_(0,starts,seeds)
        self.fused_rows=current
        layer=student.blocks[0]
        k,v=layer.keys(layer.inputs(previous,student.embed(token)),position-1,student.frequency)
        return KV(k.transpose(1,2).unsqueeze(2),v.transpose(1,2).unsqueeze(2),
                  position.masked_fill(position<=0,-1))


def setup(worker,checkpoint):
    archive=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=True)
    maps=Path(os.environ["ROM_P5_EAGLE_CONTEXT"])
    if file_digest(maps)!=archive["context_basis_sha256"]:
        raise ValueError("EAGLE training and serving feature coordinates differ")
    data=torch.load(maps,map_location="cpu",mmap=True,weights_only=True)
    alpha=Student(**archive["config"])
    embedding=worker.model_runner.model.get_input_embeddings().weight.detach()
    student=Compact(alpha,archive["state"]["ids"],embedding)
    frequency=student.frequency
    student.load_state_dict(archive["state"])
    student.to(device=worker.device,dtype=torch.bfloat16).eval()
    student.frequency=frequency.to(worker.device,dtype=torch.float32)
    model=Recursion(student,archive["training_history"]).eval()
    middle=dict(layer_indices=data["layers"],mean=torch.stack([r["mean"] for r in data["context_maps"]]),
                encoder=torch.stack([r["basis"] for r in data["context_maps"]]))
    runtime=(ShiftedRuntime if alpha.eagle_shifted else StudentRuntime)(worker,model,middle)
    runtime.arm="pod-eagle3"
    runtime.replay.emit(event="loaded",arm=runtime.arm,architecture=asdict(alpha),
          checkpoint_sha256=file_digest(checkpoint),parameter_bytes=bytes_for(student.parameters()),
          committed_ring_bytes=bytes_for((runtime.ring.key,runtime.ring.value,runtime.ring.position,runtime.latest)))
    LOGGER.info("ROM-Spec v4 compact EAGLE active rank=%s layers=%s",alpha.rank,alpha.layers)
    return runtime

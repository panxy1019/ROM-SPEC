"""Two-scale C2 attention over exact recent KV and bounded verified historical chunks."""

from dataclasses import dataclass

import torch
from torch import nn

from phase4.attention_rom import AttentionROM, LowDimRead, rope
from phase4.latent_kv import CommittedRing, KV


@dataclass(frozen=True)
class Memory:
    local: int = 192
    chunk: int = 64
    summaries: int = 16

    def __post_init__(self):
        if min(self.local,self.chunk,self.summaries) < 1:
            raise ValueError("Memory dimensions must be positive")


def expand_rows(x, values):
    return x.reshape(*x.shape,*(1,)*(values.ndim-x.ndim))


def averaged(key_sum,value_sum,count,end,frequency,dtype):
    mass=expand_rows(count.clamp_min(1),key_sum)
    key=rope(key_sum/mass,end,frequency).to(dtype)
    value=(value_sum/mass).to(dtype)
    return KV(key,value,end)


def summarize(known, config, frequency):
    position=known.position
    chunk=position.clamp_min(0)//config.chunk
    last=chunk.amax(dim=1,keepdim=True)
    usable=(position>=0)&(chunk>=last-config.summaries+1)
    slots=chunk%config.summaries
    key=rope(known.key.float(),-position,frequency)
    shape=(len(position),config.summaries,*key.shape[2:])
    indices=expand_rows(slots,key).expand_as(key)
    valid=expand_rows(usable,key)
    key_sum=key.new_zeros(shape).scatter_add(1,indices,key.masked_fill(~valid,0.))
    value_sum=key.new_zeros(shape).scatter_add(1,indices,known.value.float().masked_fill(~valid,0.))
    count=position.new_zeros(shape[:2]).scatter_add(1,slots,usable.long())
    end=position.new_full(shape[:2],-1).scatter_reduce(
        1,slots,position.masked_fill(~usable,-1),reduce="amax")
    return averaged(key_sum,value_sum,count,end,frequency,known.key.dtype)


class ChunkedRead(LowDimRead):
    def __init__(self,arch,memory):
        super().__init__(arch,with_ffn=True)
        self.history=memory.local
        self.local_slots=memory.local
        self.remote_gate=nn.Parameter(torch.zeros(arch.width))

    def forward(self,state,query_pos,committed,branch,level,frequencies):
        local=KV(committed.key[:,:self.local_slots],committed.value[:,:self.local_slots],
                 committed.position[:,:self.local_slots])
        output=super().forward(state,query_pos,local,branch,level,frequencies)
        batch,queries,width=state.shape
        q=self.query(self.query_norm(state)).reshape(batch,queries,self.heads,self.groups,self.head_dim)
        q=rope(q,query_pos,frequencies)
        remote=committed.position[:,self.local_slots:]
        key=committed.key[:,self.local_slots:,level].to(q)
        value=committed.value[:,self.local_slots:,level].to(q)
        mask=(remote[:,None]>=0)&(remote[:,None] < query_pos[:,:,None]-self.history)
        mask=mask[:,:,None,None,:]
        logits=torch.einsum("bnghd,btgd->bnght",q,key).float()*(self.head_dim**-.5)
        weights=logits.masked_fill(~mask,torch.finfo(torch.float32).min).softmax(-1)*mask
        remote_state=torch.einsum("bnght,btgd->bnghd",weights.to(q.dtype),value)
        return output+self.output(remote_state.reshape(batch,queries,width))*self.remote_gate.tanh().to(output)


class MultiScaleC2(AttentionROM):
    def __init__(self,base,arch,*,memory,teacher_basis,shortlist_count):
        if arch.kind!="transformer" or arch.history<memory.local:
            raise ValueError("Two-scale C2 requires the no-affine trained body and a real recent window")
        super().__init__(base,arch,teacher_basis=teacher_basis,shortlist_count=shortlist_count)
        self.memory=memory
        self.blocks=nn.ModuleList(ChunkedRead(arch,memory) for _ in range(arch.layers))

    def encode_observations(self,z,middle,token,position):
        return super().encode_history(z,middle,token,position)

    def encode_history(self,z,middle,token,position):
        raw=self.encode_observations(z,middle,token,position)
        local=KV(*(x[:,-self.memory.local:] for x in (raw.key,raw.value,raw.position)))
        return local.append(summarize(raw,self.memory,self.frequency))

    def load_c2(self, weights):
        found=self.load_state_dict(weights,strict=False)
        gates={f"blocks.{i}.remote_gate" for i in range(self.arch.layers)}
        if found.unexpected_keys or set(found.missing_keys) not in (set(),gates):
            raise ValueError(f"Incompatible C2 warm start: {found}")


class SummaryRing(CommittedRing):
    """Keep a small recent ring and per-generation FP32 accumulators for older chunks."""
    def __init__(self,slots,arch,memory,head_dim,frequency,*,device,dtype):
        super().__init__(slots,memory.local,arch.layers,arch.kv_heads,head_dim,device=device,dtype=dtype)
        self.geometry=memory
        self.frequency=frequency
        shape=(slots,memory.summaries,arch.layers,arch.kv_heads,head_dim)
        self.summary_key=torch.zeros(shape,device=device,dtype=torch.float32)
        self.summary_value=torch.zeros_like(self.summary_key)
        self.summary_end=torch.full(shape[:2],-1,device=device,dtype=torch.long)
        self.summary_count=torch.zeros_like(self.summary_end)

    def storage(self):
        return (self.key,self.value,self.position,self.summary_key,self.summary_value,
                self.summary_end,self.summary_count)

    def claim(self,slot,request):
        lease=super().claim(slot,request)
        self.summary_end[slot].fill_(-1)
        self.summary_count[slot].zero_()
        return lease

    def append_verified(self,leases,counts,starts,observed):
        config=self.geometry
        take, assignment, destinations, ends, counts_group, ids=[],[],[],[],[],[]
        offset=0
        for lease,count,start in zip(leases,counts,starts,strict=True):
            end=start+count
            first=(end-1)//config.chunk-config.summaries+1
            cursor=max(start,first*config.chunk)
            for lo in range(cursor,end):
                chunk=lo//config.chunk
                dest=lease.slot*config.summaries+chunk%config.summaries
                if not destinations or dest!=destinations[-1]:
                    destinations.append(dest)
                    ids.append(chunk)
                    counts_group.append(0)
                    ends.append(lo)
                i=len(destinations)-1
                ends[i]=lo
                counts_group[i]+=1
                assignment.append(i)
                take.append(offset+lo-start)
            offset+=count
        device=self.key.device
        selected=torch.tensor(take,device=device)
        group=torch.tensor(assignment,device=device)
        dst=torch.tensor(destinations,device=device)
        rows=observed.position.flatten().index_select(0,selected)
        k=observed.key.flatten(0,1).index_select(0,selected)
        v=observed.value.flatten(0,1).index_select(0,selected)
        key=self.summary_key.flatten(0,1)
        value=self.summary_value.flatten(0,1)
        seen=self.summary_end.flatten()
        mass=self.summary_count.flatten()
        previous=seen.index_select(0,dst)
        same=(previous>=0)&(previous//config.chunk==torch.tensor(ids,device=device))
        keep=expand_rows(same,key)
        old_k=key.index_select(0,dst).masked_fill(~keep,0.)
        old_v=value.index_select(0,dst).masked_fill(~keep,0.)
        key.index_copy_(0,dst,old_k.index_add_(0,group,rope(k.float(),-rows,self.frequency)))
        value.index_copy_(0,dst,old_v.index_add_(0,group,v.float()))
        seen.index_copy_(0,dst,torch.tensor(ends,device=device))
        mass.index_copy_(0,dst,mass.index_select(0,dst).masked_fill(~same,0)+torch.tensor(counts_group,device=device))

    @torch.no_grad()
    def commit(self,lease,observed,*,start,reset=False,validate=True):
        super().commit(lease,observed,start=start,reset=reset,validate=validate)
        if reset:
            self.summary_end[lease.slot].fill_(-1)
            self.summary_count[lease.slot].zero_()
        self.append_verified([lease],[observed.position.shape[-1]],[start],observed)

    @torch.no_grad()
    def commit_many(self,leases,counts,slots,observed,*,starts):
        super().commit_many(leases,counts,slots,observed,starts=starts)
        self.append_verified(leases,counts,starts,observed)

    def read(self,leases):
        local=super().read(leases)
        rows=torch.tensor([lease.slot for lease in leases],device=self.key.device)
        values=[x.index_select(0,rows) for x in (
            self.summary_key,self.summary_value,self.summary_count,self.summary_end)]
        return local.append(averaged(*values,self.frequency,self.key.dtype))

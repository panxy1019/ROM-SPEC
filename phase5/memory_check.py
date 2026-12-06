"""Prove online chunks reproduce a batched known prefix across resets and wraparound."""
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import save_json
from phase4.attention_rom import Architecture, LowDimRead
from phase4.latent_kv import KV
from phase5.multiscale import ChunkedRead, Memory, SummaryRing, summarize


def from_slice(known,start,end):
    return KV(*(v[:,start:end] for v in (known.key,known.value,known.position)))


def main():
    torch.manual_seed(4903)
    arch=Architecture(kind="transformer",rank=128,width=32,layers=2,ffn=64,
                      query_heads=4,kv_heads=2,history=20)
    memory=Memory(local=8,chunk=4,summaries=5)
    freq=10000.**(-torch.arange(0,8,2)/8)
    pos=torch.arange(53)[None].expand(2,-1).clone()
    keys=torch.randn(2,53,2,2,8).to(torch.bfloat16)
    vals=torch.randn_like(keys)
    original=KV(keys,vals,pos)
    ring=SummaryRing(3,arch,memory,8,freq,device="cpu",dtype=keys.dtype)
    leases=[ring.claim(1,"first"),ring.claim(2,"second")]
    end=[27,23]
    for i,lease in enumerate(leases):
        example=original.take(torch.tensor([i]))
        ring.commit(lease,from_slice(example,0,end[i]),start=0,reset=True)
    for increments in ((7,3),(1,6),(9,12),(6,5)):
        positions=[]; slots=[]; k=[]; v=[]
        before=end[:]
        for i,n in enumerate(increments):
            end[i]+=n
            positions.extend(range(before[i],end[i]))
            slots.extend([leases[i].slot]*n)
            k.append(keys[i,before[i]:end[i]])
            v.append(vals[i,before[i]:end[i]])
        joined=KV(torch.cat(k)[None],torch.cat(v)[None],torch.tensor(positions)[None])
        ring.commit_many(leases,increments,torch.tensor(slots),joined,starts=before)
    live=ring.read(leases)
    for i,stop in enumerate(end):
        known=from_slice(original.take(torch.tensor([i])),max(0,stop-arch.history),stop)
        remote=summarize(known,memory,freq)
        torch.testing.assert_close(live.position[i,memory.local:],remote.position[0],rtol=0,atol=0)
        torch.testing.assert_close(live.key[i,memory.local:],remote.key[0],rtol=0,atol=.004)
        torch.testing.assert_close(live.value[i,memory.local:],remote.value[0],rtol=0,atol=.004)
        assert live.position[i,:memory.local].sort().values.tolist()==list(range(stop-memory.local,stop))
    replacement=ring.claim(1,"replacement") if ring.owners[1] is None else None
    assert replacement is None
    ring.release(leases[0])
    replacement=ring.claim(1,"replacement")
    assert ring.read([replacement]).position.eq(-1).all()
    try:
        ring.read([leases[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("Prior generation retained access")
    plain=LowDimRead(arch,with_ffn=True).eval()
    plain.history=memory.local
    multi=ChunkedRead(arch,memory).eval()
    state=plain.state_dict()
    multi.load_state_dict({**state,"remote_gate":torch.zeros(arch.width)})
    query=torch.tensor(end)[:,None]
    x=torch.randn(2,1,arch.width)
    tail=KV(*(v[:,:memory.local] for v in (live.key,live.value,live.position)))
    torch.testing.assert_close(plain(x,query,tail,None,0,freq),multi(x,query,live,None,0,freq),rtol=0.,atol=0.)
    with torch.no_grad():
        multi.remote_gate.fill_(.5)
    altered=KV(live.key,live.value+100,live.position.clone())
    altered.position[:,memory.local:]=query+2
    output=multi(x,query,altered,None,0,freq)
    altered2=KV(live.key.clone(),altered.value.clone(),altered.position)
    altered2.key[:,memory.local:]+=10
    altered2.value[:,memory.local:]-=400
    torch.testing.assert_close(output,multi(x,query,altered2,None,0,freq),rtol=0.,atol=0.)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"summary_cache_invariants.json",
              dict(compared_prefixes=end,absolute_chunk_alignment=True,lease_reuse=True,
                   rejected_unverified_future=True,zero_gate_c2_equivalence=True))
    print("Verified chunk lifetime, wrapped KV, future masking and zero-gate C2",flush=True)


if __name__ == "__main__":
    main()

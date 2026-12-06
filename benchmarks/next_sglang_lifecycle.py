"""Optional scheduler and allocator probes for real request lifecycle validation."""
import json
import os
from pathlib import Path
from time import monotonic_ns


def emit(kind, **fields):
    record=dict(event=kind,ns=monotonic_ns(),pid=os.getpid(),**fields)
    with open(os.environ["ROM_NEXT_LIFECYCLE"],"a") as stream:
        stream.write(json.dumps(record,separators=(",",":"))+"\n")


def launch(original,scheduler,batch,*args,**kwargs):
    emit("scheduled", mode=batch.forward_mode.name, request_ids=[r.rid for r in batch.reqs],
         logical_lengths=None if batch.seq_lens_cpu is None else batch.seq_lens_cpu.tolist())
    return original(scheduler,batch,*args,**kwargs)


def finished(original,scheduler,batch,result):
    ret=original(scheduler,batch,result)
    emit("result",mode=batch.forward_mode.name,
         requests=[dict(id=r.rid,complete=r.finished(),allocated=r.kv_allocated_len,committed=r.kv_committed_len,
                        tokens=len(r.output_ids)) for r in batch.reqs])
    return ret


def kv_allocation(result, pool, need_size):
    if result is not None and result.numel():
        emit("kv_alloc",count=need_size,locs=result.tolist())


def kv_release(original,pool,free_index):
    deferred=not pool.is_not_in_free_group
    ret=original(pool,free_index)
    if free_index.numel() and not deferred:
        emit("kv_free",locs=free_index.tolist())
    return ret


def req_allocation(original,pool,reqs):
    is_new=[r.req_pool_idx is None for r in reqs]
    result=original(pool,reqs)
    if result is not None:
        for r,index,new in zip(reqs,result,is_new,strict=True):
            if new:
                emit("admitted",id=r.rid,slot=index)
    return result


def req_release(original,pool,req):
    previous=req.req_pool_idx
    result=original(pool,req)
    emit("retired",id=req.rid,slot=previous,complete=req.finished())
    return result


def register():
    if "ROM_NEXT_LIFECYCLE" not in os.environ:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    prefix="sglang.srt."
    hooks=(
        ("managers.scheduler.Scheduler.run_batch",launch,HookType.AROUND),
        ("managers.scheduler.Scheduler.process_batch_result",finished,HookType.AROUND),
        ("mem_cache.allocator.TokenToKVPoolAllocator.alloc",kv_allocation,HookType.AFTER),
        ("mem_cache.allocator.TokenToKVPoolAllocator.free",kv_release,HookType.AROUND),
        ("mem_cache.memory_pool.ReqToTokenPool.alloc",req_allocation,HookType.AROUND),
        ("mem_cache.memory_pool.ReqToTokenPool.free",req_release,HookType.AROUND),
    )
    for target,callback,kind in hooks:
        HookRegistry.register(prefix+target,callback,kind)


def check(path, expected):
    events=[json.loads(x) for x in Path(path).read_text().splitlines()]
    owner={}
    admissions=set()
    retired=set()
    allocated=set()
    peak=0
    new_during_decode=False
    request_sets=[]
    for row in events:
        kind=row["event"]
        if kind=="admitted":
            if row["slot"] in owner:
                raise ValueError("SGLang reused a request slot before retirement")
            new_during_decode |= bool(set(owner.values()) & expected and row["id"] in expected)
            owner[row["slot"]]=row["id"]
            admissions.add(row["id"])
        elif kind=="retired":
            if owner.pop(row["slot"],None)!=row["id"]:
                raise ValueError("Request slot retirement did not match its owner")
            if row["complete"]:
                retired.add(row["id"])
        elif kind in ("kv_alloc","kv_free"):
            slots=set(row["locs"])
            if len(slots)!=len(row["locs"]):
                raise ValueError("Duplicate live KV coordinates in a single allocator operation")
            if kind=="kv_alloc":
                if allocated & slots:
                    raise ValueError("An active KV slot was reused before free")
                allocated |= slots
            else:
                if not slots<=allocated:
                    raise ValueError("The runtime freed an untracked KV slot")
                allocated -= slots
        elif kind=="scheduled" and row["mode"]=="DECODE":
            ids=set(row["request_ids"]) & expected
            if ids:
                peak=max(peak,len(ids))
                request_sets.append(sorted(ids))
    if not expected<=admissions or not expected<=retired or not new_during_decode or peak<2:
        raise ValueError("Trace did not show independent admission, joint decode and complete retirement")
    changes=sum(a!=b for a,b in zip(request_sets,request_sets[1:]))
    if changes==0:
        raise ValueError("The active request set never changed between decode passes")
    if allocated or owner:
        raise ValueError("The isolated runtime ended with tracked requests or KV slots still live")
    return dict(events=len(events),admissions=len(admissions & expected),retirements=len(retired & expected),
                decode_peak=peak,decode_set_changes=changes,remaining_kv_slots=len(allocated))

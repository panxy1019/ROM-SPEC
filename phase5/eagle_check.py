"""Check training-time recurrence and online low-rank cache write order on the same tokens."""

import os
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.paired_rom import save_json
from phase4.draft import beam, trees
from phase4.latent_kv import KV
from phase5.eagle_serving import Recursion, ShiftedRuntime
from phase5.students import Compact, Student
from src.beam import BeamSettings


def live_pairs(student,features,position,tokens):
    layer=student.blocks[0]
    f=student.fuse(features)
    keys,values=layer.keys(layer.inputs(f,student.embed(tokens)),position,student.frequency)
    return KV(keys.transpose(1,2).unsqueeze(2),values.transpose(1,2).unsqueeze(2),position+1)


def check_verified_cache():
    """Feed mixed-length real rows and deliberately ignored branch rows through both frame contracts."""
    layers=(1,9,17,25,33)
    raw_width, reduced=16,7
    cfg=Student("eagle",32,1,4,2,len(layers)*reduced,eagle_shifted=True)
    student=Compact(cfg,torch.arange(63),torch.randn(64,50)).eval()
    history=8
    model=Recursion(student,history).eval()
    means=torch.randn(len(layers),raw_width)
    encoders=torch.randn(len(layers),raw_width,reduced)
    middle=dict(layer_indices=layers,mean=means,encoder=encoders)

    class Target:
        def __init__(self):
            self.model=SimpleNamespace(layers_to_capture=None)
            self.logits_processor=torch.nn.Identity()

        def set_dflash_layers_to_capture(self,ids):
            self.model.layers_to_capture=[i+1 for i in ids]

    target_mode=SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    before, after, cap=(9,5),(11,6),4
    prefix=[torch.randint(0,63,(n,)) for n in before]
    original=[torch.randn(n,len(layers),raw_width) for n in before]
    extra=torch.randn(len(before)*cap,len(layers),raw_width)
    fresh=torch.randint(0,63,(len(before)*cap,))
    accepted=torch.tensor((0,2,4))
    logits_features=torch.randn(len(fresh),raw_width)
    witnesses=[]
    for graph in (False,True):
        target=Target()
        if graph:
            target.set_dflash_layers_to_capture(layers)
        pool=SimpleNamespace(size=2,free=lambda _req: None)
        runner=SimpleNamespace(
            model=target, req_to_token_pool=pool, model_config=SimpleNamespace(hidden_size=raw_width),
            rom_graph_layers=layers if graph else (),
        )
        worker=SimpleNamespace(model_runner=runner,device=torch.device("cpu"),settings=BeamSettings(1,3,6.))
        runtime=ShiftedRuntime(worker,model,middle)
        requests=[SimpleNamespace(req_pool_idx=i+1,rid=f"case-{i}") for i in range(len(before))]
        past=torch.cat(original)
        runtime.pending=(torch.cat(prefix),torch.zeros(len(past),raw_width),list(past.unbind(1)))
        runtime.prefill(requests,before)
        revisions=list(extra.unbind(1))  # Ignored rows contain unrelated states.

        def verify(batch,is_verify):
            assert is_verify
            if graph:
                hidden=torch.cat((logits_features,*revisions),dim=-1)
            else:
                runtime.capture(None,(batch.input_ids,logits_features,None,target_mode,revisions))
                hidden=logits_features
            return SimpleNamespace(logits_output=SimpleNamespace(hidden_states=hidden))

        result=runtime.forward(SimpleNamespace(forward_batch_generation=verify),
                               SimpleNamespace(input_ids=fresh),is_verify=True)
        torch.testing.assert_close(result.logits_output.hidden_states,logits_features)
        runtime.commit(requests,before,after,accepted,cap)
        committed=runtime.ring.read(runtime.leases(requests,after))
        counts=[stop-start for start,stop in zip(before,after,strict=True)]
        for i,(stop,ids) in enumerate(zip(after,accepted.split(counts),strict=True)):
            full=torch.cat((original[i],extra[ids]))
            tokens=torch.cat((prefix[i],fresh[ids]))
            coordinates=torch.cat([(values-means[j])@encoders[j]
                                   for j,values in enumerate(full.unbind(1))],dim=-1)
            past=live_pairs(student,coordinates[None,:-1],torch.arange(stop-1)[None],tokens[None,1:])
            pos=past.position[0,-history:]
            actual_rows=pos.remainder(history)
            assert torch.equal(committed.position[i,actual_rows],pos)
            torch.testing.assert_close(committed.key[i,actual_rows],past.key[0,-len(pos):])
            torch.testing.assert_close(committed.value[i,actual_rows],past.value[0,-len(pos):])
            torch.testing.assert_close(runtime.latest[i+1],student.fuse(coordinates[-1:])[0])
        old=requests[0].rom_v3_lease
        pool.free(requests[0])
        # Preflight the same scheduler slot again, after cancelling/freeing its old request.
        replacement=SimpleNamespace(req_pool_idx=1,rid="replacement")
        runtime.pending=(prefix[1],torch.zeros(before[1],raw_width),list(original[1].unbind(1)))
        runtime.prefill([replacement],[before[1]])
        assert replacement.rom_v3_lease.generation!=old.generation
        try:
            runtime.ring.slot(old)
        except ValueError:
            pass
        else:
            raise AssertionError("A stale owner kept access to the recycled cache")
        witnesses.append(dict(frame="packed" if graph else "eager", accepted_paths=[2,1],
                              attempted_rows=len(fresh), same_verified_cache=True, stale_lease_rejected=True))
    return witnesses


@torch.inference_mode()
def main():
    torch.manual_seed(9231)
    cases=[]
    for shifted in (False,True):
        config=Student("eagle",32,1,4,2,35,eagle_shifted=shifted)
        student=Compact(config,torch.arange(63),torch.randn(64,50)).eval()
        runtime=Recursion(student,12).eval()
        history=torch.randn(3,12,35)
        positions=torch.arange(29,41).repeat(3,1)
        positions[2,:5]=-1
        start=positions[:,-1]+1
        prefix=torch.randint(0,63,positions.shape)
        pending=torch.randint(0,63,(3,))
        expected=student.propose(history,positions,start,pending,prefix)
        raw=student.fuse(history)
        if shifted:
            known=live_pairs(student,history[:,:-1],positions[:,:-1],prefix[:,:-1])
            valid=positions[:,:-1]>=0
            known=KV(known.key,known.value,known.position.masked_fill(~valid,-1))
        else:
            _,known=runtime.project(history,positions)
        seed=student.root(raw[:,-1])
        # Runtime tree uses the same pending token, latest target feature and immutable cache.
        tree=trees(beam(runtime,seed,pending,start-1,known,start.new_full(start.shape,7),
                        depth=7,lanes=1),pending,depth=7,lanes=1,cap=8)
        assert [plan.tokens[1:] for plan in tree]==expected.tolist()
        matched=student.forced(history,positions,start,torch.cat((pending[:,None],expected[:,:-1]),dim=1),
                               prefix)[0][...,:-1].argmax(-1)
        assert torch.equal(student.ids[matched],expected)
        cases.append(dict(shifted=shifted,real_sequence_slots=3,draft_steps=7,streaming_matches_training=True))
    lifetime=check_verified_cache()
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"checked.json",dict(cases=cases,verifier_frames=lifetime))
    print(cases,lifetime,flush=True)


if __name__=="__main__":
    main()

"""Tests for target-history/branch semantics, not timing benchmarks."""
from dataclasses import replace

import torch

from phase4.attention_rom import Architecture, AttentionROM, grow_closure
from phase4.draft import beam
from phase4.latent_kv import BranchScratch, CommittedRing, KV
from src.tensor_beam import _roll
from src.rom import ROMSpec, SwiGLU


def main():
    torch.manual_seed(3305)
    base = ROMSpec.load("artifacts/qwen-scaled.pt", device="cpu", dtype=torch.float32)
    a = Architecture(history=5)
    model = AttentionROM(base, a)
    z = torch.randn(2, 8, 128)
    layers = torch.randn(2, 8, 2, 32)
    ids = torch.arange(16).reshape(2, 8) + 1000
    absolute = torch.arange(7,15).expand(2,8)
    clean = model.encode_history(z, layers, ids, absolute)
    ring = CommittedRing(2, 5, 1, 2, 32, device="cpu", dtype=torch.float32)
    one, two = ring.acquire("one"), ring.acquire("two")
    for i, lease in enumerate((one, two)):
        observed = clean.take(torch.tensor([i]))
        ring.commit(lease, observed, start=7, reset=True)
    replay = ring.read([two, one])
    view = torch.tensor([1,0])
    state = z[view,-1]
    token = ids[view,-1]+37
    pos = absolute[view,-1]+1
    # Same observations, different physical slots/order, identical attending state.
    torch.nn.init.normal_(model.next_state.weight, std=.03)
    expected, _ = model.advance(state,token,pos,clean.take(view))
    actual, frame = model.advance(state,token,pos,replay)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    try:
        ring.commit(one, clean.take(torch.tensor([0])), start=0)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a noncontiguous commit")
    ring.release(one)
    successor = ring.acquire("one-new")
    assert successor.slot == one.slot
    assert ring.read([successor]).position.lt(0).all()
    try:
        ring.read([one])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an obsolete lease")

    # Two siblings consume different tokens at the same semantic position. A grandchild
    # should read its branch only even if the other sibling's cache is corrupted.
    scratch = BranchScratch(2, 4, 1, 2, 32, device="cpu", dtype=torch.float32)
    sibling_nodes = torch.tensor([[0,1],[0,1]])
    _, twin = model.step(state[:,None].expand(-1,2,-1), (token[:,None]+torch.arange(2)),
                         pos[:,None].expand(-1,2), replay)
    scratch.write(sibling_nodes, torch.full_like(sibling_nodes,-1), twin)
    own = sibling_nodes[:,:1]
    future = pos[:,None]+1
    query = token[:,None]+3
    before, _ = model.step(actual[:,None], query, future, replay, scratch.gather(own, 3))
    with torch.no_grad():
        scratch.key[:,1].fill_(123)
        scratch.value[:,1].fill_(235)
    after, _ = model.step(actual[:,None], query, future, replay, scratch.gather(own, 3))
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    scratch.reset()
    assert scratch.gather(own,3).position.lt(0).all()
    torch.testing.assert_close(ring.read([two]).position, replay.position[:1])

    # Zero adjustment reproduces the old ridge and closure, and C2 exactly matches
    # trainable parameter count while omitting the explicit frozen affine component.
    zero = AttentionROM(base,a)
    expected = base.predict(state,base.embedding_lookup[token],state)
    actual, _ = zero.advance(state,token,pos,replay)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    ar3 = AttentionROM(base,replace(a,kind="ar3",layers=2))
    control = AttentionROM(base,replace(a,kind="transformer",layers=2))
    assert sum(x.numel() for x in ar3.parameters()) == sum(x.numel() for x in control.parameters())
    pool=AttentionROM(base,replace(a,kind="pool"))
    assert pool.use_cache and pool.predicted_cache and sum(p.numel() for p in pool.parameters()) == sum(
        p.numel() for p in model.parameters())
    torch.nn.init.normal_(pool.next_state.weight,std=.03)
    empty=pool.advance(actual,token,pos+1,replay)[0]
    branch=KV(twin.key[:,:1],twin.value[:,:1],twin.position[:,:1])
    all_frames=pool.advance(actual,token,pos+1,replay,branch)[0]
    assert not torch.allclose(empty,all_frames)

    known = model.encode_history(z, layers, ids, absolute)
    latent, frame = model.advance(state, token, pos, known)
    frame.value.retain_grad()
    nxt, _ = model.advance(latent.detach(), token+1, pos+1, known, frame)
    nxt.square().mean().backward()
    assert frame.value.grad is not None and frame.value.grad.abs().sum() > 0
    with torch.no_grad():
        ring = CommittedRing(3,5,1,2,32,device="cpu",dtype=torch.float32)
        slots = [ring.claim(1,"live-one"),ring.claim(2,"live-two")]
        for i, lease in enumerate(slots):
            x = clean.take(torch.tensor([i]))
            ring.commit(lease,KV(x.key[:,:2],x.value[:,:2],x.position[:,:2]),start=7,reset=True)
        akey = torch.cat((clean.key[0,2:8],clean.key[1,2:5]))[None]
        avalue = torch.cat((clean.value[0,2:8],clean.value[1,2:5]))[None]
        apos = torch.cat((clean.position[0,2:8],clean.position[1,2:5]))[None]
        ring.commit_many(slots,[6,3],torch.tensor([1]*6+[2]*3),KV(akey,avalue,apos),starts=[9,9])
        kept = ring.read(slots)
        assert list(ring.end[1:]) == [15,12]
        for j,x in enumerate((clean.take(torch.tensor([0])),clean.take(torch.tensor([1])))):
            by_pos=kept.position[j].argsort()
            expected=x.key[:, -5:] if j==0 else x.key[:, :5]
            torch.testing.assert_close(kept.key[j:j+1,by_pos],expected,rtol=0,atol=0)
        ring.claim(1,"different")
        try:
            ring.slot(slots[0])
        except ValueError:
            pass
        else:
            raise AssertionError("Physical slot reuse did not revoke the lease")

        base.config.pop("tree_query_budget",None)
        shortlist=base.shortlist_ids(size=8192)
        weight,bias,shortlist=base.prepare_head(shortlist)
        zero=AttentionROM(base,Architecture(kind="base"))
        latent=z[:,-1]; token=ids[:,-1]; position=absolute[:,-1]
        for width in ([0,4],[3,1],[4,4]):
            n=torch.tensor(width)
            ref=_roll(base,latent,latent,token,n,weight,bias,shortlist,latent.new_full((4,),-torch.inf),
                      shortlist.new_empty((0,)),4,2,6.0)
            new=beam(zero,latent,token,position,None,n)
            torch.testing.assert_close(new,ref,rtol=0,atol=0)
    extra=128
    w0=base.residual.down.in_features
    nr=base.rank+extra
    wider=SwiGLU(base.residual.up.in_features+extra,w0+64,nr)
    grow_closure(wider,base.residual,base.rank,nr)
    root,embed=z[0],base.embedding_lookup[ids[0]]
    old_out=base.residual(torch.cat((root,embed),dim=-1))
    new_out=wider(torch.cat((root,torch.randn(len(root),extra),embed),dim=-1))
    torch.testing.assert_close(new_out[:,:base.rank],old_out,rtol=1e-5,atol=1e-6)
    assert not new_out[:,base.rank:].count_nonzero()
    new_out[:,base.rank:].square().mean().add(new_out[:,base.rank:].mean()).backward()
    assert wider.down.weight.grad[base.rank:,w0:].abs().sum() > 0
    print("Passed phase IV exact-base/tree, cache semantics, causal-gradient, controls and warm-growth tests",flush=True)


if __name__ == "__main__":
    main()

"""Query-dependent, lower-dimensional reduced dynamics with a frozen projected head."""
import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from phase4.latent_kv import KV, visible


@dataclass(frozen=True)
class Architecture:
    kind: str = "ar2"
    rank: int = 128
    width: int = 128
    query_heads: int = 4
    kv_heads: int = 2
    layers: int = 1
    ffn: int = 512
    history: int = 32


class SwiGLU(nn.Module):
    def __init__(self, width, size):
        super().__init__()
        self.up = nn.Linear(width, 2*size)
        self.down = nn.Linear(size, width)

    def forward(self, x):
        u, v = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(u) * v)


@torch.no_grad()
def grow_closure(new, old, old_rank, new_rank):
    """Embed the learned old correction in the larger nested coordinates."""
    n0,n1=old.down.in_features,new.down.in_features
    edim=old.up.in_features-old_rank
    if new_rank<old_rank or n1<n0 or new.up.in_features!=new_rank+edim:
        raise ValueError("Checkpoint growth requires the existing POD and embedding as nested inputs")
    for k in (0,1):
        rows=slice(k*n1,k*n1+n0)
        old_rows=slice(k*n0,(k+1)*n0)
        new.up.weight[rows].zero_()
        new.up.weight[rows,:old_rank].copy_(old.up.weight[old_rows,:old_rank])
        new.up.weight[rows,new_rank:].copy_(old.up.weight[old_rows,old_rank:])
        new.up.bias[rows].copy_(old.up.bias[old_rows])
    new.down.weight.zero_()
    new.down.bias.zero_()
    new.down.weight[:old_rank,:n0].copy_(old.down.weight)
    new.down.bias[:old_rank].copy_(old.down.bias)


def rope(value, position, inv_frequency):
    angle = position.float().unsqueeze(-1) * inv_frequency
    while angle.ndim < value.ndim:
        angle = angle.unsqueeze(-2)
    s, c = angle.sin().to(value.dtype), angle.cos().to(value.dtype)
    a, b = value.chunk(2, dim=-1)
    return torch.cat((a*c - b*s, b*c + a*s), dim=-1)


class LowDimRead(nn.Module):
    """Same query-conditioned body for the explicit ROM and no-affine control."""
    def __init__(self, a, *, with_ffn, pool=False):
        super().__init__()
        self.heads = a.kv_heads
        self.groups = a.query_heads // a.kv_heads
        self.head_dim = a.width // a.query_heads
        self.history = a.history
        self.pool = pool
        self.query_norm = nn.RMSNorm(a.width)
        self.query = nn.Linear(a.width, a.width, bias=False)
        self.output = nn.Linear(a.width, a.width, bias=False)
        self.ff_norm = nn.RMSNorm(a.width) if with_ffn else None
        self.ffn = SwiGLU(a.width, a.ffn) if with_ffn else None

    def forward(self, state, query_pos, committed, branch, level, frequencies):
        b, n, w = state.shape
        q = self.query(self.query_norm(state)).reshape(b, n, self.heads, self.groups, self.head_dim)
        q = rope(q, query_pos, frequencies)
        key, value = committed.key[:, :, level].to(q), committed.value[:, :, level].to(q)
        mask = visible(committed.position[:, None, :], query_pos[:, :, None], self.history)
        if self.pool:
            # Fixed positional pooling. Both the projected K and V are live, but the same
            # history is pooled for every query at its position rather than read by similarity.
            age = query_pos[:, :, None] - committed.position[:, None, :]
            weight = torch.where(mask, (-.08*age.clamp_min(0)).exp(), 0.)
            mass = weight.sum(-1,keepdim=True)
            tail_weight=tail_key=tail_value=None
            if branch is not None:
                tail_age=query_pos[:,:,None]-branch.position
                keep=visible(branch.position,query_pos[:,:,None],self.history)
                tail_weight=torch.where(keep,(-.08*tail_age.clamp_min(0)).exp(),0.)
                tail_key=branch.key[:,:,:,level].to(q)
                tail_value=branch.value[:,:,:,level].to(q)
                mass=mass+tail_weight.sum(-1,keepdim=True)
            mass=mass.clamp_min(1e-8)
            real_weights=(weight/mass).to(q.dtype)
            k=torch.einsum("bnt,btgd->bngd",real_weights,key)
            v=torch.einsum("bnt,btgd->bngd",real_weights,value)
            if tail_weight is not None:
                draft_weights=(tail_weight/mass).to(q.dtype)
                k=k+torch.einsum("bns,bnsgd->bngd",draft_weights,tail_key)
                v=v+torch.einsum("bns,bnsgd->bngd",draft_weights,tail_value)
            out=torch.sigmoid(q+k.unsqueeze(-2))*v.unsqueeze(-2)
        else:
            scale = self.head_dim ** -.5
            # Committed K/V is shared across queries; never repeat the whole history per node.
            main = torch.einsum("bnghd,btgd->bnght", q, key) * scale
            masks = mask[:, :, None, None, :]
            tail_value = None
            if branch is not None:
                branch_key = branch.key[:, :, :, level].to(q)
                tail_value = branch.value[:, :, :, level].to(q)
                tail = torch.einsum("bnghd,bnsgd->bnghs", q, branch_key) * scale
                tail_mask = visible(branch.position, query_pos[:, :, None], self.history)
                main = torch.cat((main, tail), dim=-1)
                masks = torch.cat((masks, tail_mask[:, :, None, None, :]), dim=-1)
            # A fully padded diagnostic input has zero readout, not NaNs.
            scores = main.float().masked_fill(~masks, torch.finfo(torch.float32).min)
            p = (scores.softmax(dim=-1) * masks).to(q.dtype)
            t = key.shape[1]
            out = torch.einsum("bnght,btgd->bnghd", p[..., :t], value)
            if tail_value is not None:
                out = out + torch.einsum("bnghs,bnsgd->bnghd", p[..., t:], tail_value)
        context = self.output(out.reshape(b, n, w))
        if self.ffn is None:
            return context
        state = state + context
        return state + self.ffn(self.ff_norm(state))


class AttentionROM(nn.Module):
    def __init__(self, base, arch: Architecture, *, teacher_basis=None, shortlist_count=8192):
        super().__init__()
        a = arch
        if (a.kind not in {"base", "ar1", "ar2", "ar3", "transformer", "pool"}
                or a.width % a.query_heads or a.query_heads % a.kv_heads
                or (a.width // a.query_heads) % 2 or not 1 <= a.layers <= 2 or a.history < 1):
            raise ValueError("Unsupported attention architecture")
        self.arch = a
        self.head_dim = a.width // a.query_heads
        self.use_cache = a.kind != "base"
        self.predicted_cache = a.kind in {"ar2", "ar3", "transformer", "pool"}
        self.affine = a.kind != "transformer"
        self.with_closure = a.kind in {"base", "ar1", "ar2", "pool"}
        E = base.embedding_lookup
        self.register_buffer("embed", E, persistent=False)
        if teacher_basis is None:
            if a.rank != base.rank or shortlist_count > len(base.config["shortlist_ids"]):
                raise ValueError("A larger rank or vocabulary needs the matching teacher fit")
            iw, ib, ids = base.prepare_head(base.shortlist_ids(size=shortlist_count))
            ridge, ridge_bias = base.ridge_weight, base.ridge_bias
        else:
            P = teacher_basis
            if P["max_rank"] < a.rank:
                raise ValueError("Basis rank is smaller than the candidate")
            ids = P["shortlist"][:shortlist_count].to(E.device)
            if len(ids) != shortlist_count:
                raise ValueError("Requested vocabulary exceeds the frozen train-only shortlist")
            iw = P["projected_vocab"][:shortlist_count, :a.rank].to(E)
            ib = P["bias"][:shortlist_count].to(E)
            if a.rank == base.rank:
                ridge, ridge_bias = base.ridge_weight, base.ridge_bias
            else:
                ridge, ridge_bias = P["ridge"][a.rank]
                ridge, ridge_bias = ridge.to(E), ridge_bias.to(E)
        self.register_buffer("head_weight", iw, persistent=False)
        self.register_buffer("head_bias", ib, persistent=False)
        self.register_buffer("shortlist", ids, persistent=False)
        self.register_buffer("ridge_weight", ridge, persistent=False)
        self.register_buffer("ridge_bias", ridge_bias, persistent=False)
        xdim = E.shape[1] + a.rank
        self.closure = None
        if self.with_closure:
            if a.rank == base.rank and a.ffn == base.config["network_hidden"]:
                self.closure = copy.deepcopy(base.residual)
            else:
                from src.rom import SwiGLU as Closure
                self.closure = Closure(xdim, a.ffn, a.rank)
                nn.init.zeros_(self.closure.down.weight)
                nn.init.zeros_(self.closure.down.bias)
        if not self.use_cache:
            return
        enhanced = a.kind in {"ar3", "transformer"}
        self.register_buffer("frequency", 10000. ** (-torch.arange(0, self.head_dim, 2) / self.head_dim),
                             persistent=False)
        self.query_state = nn.Linear(xdim, a.width)
        self.obs = nn.Sequential(nn.RMSNorm(xdim+64), nn.Linear(xdim+64, a.width), nn.SiLU())
        self.pred = (nn.Sequential(nn.RMSNorm(xdim), nn.Linear(xdim, a.width), nn.SiLU())
                     if self.predicted_cache else None)
        self.kv = nn.Linear(a.width, 2 * a.layers * a.kv_heads * self.head_dim, bias=False)
        self.blocks = nn.ModuleList(LowDimRead(a, with_ffn=enhanced or a.layers>1, pool=a.kind=="pool")
                                    for _ in range(a.layers))
        self.next_state = nn.Linear(a.width, a.rank)
        if self.with_closure:
            nn.init.zeros_(self.next_state.weight)
            nn.init.zeros_(self.next_state.bias)

    def project_memory(self, frames, position):
        a = self.arch
        k, v = self.kv(frames).reshape(*position.shape, 2, a.layers, a.kv_heads, self.head_dim).unbind(-4)
        return KV(rope(k, position, self.frequency), v, position)

    def encode_history(self, z, middle, token, position):
        embedding = self.embed[token]
        frames = self.obs(torch.cat((z, middle.flatten(-2), embedding), dim=-1))
        return self.project_memory(frames, position)

    def step(self, z, token, position, committed=None, branch=None):
        """Each node consumes token at absolute position, then predicts the next token from z."""
        x = torch.cat((z, self.embed[token]), dim=-1)
        out = x @ self.ridge_weight + self.ridge_bias if self.affine else 0.
        if self.closure is not None:
            out = out + self.closure(x)
        if not self.use_cache:
            return out, None
        state = self.query_state(x)
        for layer, block in enumerate(self.blocks):
            state = block(state, position, committed, branch if self.predicted_cache else None,
                          layer, self.frequency)
        out = out + self.next_state(state)
        frame = None
        if self.predicted_cache and self.pred is not None:
            # z after consuming this token can only influence following steps.
            frame = self.project_memory(self.pred(torch.cat((out, self.embed[token]), dim=-1)), position)
        return out, frame

    def advance(self, z, token, position, committed=None, branch=None):
        read = branch.path() if branch is not None else None
        x, frame = self.step(z[:, None], token[:, None], position[:, None], committed, read)
        return x[:, 0], frame

    def logits(self, z):
        return F.linear(z, self.head_weight, self.head_bias)

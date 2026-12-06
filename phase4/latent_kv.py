"""Separate real committed ROM KV and disposable parent-indexed draft memory."""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class KV:
    # [request, time, layer, KV head, head dimension]
    key: Tensor
    value: Tensor
    position: Tensor                    # [request, time]; -1 is invalid

    def take(self, rows):
        return KV(*(x.index_select(0, rows) for x in (self.key, self.value, self.position)))

    def append(self, other):
        # Functional path for training: gradients must reach ancestors.
        return KV(*(torch.cat((a, b), dim=1) for a, b in
                    zip((self.key, self.value, self.position), (other.key, other.value, other.position), strict=True)))

    def path(self):
        return Ancestors(self.key[:, None], self.value[:, None], self.position[:, None])


@dataclass(frozen=True)
class Ancestors:
    key: Tensor                         # [request, local query, depth, layer, KV head, dimension]
    value: Tensor
    position: Tensor


def visible(pos, query, history):
    """The new token reads earlier consumed positions only, within the common window."""
    return (pos >= 0) & (pos < query) & (pos >= query - history)


@dataclass(frozen=True)
class Lease:
    slot: int
    generation: int
    request: str


class CommittedRing:
    """Request-owned fixed BF16 ring; slot identity includes generation after every reuse."""

    def __init__(self, slots, history, layers, kv_heads, head_dim, *, device, dtype=torch.bfloat16):
        shape = slots, history, layers, kv_heads, head_dim
        self.key = torch.zeros(shape, device=device, dtype=dtype)
        self.value = torch.zeros_like(self.key)
        self.position = torch.full((slots, history), -1, dtype=torch.long, device=device)
        self.history = history
        self.owners = [None] * slots
        self.generations = [0] * slots
        self.end = [None] * slots

    def acquire(self, request):
        if request in self.owners:
            raise ValueError("A request may own only one live ROM cache lease")
        try:
            slot = self.owners.index(None)
        except ValueError as exc:
            raise RuntimeError("No available ROM attention cache slot") from exc
        return self.claim(slot, request)

    def claim(self, slot, request):
        """Lease the physical scheduler row and invalidate every prior generation."""
        if not 0 <= slot < len(self.end):
            raise ValueError("ROM slot outside physical capacity")
        self.owners[slot] = request
        self.generations[slot] += 1
        self.end[slot] = None
        self.position[slot].fill_(-1)
        return Lease(slot, self.generations[slot], request)

    def slot(self, lease):
        slot = lease.slot
        if self.owners[slot] != lease.request or self.generations[slot] != lease.generation:
            raise ValueError("Stale or foreign ROM lease")
        return slot

    def release(self, lease):
        slot = self.slot(lease)
        self.owners[slot] = self.end[slot] = None

    def read(self, leases):
        slots = torch.tensor([self.slot(lease) for lease in leases], device=self.key.device, dtype=torch.long)
        return KV(*(x.index_select(0, slots) for x in (self.key, self.value, self.position)))

    @torch.no_grad()
    def commit(self, lease, observed, *, start, reset=False, validate=True):
        """Append already verified contiguous observations, or rebuild after actual prefill."""
        slot = self.slot(lease)
        n = observed.position.shape[1]
        if observed.position.shape[0] != 1 or start < 0 or n < 1:
            raise ValueError("Expected one nonempty real observation span")
        if not reset and self.end[slot] != start:
            raise ValueError("ROM append is not aligned to the previously consumed prefix")
        if validate and not torch.equal(observed.position[0], torch.arange(start, start+n, device=self.key.device)):
            raise ValueError("Observed row positions differ from the real committed span")
        if reset:
            self.position[slot].fill_(-1)
        first = max(0, n - self.history)
        dst = torch.arange(start + first, start+n, device=self.key.device).remainder(self.history)
        self.key[slot, dst] = observed.key[0, first:].to(self.key)
        self.value[slot, dst] = observed.value[0, first:].to(self.value)
        self.position[slot, dst] = observed.position[0, first:]
        self.end[slot] = start+n


    @torch.no_grad()
    def commit_many(self, leases, counts, slots, observed, *, starts):
        """Scatter a packed verified path without per-request GPU launches."""
        position = observed.position.flatten()
        if position.shape != slots.shape or len(leases) != len(counts) or sum(counts) != len(slots):
            raise ValueError("Packed verified ROM KV has inconsistent length")
        host_keep = []
        n = 0
        for lease, count, start in zip(leases,counts,starts,strict=True):
            slot = self.slot(lease)
            if self.end[slot] != start or count < 1:
                raise ValueError("Packed append does not extend the same authoritative request")
            host_keep.extend(range(n+max(0,count-self.history),n+count))
            n += count
        key, value = observed.key.flatten(0,1).to(self.key), observed.value.flatten(0,1).to(self.value)
        if len(host_keep) != n:
            keep = slots.new_tensor(host_keep)
            slots, position, key, value = (x.index_select(0,keep) for x in (slots,position,key,value))
        offsets = position.remainder(self.history)
        self.key[slots,offsets] = key
        self.value[slots,offsets] = value
        self.position[slots,offsets] = position
        for lease,count,start in zip(leases,counts,starts,strict=True):
            self.end[lease.slot] = start+count


class BranchScratch:
    """Temporary row per proposed node; committed prefix is never duplicated here."""

    def __init__(self, batch, nodes, layers, heads, head_dim, *, device, dtype=torch.bfloat16):
        shape = (batch, nodes, layers, heads, head_dim)
        self.key = torch.zeros(shape, device=device, dtype=dtype)
        self.value = torch.zeros_like(self.key)
        self.position = torch.full((batch, nodes), -1, device=device, dtype=torch.long)
        self.parent = torch.full_like(self.position, -1)
        self.rows = torch.arange(batch, device=device)[:, None]

    def reset(self):
        self.position.fill_(-1)
        self.parent.fill_(-1)

    @torch.no_grad()
    def write(self, nodes, parents, observed):
        self.key[self.rows, nodes] = observed.key.to(self.key)
        self.value[self.rows, nodes] = observed.value.to(self.value)
        self.position[self.rows, nodes] = observed.position
        self.parent[self.rows, nodes] = parents

    def gather(self, parent, depth):
        if depth == 0:
            return None
        keys, values, positions = [], [], []
        for _ in range(depth):
            node = parent.clamp_min(0)
            p = self.position[self.rows, node]
            valid = (parent >= 0) & (p >= 0)
            keys.append(self.key[self.rows, node])
            values.append(self.value[self.rows, node])
            positions.append(torch.where(valid, p, -1))
            parent = torch.where(valid, self.parent[self.rows, node], -1)
        return Ancestors(torch.stack(keys, dim=2), torch.stack(values, dim=2), torch.stack(positions, dim=2))

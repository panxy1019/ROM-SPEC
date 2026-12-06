"""Keep the existing prefix-closed ROM proposal geometry on the target device."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _order(packed, ordered, size: tl.constexpr, stride: tl.constexpr, depth: tl.constexpr,
           cap: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    node = tl.arange(0, block)
    candidate = (node > 0) & (node <= size)
    parent = tl.load(packed + row * stride + size + node - 1, candidate, -1).to(tl.int32)
    live = tl.load(packed + row * stride + 2 * size + node - 1, candidate, 0) != 0
    invalid: tl.constexpr = size + depth + 2
    priority = tl.where(live, node + depth, invalid + node)
    priority = tl.where(node == 0, 0, priority)
    head = tl.full((), 0, tl.int32)
    for level in tl.static_range(1, depth + 1):
        first = tl.min(tl.where(live & (parent == head), node, block), axis=0)
        priority = tl.where(node == first, level, priority)
        head = first
    by_primary = tl.sort(priority * block + node, descending=False)
    original = tl.where(by_primary // block < invalid, by_primary % block, -1)
    tl.store(ordered + row * cap + node, original, node < cap)


@triton.jit
def _layout(packed, ordered, anchors, lengths, tokens, mask, positions, first_child, sibling,
            size: tl.constexpr, stride: tl.constexpr, depth: tl.constexpr, cap: tl.constexpr,
            q_block: tl.constexpr, mask_block: tl.constexpr):
    flat = tl.program_id(0)
    row = flat // cap
    index = flat % cap
    node = tl.load(ordered + flat)
    token = tl.load(packed + row * stride + node - 1, node > 0, 0)
    token = tl.where(node == 0, tl.load(anchors + row), token)
    tl.store(tokens + flat, token)

    indices = tl.arange(0, q_block)
    sources = tl.load(ordered + row * cap + indices, indices < cap, -1)
    parents = tl.load(packed + row * stride + size + sources - 1, sources > 0, -2).to(tl.int32)
    my_parent = tl.load(packed + row * stride + size + node - 1, node > 0, -3).to(tl.int32)
    child = tl.min(tl.where((sources > 0) & (node >= 0) & (parents == node), indices, cap), 0)
    next_sibling = tl.min(tl.where((sources > 0) & (node > 0) &
                                   (parents == my_parent) & (indices > index), indices, cap), 0)
    tl.store(first_child + flat, tl.where(child < cap, child, -1))
    tl.store(sibling + flat, tl.where(next_sibling < cap, next_sibling, -1))

    # A valid physical row sees exactly its own ancestors, including itself.
    # A dummy row sees itself and appears in no child or sibling list.
    bits = tl.where(indices == index, tl.full((), 1, tl.uint32) << index, 0)
    ancestor = my_parent
    position = tl.full((), 0, tl.int32)
    for _ in tl.static_range(depth):
        match = (sources == ancestor) & (ancestor >= 0)
        bits = bits | tl.where(match, tl.full((), 1, tl.uint32) << indices, 0)
        position += (ancestor >= 0).to(tl.int32)
        ancestor = tl.load(packed + row * stride + size + ancestor - 1, ancestor > 0, -3).to(tl.int32)
    seen = tl.reduce_or(bits, 0)

    rows = tl.arange(0, 16)
    prefix = tl.load(lengths + row).to(tl.int32)
    past = tl.load(lengths + rows, rows < row, 0).to(tl.int32)
    offset = (tl.sum(past, 0) + row * cap) * cap + (prefix + cap) * index
    tl.store(positions + flat, prefix + position)
    cols = tl.arange(0, mask_block)
    slot = tl.maximum(0, tl.minimum(cols - prefix, cap - 1))
    visible = (cols < prefix) | (((seen >> slot) & 1) != 0)
    tl.store(mask + offset + cols, visible, cols < prefix + cap)


@dataclass(frozen=True)
class DevicePlans:
    """Fixed-layout beam results with their original topological indices."""

    packed: torch.Tensor
    anchors: torch.Tensor
    lengths: torch.Tensor
    depth: int
    lanes: int

    def __len__(self):
        return len(self.anchors)


def geometry(plans, prefix, cap):
    """Apply the same primary-chain order, fixed-cap truncation and full mask as ROMNEXT."""
    size = plans.depth * plans.lanes
    batch = len(plans)
    if not 1<=batch<=16:
        raise ValueError("Resident geometry supports the validated request capacity of 16")
    stride = plans.packed.stride(0)
    device = plans.packed.device
    ordered = torch.empty((batch, cap), device=device, dtype=torch.int32)
    tokens = torch.empty(batch * cap, device=device, dtype=torch.long)
    positions = torch.empty_like(tokens)
    first_child = torch.empty((batch, cap), device=device, dtype=torch.long)
    sibling = torch.empty_like(first_child)
    ranges = torch.arange(batch * cap, device=device, dtype=torch.long).view(batch, cap)
    mask = torch.empty(cap * (sum(prefix) + batch * cap), device=device, dtype=torch.bool)
    _order[(batch,)](plans.packed, ordered, size, stride, plans.depth, cap,
                     triton.next_power_of_2(max(size + 1, cap)))
    _layout[(batch * cap,)](
        plans.packed, ordered, plans.anchors, plans.lengths, tokens, mask, positions, first_child, sibling,
        size, stride, plans.depth, cap, triton.next_power_of_2(cap),
        triton.next_power_of_2(max(2048,max(prefix)+cap)),
    )
    return (tokens, mask, positions, ranges, first_child, sibling), ordered


def prepare(worker, batch, prefix):
    """Run the original floating-point beam and defer materialization to geometry()."""
    from src import tensor_beam

    z, anchors, widths, _ = worker.prepare_inputs(batch, prefix)
    weight, bias, shortlist = worker.head
    depth = worker.settings.depth
    lanes = worker.settings.width
    if max(widths):
        if getattr(worker, "device_thresholds", None) is None:
            worker.device_thresholds = weight.new_full((depth,), float("-inf"))
            worker.device_empty = shortlist.new_empty(0)
        context = getattr(worker, "context_runtime", None)
        proposer, memory = worker.rom, z
        if context is not None:
            proposer = context.model
            memory = context.proposal_context(batch.reqs, prefix)
        packed = tensor_beam._roll(proposer,z,memory,anchors,anchors.new_tensor(widths),weight,bias,shortlist,
                                   worker.device_thresholds,worker.device_empty,depth,lanes,
                                   worker.settings.branch_margin)
    else:
        packed = anchors.new_zeros((len(widths), 3 * depth * lanes + 2))
    return DevicePlans(packed, anchors, batch.seq_lens, depth, lanes)


def patch(worker_type, original_geometry):
    """Install the opt-in path without changing target verification or KV ownership."""
    original_prepare = worker_type.prepare_tree

    def prepare_tree(self, batch, lengths):
        if self.trace_path:
            raise ValueError("Slot-by-slot file tracing requires the reference proposer")
        v3=getattr(self,"v3_runtime",None)
        return v3.prepare(batch,lengths) if v3 is not None else prepare(self,batch,lengths)

    def tree_geometry(plans, prefix, cap, device):
        if isinstance(plans, DevicePlans):
            result, _ = geometry(plans, prefix, cap)
            return result
        return original_geometry(plans, prefix, cap, device)

    worker_type.prepare_tree = prepare_tree
    return tree_geometry

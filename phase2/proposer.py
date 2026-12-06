"""Bounded ROM shape experiments and isolated proposer graph/layout variants."""

import json
import os
from pathlib import Path
from time import perf_counter

import torch


CAPS = (2, 3, 4, 6, 8, 12, 16, 28)
BUCKETS = (1, 2, 4, 8, 16)


def compact_geometry(plans, lengths, cap, device):
    """Emit the existing prefix/ancestry mask with a single packed metadata transfer."""
    tokens, positions, children, siblings = [], [], [], []
    mask = bytearray()
    for plan, prefix in zip(plans, lengths, strict=True):
        valid = len(plan.tokens)
        if not 0 < valid <= cap or len(plan.parents) != valid or plan.parents[0] != -1:
            raise ValueError("Invalid root or proposed query count")
        tokens.extend(plan.tokens)
        tokens.extend([0] * (cap-valid))
        chains = []
        child_lists = [[] for _ in range(cap)]
        visible_prefix = bytearray(b"\x01" * prefix + b"\x00" * cap)
        for node in range(cap):
            if node < valid:
                parent = plan.parents[node]
                if node and not 0 <= parent < node:
                    raise ValueError("A tree parent must precede its child")
                if node:
                    child_lists[parent].append(node)
                ancestors = (chains[parent] if node else []) + [node]
                chains.append(ancestors)
                positions.append(prefix + len(ancestors) - 1)
            else:
                ancestors = [node]
                positions.append(prefix)
            visible = visible_prefix.copy()
            for index in ancestors:
                visible[prefix+index] = 1
            mask.extend(visible)
        children.extend(family[0] if family else -1 for family in child_lists)
        adjacent = [-1] * cap
        for family in child_lists:
            for left, right in zip(family, family[1:]):
                adjacent[left] = right
        siblings.extend(adjacent)
    if not tokens:
        raise ValueError("A verification batch must have at least one request")
    pack = torch.tensor([tokens, positions, list(range(len(tokens))), children, siblings],
                        device=device, dtype=torch.long)
    x, y, index, first, sibling = pack.unbind(0)
    return (x, torch.frombuffer(mask, dtype=torch.bool).to(device), y,
            index.view(-1,cap), first.view(-1,cap), sibling.view(-1,cap))


class DrafterGraphs:
    """Capture a proposal-only graph per supported active-request bucket."""

    def __init__(self, original, log=None):
        self.original = original
        self.cache = {}
        self.log = log
        self.replays = {}

    def capture(self, rom, z, memory, anchors, widths, constants, bucket):
        device = z.device
        feeds = tuple(torch.zeros((bucket,*value.shape[1:]),dtype=value.dtype,device=device)
                      for value in (z,memory,anchors,widths))
        for buffer, value in zip(feeds,(z,memory,anchors,widths),strict=True):
            buffer[:len(z)].copy_(value)
        original = self.original
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            original(rom,*feeds,*constants)
            original(rom,*feeds,*constants)
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        capture_start = perf_counter()
        reserved = torch.cuda.memory_reserved(device)
        with torch.cuda.graph(graph, stream=stream):
            output = original(rom,*feeds,*constants)
        if self.log:
            with self.log.open("a",encoding="utf-8") as out:
                out.write(json.dumps(dict(bucket=bucket, active_at_capture=len(z),
                                          event="capture", capture_s=perf_counter()-capture_start,
                                          memory_reserved_bytes=torch.cuda.memory_reserved(device),
                                          additional_reserved_bytes=torch.cuda.memory_reserved(device)-reserved))+"\n")
        return graph, feeds, output, constants

    def __call__(self, rom, z, memory, anchors, widths, weight, bias, shortlist,
                 thresholds, eos, depth, lanes, margin, certificate=None, prune_ratio=None,
                 protect_depth=0, routing=None):
        if certificate is not None or routing is not None or eos.numel() or prune_ratio is not None:
            raise ValueError("The proposer graph was qualified on the fixed eager tree scoring contract")
        n = len(z)
        bucket = next((i for i in BUCKETS if n<=i), None)
        if bucket is None:
            raise ValueError(f"No draft graph shape for {n} active requests")
        key = (id(rom),bucket,depth,lanes,margin)
        if key not in self.cache:
            static_thresholds = thresholds.detach().clone()
            constants = (weight,bias,shortlist,static_thresholds,eos,depth,lanes,margin)
            self.cache[key] = self.capture(rom,z,memory,anchors,widths,constants,bucket)
        graph, feeds, output, _ = self.cache[key]
        for buffer, value in zip(feeds,(z,memory,anchors,widths),strict=True):
            buffer[:n].copy_(value)
        feeds[-1][n:].zero_()
        graph.replay()
        count = self.replays.get(key,0) + 1
        self.replays[key] = count
        if self.log and count == 1:
            with self.log.open("a",encoding="utf-8") as out:
                out.write(json.dumps(dict(event="first_replay",active=n,bucket=bucket))+"\n")
        return output[:n]


def register():
    from benchmarks import next_sglang_rom
    from src import tensor_beam

    depth = int(os.environ["ROM_PHASE2_DEPTH"])
    lanes = int(os.environ["ROM_PHASE2_LANES"])
    depths = tuple(range(1,9)) if os.environ.get("ROM_V3_CHECKPOINT") else (1,2,3,4,6)
    if depth not in depths or lanes not in (1,2,8):
        raise ValueError("Unregistered ROM proposer shape")
    next_sglang_rom.DEPTH = depth
    next_sglang_rom.LANES = lanes
    next_sglang_rom.PHYSICAL_CAPS = CAPS
    if os.environ["ROM_PHASE2_COMPACT_LAYOUT"] == "1":
        next_sglang_rom.tree_geometry = compact_geometry
    if os.environ.get("ROM_PHASE2_DEVICE_GEOMETRY") == "1":
        from phase2.device_geometry import patch
        next_sglang_rom.tree_geometry = patch(next_sglang_rom.ROMNextWorker, next_sglang_rom.tree_geometry)
    if os.environ.get("ROM_PHASE2_FUSED_TRANSITION") == "1":
        from phase2.fused_transition import patch_frozen_worker
        patch_frozen_worker(next_sglang_rom.ROMNextWorker)
    if os.environ["ROM_PHASE2_DRAFT_GRAPH"] == "1":
        tensor_beam._roll = DrafterGraphs(tensor_beam._roll,Path(os.environ["ROM_PHASE2_CAPTURE_LOG"]))

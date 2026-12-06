"""Retire completed target rows while preserving verified cache and logical positions."""

from contextvars import ContextVar
from dataclasses import replace

import torch

from src.stacked_cache import pack_layers


class RetiringTargetGraph:
    """Move live prefix rows between pre-captured batch sizes when rows finish."""

    def __init__(self, captures, widths, *, wide_tail=False):
        self.captures = captures
        initial = captures[max(captures)]
        self.model, self.batch, self.capacity = initial.model, initial.batch, initial.capacity
        self.offsets, self.cache, self.widths = initial.offsets, initial.cache, tuple(widths)
        self.capture_seconds = sum(arena.capture_seconds for arena in captures.values())
        self.wide_tail = wide_tail
        self.reset()

    def reset(self):
        self.active = tuple(range(self.batch))
        self.incoming = self.active
        self.arena = self.captures[self.batch]
        self.arena.reset()
        self.verification_slots = 0
        self.retirement_rounds = 0
        self.cache_transfers = 0

    def width_for(self, needed):
        return next(width for width in self.widths if width >= needed)

    def stage(self, plans):
        self.incoming = tuple(i for i, plan in enumerate(plans) if plan.tokens)

    def verify(self, tokens, positions, attention):
        if self.incoming != self.active:
            if not self.incoming or any(row not in self.active for row in self.incoming):
                raise ValueError("A retired verifier row cannot become active again")
            lanes = tokens.new_tensor([self.active.index(row) for row in self.incoming])
            destination = self.captures[len(self.incoming)]
            source = self.arena
            destination.cache.storage.copy_(source.cache.storage.index_select(2, lanes))
            for target, origin in zip(destination.cache.layers, source.cache.layers):
                target.cumulative_length.copy_(origin.cumulative_length)
            self.active = self.incoming
            self.arena = destination
            self.cache_transfers += 1

        rows = len(self.active)
        self.verification_slots += rows * tokens.shape[1]
        if rows == self.batch:
            return self.arena.verify(tokens, positions, attention)
        self.retirement_rounds += 1
        take = tokens.new_tensor(self.active)
        hidden = self.arena.verify(*(tensor.index_select(0, take) for tensor in (tokens, positions, attention)))
        result = hidden.new_zeros((self.batch, *hidden.shape[1:]))
        return result.index_copy_(0, take, hidden)

    def pack(self, paths, frontiers, start, width):
        live_paths = [paths[row] for row in self.active]
        live_fronts = [frontiers[row] for row in self.active]
        committed, local_stop = pack_layers(self.arena.cache, live_paths, live_fronts, start, width)
        updated = list(frontiers)
        for row, end in zip(self.active, committed):
            updated[row] = end
        stop = max(updated)
        if stop != local_stop:
            torch._foreach_add_([layer.cumulative_length for layer in self.arena.cache.layers], stop - local_stop)
        return updated, stop


def install_retiring_decoder(module):
    """Route the packed verifier's staged inputs and exact KV moves to its live rows."""
    from src import tensor_beam

    current = ContextVar("current_retiring_graph", default=None)
    base_stage, base_pack = module._stage, module._pack
    base_expand = tensor_beam.expand_tensor_tree

    def stage(ids, mask, lengths, offsets, frontiers, start, plans, pad, dtype, static_width=None):
        arena = current.get()
        if arena is not None:
            arena.stage(plans)
        return base_stage(ids, mask, lengths, offsets, frontiers, start, plans, pad, dtype, static_width)

    def pack(cache, paths, frontiers, start, width):
        arena = current.get()
        if arena is not None:
            return arena.pack(paths, frontiers, start, width)
        return base_pack(cache, paths, frontiers, start, width)

    def expand(rom, state, anchor, widths, plans, *, settings, **options):
        arena = current.get()
        if arena is None or not arena.wide_tail or sum(bool(p.tokens) for p in plans) != 1:
            return base_expand(rom, state, anchor, widths, plans, settings=settings, **options)
        original = rom.config["tree_query_budget"]
        try:
            rom.config["tree_query_budget"] = 28
            return base_expand(rom, state, anchor, widths, plans, settings=replace(settings, width=8), **options)
        finally:
            rom.config["tree_query_budget"] = original

    module._stage, module._pack = stage, pack
    tensor_beam.expand_tensor_tree = expand

    def decode(model, ids, mask, budget, rom=None, **options):
        arena = options.get("target_graph")
        if not isinstance(arena, RetiringTargetGraph):
            return module.decode(model, ids, mask, budget, rom=rom, **options)
        compiler = getattr(rom, "_compile_settings", None)
        if compiler is not None and not getattr(rom, "_retirement_static_drafter", False):
            from src.budgeted_beam import _roll_budgeted

            mode, backend = compiler
            rom._compiled_budgeted_tree = torch.compile(
                _roll_budgeted, mode=mode, backend=backend, dynamic=False, fullgraph=True,
            )
            rom._retirement_static_drafter = True
        token = current.set(arena)
        try:
            output, stats = module.decode(model, ids, mask, budget, rom=rom, **options)
            stats["verify_scheduled_row_tokens"] = arena.verification_slots
            stats["retirement_rounds"] = arena.retirement_rounds
            stats["retirement_cache_transfers"] = arena.cache_transfers
            return output, stats
        finally:
            current.reset(token)

    return decode

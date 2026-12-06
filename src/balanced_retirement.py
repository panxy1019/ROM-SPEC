"""Keep the total verification slots bounded as the target batch shrinks."""

from dataclasses import replace


def capacities(compact_cap, batch_size):
    slots = compact_cap * batch_size
    return {active: min(28, slots // active) for active in range(1, batch_size + 1)}


def install():
    from src import tensor_beam

    expand = tensor_beam.expand_tensor_tree

    def balanced(rom, state, anchor, widths, plans, *, settings, **options):
        caps = rom.config.get("balanced_retirement_caps")
        if caps is None:
            return expand(rom, state, anchor, widths, plans, settings=settings, **options)
        active = sum(bool(plan.tokens) for plan in plans)
        original = rom.config["tree_query_budget"]
        cap = caps[active]
        if cap == original:
            return expand(rom, state, anchor, widths, plans, settings=settings, **options)
        try:
            rom.config["tree_query_budget"] = cap
            return expand(rom, state, anchor, widths, plans, settings=replace(settings, width=8), **options)
        finally:
            rom.config["tree_query_budget"] = original

    tensor_beam.expand_tensor_tree = balanced

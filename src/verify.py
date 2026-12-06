"""Exact target verification of ROM drafts in a static KV cache."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import inf, isfinite, isnan
from numbers import Real
from time import perf_counter

import torch
from transformers.cache_utils import StaticCache


_PER_ROW = (
    "matched_draft", "committed_by_verification", "bonus_tokens",
    "correction_tokens", "target_only_tokens", "prefill_active_row_tokens",
    "verify_active_row_tokens", "draft_active_row_tokens", "head_active_row_tokens",
)


@dataclass
class _Proposal:
    tokens: list[int]
    parents: list[int]

    @property
    def has_branch(self):
        return any(parent != node - 1 for node, parent in enumerate(self.parents))


@contextmanager
def _timer(stats, phase, device, enabled):
    if not enabled:
        yield
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    yield
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stats[f"{phase}_wall_seconds"] += perf_counter() - start


def _proposal(anchor, draft, second, margins, width, gate, tree):
    """Start with the anchor, add a chain, and optionally append one alternate leaf."""
    # Position zero of the rollout is the exact anchor.
    draft, second, margins = draft[1:width + 1], second[1:width + 1], margins[1:width + 1]
    uncertain = None
    if gate is not None:
        for position, margin in enumerate(margins):
            threshold = gate
            if isinstance(gate, list):
                threshold = gate[position + 1] if position + 1 < len(gate) else inf
            if not margin > threshold:
                uncertain = position
                break

    def can_fork(position):
        return second[position] >= 0 and second[position] != draft[position]

    branch = None
    if uncertain is not None:
        if tree and can_fork(uncertain):
            branch = uncertain
        width = uncertain + int(branch is not None)
    elif tree and gate is None:
        alternatives = [position for position in range(width) if can_fork(position)]
        if alternatives:
            branch = min(alternatives, key=lambda pos: -inf if isnan(margins[pos]) else margins[pos])

    tokens = [anchor, *draft[:width]]
    parents = [-1, *range(len(tokens) - 1)]
    if branch is not None:
        tokens.append(second[branch])
        parents.append(branch)
    return _Proposal(tokens, parents)


def _additive_mask(allowed, dtype):
    attention = torch.zeros_like(allowed[:, None], dtype=dtype)
    return attention.masked_fill_(~allowed[:, None], torch.finfo(dtype).min)


def _prefill_attention(model, prompt_mask, offsets):
    if getattr(model.config, "_attn_implementation", None) != "eager":
        return prompt_mask
    batch, width = prompt_mask.shape
    keys = prompt_mask.new_zeros((batch, len(offsets)))
    keys[:, :width] = prompt_mask
    queries = offsets[:width, None]
    allowed = keys[:, None, :] & (offsets <= queries)
    # A fully masked eager padding query can create NaNs during softmax.
    # Let it see its own key while keeping that key hidden from real queries.
    allowed |= ~prompt_mask[:, :, None] & (offsets == queries)
    return _additive_mask(allowed, model.dtype)


def _stage(ids, prompt_mask, prefix_lengths, offsets, frontiers, start, plans, pad, dtype,
           static_width=None):
    width = max(len(plan.tokens) for plan in plans) if static_width is None else static_width
    stop = start + width
    lengths = ids.new_tensor([len(plan.tokens) for plan in plans])
    limits = ids.new_tensor(frontiers)
    valid_queries = offsets[:width] < lengths[:, None]
    branching = static_width is not None or any(plan.has_branch for plan in plans)
    token_rows, depths, lineages = [], [], []
    for plan in plans:
        token_rows.append(plan.tokens + [pad] * (width - len(plan.tokens)))
        depth = [0] * width
        lineage = [[False] * width for _ in range(width)] if branching else None
        for node, parent in enumerate(plan.parents):
            if parent >= 0:
                depth[node] = depth[parent] + 1
                if lineage is not None:
                    lineage[node] = lineage[parent].copy()
            if lineage is not None:
                lineage[node][node] = True
        depths.append(depth)
        if lineage is not None:
            lineages.append(lineage)

    prompt_width = ids.shape[1]
    positions = prefix_lengths[:, None] + limits[:, None] - prompt_width + ids.new_tensor(depths)
    positions = positions.masked_fill(~valid_queries, 0)
    tokens = ids.new_tensor(token_rows)
    key_offsets = offsets if branching else offsets[:stop]
    committed = key_offsets < limits[:, None]
    committed[:, :prompt_width] = prompt_mask

    if not branching:
        committed[:, start:stop] = valid_queries
        return tokens, positions, committed

    # Packed order is physical. A branch can attend only to its committed prefix
    # and the path from the root to itself, regardless of earlier packed siblings.
    allowed = committed[:, None, :].expand(-1, width, -1).clone()
    allowed[:, :, start:stop] = ids.new_tensor(lineages, dtype=torch.bool)
    return tokens, positions, _additive_mask(allowed, dtype)


def _follow(plan, predictions, remaining, eos):
    """Follow target argmax tokens, stopping after the first correction or bonus."""
    children = [{} for _ in plan.tokens]
    for child, parent in enumerate(plan.parents[1:], start=1):
        children[parent][plan.tokens[child]] = child

    emitted, used, matched = [], [], 0
    unmatched = None
    current = 0
    for _ in range(remaining):
        token = predictions[current]
        emitted.append(token)
        used.append(current)
        child = children[current].get(token)
        if child is None:
            if children[current]:
                unmatched = "correction_tokens"
            elif matched:
                unmatched = "bonus_tokens"
            else:
                unmatched = "target_only_tokens"
            break
        matched += 1
        if token in eos:
            break
        current = child
    return emitted, used, matched, unmatched


def _pack(cache, paths, frontiers, start, width):
    """Copy consumed tree nodes to each row's contiguous committed KV prefix."""
    next_frontiers = [frontier + len(path) for frontier, path in zip(frontiers, paths)]
    next_start = max(next_frontiers)
    moves = []
    for row, (path, frontier) in enumerate(zip(paths, frontiers)):
        # A path starts at zero and its packed indices strictly increase.
        # In lockstep a contiguous path is already in its committed slots.
        if not path or (frontier == start and path[-1] == len(path) - 1):
            continue
        moves.extend(
            (row, start + node, frontier + distance)
            for distance, node in enumerate(path)
            if start + node != frontier + distance
        )
    if moves:
        device = cache.layers[0].keys.device
        rows, source, destination = torch.tensor(moves, device=device, dtype=torch.long).T
        for layer in cache.layers:
            # Advanced indexing gathers before assignment, even when slots overlap.
            layer.keys[rows, :, destination] = layer.keys[rows, :, source]
            layer.values[rows, :, destination] = layer.values[rows, :, source]

    rollback = next_start - (start + width)
    if rollback:
        counters = []
        for layer in cache.layers:
            counter = getattr(layer, "cumulative_length", None)
            if isinstance(counter, torch.Tensor):
                counters.append(counter)
            elif counter is not None:
                layer.cumulative_length = next_start
        if counters:
            torch._foreach_add_(counters, rollback)
    return next_frontiers, next_start


@torch.inference_mode()
def decode(model, ids, mask, budget, rom=None, *, k=6, tree=False, gate=None,
           eos_token_id=None, pad_token_id=None, profile=False, shortlist=None, adaptive=False,
           sampling_uniforms=None, state_certificate=None,
           tree_certificate=None, tree_prune_ratio=None, tree_protected_depth=0, tree_rank_routing=False,
           target_graph=None):
    """Return generated IDs and counters from exact target verification.

    The default returns B by budget IDs. EOS accepts an integer or iterable,
    stops each row independently, and pads to the longest generated row. The
    inclusive lengths are in stats. A budget of zero skips prefill.
    Provide sampling_uniforms [batch, budget] for inverse-CDF target sampling
    driven by one precomputed uniform per row and logical output position.

    gate=True uses the calibrated forced-anchor logit error bounds. A numeric
    gate is a minimum top-two margin. Without a gate the tree forks at its
    least confident eligible slot. With a gate it forks only at the first
    uncertain slot, where the two candidates are leaves. A gate uses the
    full vocabulary. The shortlist applies to ungated drafts. Adaptive mode
    stops the eager rollout as soon as no active row can continue.
    A state_certificate supplies per-candidate error limits for the adaptive
    known-anchor rollout with the full FP32 ROM head. In the single-leaf
    tree it retains both candidates at the first failed margin test.
    With tree enabled, rom.config["tree_beam"] opts into a wider log-probability
    beam. Its width, depth, and top-two branch margin come from the archive.

    Target counters are batched model forwards. Draft rounds count rollout
    invocations, draft calls count latent transitions, and head calls count
    draft vocabulary projections. Matched drafts exclude the
    known anchor. Committed verification tokens include corrections and
    bonuses and exclude the prefill token. Per-row work counts eligible
    row tokens, excluding padding and rows that reached EOS. Profiling
    measures synchronized wall time, including the ROM head in draft time.
    """
    if ids.ndim != 2 or (mask is not None and mask.shape != ids.shape):
        raise ValueError("IDs and attention mask must have the same batch-by-prompt shape")
    batch, prompt_width = ids.shape
    if budget < 0 or (rom is not None and k < 1):
        raise ValueError("budget must be nonnegative and draft width must be positive")
    stats = {
        "prefill_calls": 0, "verify_calls": 0, "draft_rounds": 0, "draft_calls": 0,
        "head_calls": 0, "draft_forward_calls": 0, "draft_head_calls": 0,
        "lengths": [0] * batch, "draft_head_vocab_size": 0,
    }
    stats.update(dict.fromkeys(_PER_ROW, 0))
    stats.update(
        prefill_scheduled_row_tokens=0, verify_scheduled_row_tokens=0,
        draft_scheduled_row_tokens=0, head_scheduled_row_tokens=0, max_verify_queries_per_row=0,
    )
    stats.update({f"{counter}_per_row": [0] * batch for counter in _PER_ROW})
    if profile:
        stats.update(prefill_wall_seconds=0.0, verify_wall_seconds=0.0, draft_wall_seconds=0.0)
    if state_certificate is not None:
        if rom is None or not adaptive:
            raise ValueError("state_certificate requires a ROM and adaptive=True")
        if (gate is not None and gate is not False) or shortlist is not None:
            raise ValueError("state_certificate requires its own gate and the full head")
        if ids.is_cuda:
            backend_precision = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
            if backend_precision not in (None, "none", "ieee") or torch.get_float32_matmul_precision() != "highest":
                raise ValueError("state_certificate requires IEEE FP32 matmul precision")
        state_certificate.validate(rom)
        stats["state_certificate"] = True

    draws = None
    if sampling_uniforms is not None:
        from src.sampling import categorical_from_uniform, uniform_table

        draws = uniform_table(sampling_uniforms, batch, budget, ids.device)
    if budget == 0:
        return ids[:, :0], stats

    prompt_mask = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.to(ids.device).ne(0)
    prefix_lengths = prompt_mask.sum(dim=1)
    if batch == 0 or prompt_width == 0 or (prefix_lengths == 0).any():
        raise ValueError("each row must contain an unmasked prompt")
    layer_types = getattr(model.config, "layer_types", None) or ()
    if any(kind != "full_attention" for kind in layer_types):
        raise ValueError("ROM verification requires full attention in every cache layer")
    if eos_token_id is None:
        eos_ids = []
    elif isinstance(eos_token_id, int):
        eos_ids = [eos_token_id]
    else:
        eos_ids = list(eos_token_id)
    eos = set(eos_ids)
    if pad_token_id is None:
        pad_token_id = getattr(model.config, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = eos_ids[0] if eos_ids else 0

    rom_config = getattr(rom, "config", {})
    beam_settings = None
    routing = None
    if tree_certificate is not None:
        if rom is None or not tree or shortlist is not None or adaptive or state_certificate is not None or gate is not None:
            raise ValueError("tree certification requires a compiled-shape tree with its calibrated fixed shortlist")
        if not tree_certificate.metadata.get("tree_certificate"):
            raise ValueError("the supplied certificate was not calibrated on aligned tree paths")
        if tree_prune_ratio is not None and (not isfinite(tree_prune_ratio) or tree_prune_ratio <= 0.5):
            raise ValueError("the subtree cutoff must exceed the strict certificate cutoff of 0.5")
        if ids.is_cuda and torch.get_float32_matmul_precision() != "highest":
            raise ValueError("tree certification requires IEEE FP32 matmul precision")
        if not isinstance(tree_protected_depth, int) or not 0 <= tree_protected_depth <= k:
            raise ValueError("protected depth must be an integer between zero and the configured depth")
        tree_certificate.validate(rom)
        shortlist = rom.shortlist_ids(size=tree_certificate.metadata["shortlist_size"])
        if tree_rank_routing:
            routing = tree_certificate.routing_parameters(ids.device)
    elif tree_prune_ratio is not None or tree_rank_routing:
        raise ValueError("tree pruning requires a tree certificate")
    if tree and rom_config.get("tree_beam") is not None:
        from src.beam import BeamSettings, expand_tree

        beam_settings = BeamSettings.from_config(rom_config)
        if beam_settings is not None and rom_config.get("local_closure"):
            raise ValueError("the wider beam tree is incompatible with the row-conditioned local closure")
        if beam_settings is not None and state_certificate is not None:
            raise ValueError("state_certificate requires the single-path rollout with an optional alternate leaf")
    draft_width = min(k, beam_settings.depth) if beam_settings is not None else k
    tensor_beam = beam_settings is not None and rom_config.get("tensor_beam", False)
    if tree_certificate is not None and not tensor_beam:
        raise ValueError("tree certification requires the tensorized tree planner")
    if tensor_beam:
        from src.tensor_beam import expand_tensor_tree

    if beam_settings is not None:
        stats.update(tree_beam=beam_settings.width, tree_depth=draft_width)

    requires_middle = rom is not None and rom.requires_middle
    gate_limits = None
    if rom is not None and gate is True:
        gate_limits = (2 * rom.error_thresholds[1].float()).tolist()
    elif rom is not None and gate is not None and gate is not False:
        if not isinstance(gate, Real):
            raise TypeError("gate must be a minimum margin, a boolean, or None")
        gate_limits = torch.tensor(gate, dtype=torch.float32).item()
    draft_shortlist = shortlist if gate_limits is None else None
    if rom is not None:
        head = getattr(rom, "head_weight", None)
        full_vocab = model.config.vocab_size if head is None else head.shape[0]
        if (gate_limits is not None or state_certificate is not None) and full_vocab != model.config.vocab_size:
            raise ValueError("a gated ROM head must cover the target vocabulary")
        stats["draft_head_vocab_size"] = full_vocab if draft_shortlist is None else len(draft_shortlist)
    compiled_draft = rom is not None and getattr(rom, "_compiled_rollout", None) is not None
    prepared_head = None
    if rom is not None and draft_shortlist is not None and hasattr(rom, "prepare_head"):
        with _timer(stats, "draft", ids.device, profile):
            prepared_head = rom.prepare_head(draft_shortlist)
    adaptive_thresholds = None
    if rom is not None and adaptive and gate_limits is not None and beam_settings is None:
        slots = min(k + 1, budget)
        values = gate_limits if isinstance(gate_limits, list) else [gate_limits] * slots
        adaptive_thresholds = torch.tensor(
            (values + [inf] * max(0, slots - len(values)))[:slots],
            dtype=torch.float32, device=ids.device,
        )

    max_stage = 1 if rom is None else k + 1 + int(tree)
    if beam_settings is not None:
        max_stage = 1 + beam_settings.width * draft_width
    capacity = prompt_width + budget - 1 + max_stage
    if target_graph is None:
        cache = StaticCache(config=model.config, max_cache_len=capacity)
        offsets = torch.arange(capacity, device=ids.device)
    else:
        padded_stage = target_graph.width_for(max_stage)
        if (
            requires_middle or target_graph.model is not model or target_graph.batch != batch
            or target_graph.capacity < prompt_width + budget - 1 + padded_stage
        ):
            raise ValueError("target graph arena does not cover this model, batch, or cache size")
        cache, offsets = target_graph.cache, target_graph.offsets
        target_graph.reset()
    rows = torch.arange(batch, device=ids.device)

    def target(tokens, positions, attention, start):
        output = model.model(
            input_ids=tokens, position_ids=positions, attention_mask=attention,
            past_key_values=cache, cache_position=offsets[start:start + tokens.shape[1]],
            use_cache=True, output_hidden_states=requires_middle,
        )
        middle = output.hidden_states[model.config.num_hidden_layers // 2] if requires_middle else None
        return output.last_hidden_state, middle

    with _timer(stats, "prefill", ids.device, profile):
        final_slots = torch.where(prompt_mask, offsets[:prompt_width], 0).amax(dim=1)
        positions = (prompt_mask.cumsum(dim=1) - 1).clamp_min(0)
        attention = _prefill_attention(model, prompt_mask, offsets)
        final, middle = target(ids, positions, attention, 0)
        last_final = final[rows, final_slots]
        last_middle = middle[rows, final_slots] if requires_middle else None
        if draws is None:
            first = model.lm_head(last_final).argmax(dim=-1).tolist()
        else:
            first = categorical_from_uniform(model.lm_head(last_final), draws[:, 0]).tolist()
    local = None
    if rom is not None and getattr(rom, "config", {}).get("local_closure"):
        if adaptive or getattr(rom, "_compiled_rollout", None) is not None:
            raise ValueError("Online context memory requires fixed-row eager rollout")
        from copy import copy
        from src.local_closure import LocalClosure
        with _timer(stats, "draft", ids.device, profile):
            rom = copy(rom)
            local = LocalClosure(rom, ids, prompt_mask, final, middle)
            rom._advance = local.advance
    history = None
    if rom is not None and getattr(rom, "requires_history", False):
        if local is not None:
            raise ValueError("Exponential and local history closures must run separately")
        with _timer(stats, "draft", ids.device, profile):
            history = rom.history_update(ids, prompt_mask)
    stats["prefill_calls"] = 1
    stats["prefill_scheduled_row_tokens"] = ids.numel()
    stats["prefill_active_row_tokens_per_row"] = prefix_lengths.tolist()
    sequences = [[token] for token in first]
    frontiers = [prompt_width] * batch
    start = prompt_width

    while True:
        remaining = [
            budget - len(sequence) if sequence[-1] not in eos else 0 for sequence in sequences
        ]
        if not max(remaining):
            break
        anchors = [sequence[-1] for sequence in sequences]
        proposal_widths = [
            min(draft_width, max(0, left - 1)) for left in remaining
        ] if rom is not None else [0] * batch
        plans = [_Proposal([anchor], [-1]) if left else _Proposal([], []) for anchor, left in zip(anchors, remaining)]
        if max(proposal_widths):
            with _timer(stats, "draft", ids.device, profile):
                if history is not None:
                    state = rom.initial_state(last_final, last_middle, ema=history)
                else:
                    state = rom.initial_state(last_final, last_middle) if requires_middle else rom.initial_state(last_final)
                if beam_settings is not None:
                    if tensor_beam:
                        work = expand_tensor_tree(
                            rom, state, ids.new_tensor(anchors), proposal_widths, plans,
                            settings=beam_settings, gate=gate_limits, eos=eos, shortlist=draft_shortlist,
                            prepared_head=prepared_head, depth=min(draft_width, budget - 2),
                            certificate=tree_certificate, prune_ratio=tree_prune_ratio,
                            primary_first=rom_config.get("primary_first", False),
                            protect_depth=tree_protected_depth, routing=routing,
                        )
                    else:
                        work = expand_tree(
                            rom, state, ids.new_tensor(anchors), proposal_widths, plans,
                            settings=beam_settings, gate=gate_limits, eos=eos, shortlist=draft_shortlist,
                            prepared_head=prepared_head,
                        )
                    if tree_certificate is not None:
                        for key in ("certificate_checks", "certified_top_one", "ratio_pruned_tails"):
                            stats[key] = stats.get(key, 0) + getattr(work, key)
                    stats["draft_rounds"] += 1
                    stats["draft_calls"] += work.draft_calls
                    stats["head_calls"] += work.head_calls
                    stats["draft_scheduled_row_tokens"] += (
                        sum(work.draft_rows) if work.scheduled_draft is None else work.scheduled_draft
                    )
                    stats["head_scheduled_row_tokens"] += (
                        sum(work.head_rows) if work.scheduled_head is None else work.scheduled_head
                    )
                    for row, (draft_count, head_count) in enumerate(zip(work.draft_rows, work.head_rows)):
                        stats["draft_active_row_tokens_per_row"][row] += draft_count
                        stats["head_active_row_tokens_per_row"][row] += head_count
                else:
                    slots = min(draft_width + 1, budget) if compiled_draft else max(proposal_widths) + 1
                    options = {"shortlist": draft_shortlist, "halt": False}
                    if prepared_head is not None:
                        options["prepared_head"] = prepared_head
                    if adaptive:
                        options["adaptive"] = True
                        if adaptive_thresholds is not None:
                            options["margin_thresholds"] = adaptive_thresholds[:slots]
                        if any(width != slots - 1 for width in proposal_widths):
                            options["max_lengths"] = ids.new_tensor(
                                [width + 1 if width else 0 for width in proposal_widths]
                            )
                    if state_certificate is not None:
                        options["state_certificate"] = state_certificate
                    draft = rom.rollout(state, slots, first_token=ids.new_tensor(anchors), **options)
                    state_limits = (2 * draft.estimated_errors).tolist() if state_certificate is not None else None
                    stats["draft_rounds"] += 1
                    stats["draft_calls"] += draft.draft_forward_calls
                    stats["head_calls"] += draft.head_calls
                    if adaptive and batch > 1:
                        draft_work, head_work = draft.draft_row_calls.tolist(), draft.head_row_calls.tolist()
                    else:
                        draft_work = [draft.draft_forward_calls] * batch
                        head_work = [draft.head_calls] * batch
                    stats["draft_scheduled_row_tokens"] += sum(draft_work)
                    stats["head_scheduled_row_tokens"] += sum(head_work)
                    for row, (tokens, second, margins, length) in enumerate(zip(
                        draft.tokens.tolist(), draft.second_tokens.tolist(), draft.margins.tolist(),
                        draft.lengths.tolist(),
                    )):
                        requested = proposal_widths[row]
                        if not requested:
                            continue
                        stats["draft_active_row_tokens_per_row"][row] += min(draft_work[row], requested + 1)
                        stats["head_active_row_tokens_per_row"][row] += min(head_work[row], requested)
                        width = min(requested, max(0, length - 1))
                        row_limits = gate_limits if state_limits is None else state_limits[row]
                        # The adaptive rollout preserves the first failed candidate
                        # so tree verification can still try either leaf.
                        if adaptive and row_limits is not None and width < requested and tokens[width + 1] >= 0:
                            width += 1
                        if width:
                            plans[row] = _proposal(anchors[row], tokens, second, margins, width, row_limits, tree)

        actual_width = max(len(plan.tokens) for plan in plans)
        graph_width = target_graph.width_for(actual_width) if target_graph is not None else None
        tokens, positions, attention = _stage(
            ids, prompt_mask, prefix_lengths, offsets, frontiers, start, plans,
            pad_token_id, last_final.dtype, static_width=graph_width,
        )
        with _timer(stats, "verify", ids.device, profile):
            if graph_width is not None:
                final, middle = target_graph.verify(tokens, positions, attention)[:, :actual_width], None
                stats[f"target_graph_width_{graph_width}_calls"] = stats.get(f"target_graph_width_{graph_width}_calls", 0) + 1
            else:
                final, middle = target(tokens, positions, attention, start)
            if draws is None:
                predicted = model.lm_head(final).argmax(dim=-1).tolist()
            else:
                # A consumed input at position P + t - 1 predicts output t.
                # Ignore clipped indices on padded queries after the target pass.
                output_positions = (positions - prefix_lengths[:, None] + 1).clamp_(0, budget - 1)
                uniforms = draws.gather(1, output_positions)
                predicted = categorical_from_uniform(model.lm_head(final), uniforms).tolist()
        stats["verify_calls"] += 1
        stats["verify_scheduled_row_tokens"] += tokens.numel()
        stats["max_verify_queries_per_row"] = max(stats["max_verify_queries_per_row"], tokens.shape[1])

        paths = []
        for row, (plan, predictions, left) in enumerate(zip(plans, predicted, remaining)):
            if left:
                emitted, path, matched, unmatched = _follow(plan, predictions, left, eos)
                sequences[row].extend(emitted)
                stats["matched_draft_per_row"][row] += matched
                stats["committed_by_verification_per_row"][row] += len(emitted)
                stats["verify_active_row_tokens_per_row"][row] += len(plan.tokens)
                if unmatched is not None:
                    stats[f"{unmatched}_per_row"][row] += 1
            else:
                path = []
            paths.append(path)

        if rom is not None:
            last_nodes = ids.new_tensor([path[-1] if path else 0 for path in paths], dtype=torch.long)
            last_final = final[rows, last_nodes]
            last_middle = middle[rows, last_nodes] if requires_middle else None
        if local is not None:
            with _timer(stats, "draft", ids.device, profile):
                local.update(tokens, final, middle, paths)
        if history is not None and max(map(len, paths)):
            with _timer(stats, "draft", ids.device, profile):
                count = max(map(len, paths))
                slot = ids.new_tensor([path + [0] * (count - len(path)) for path in paths])
                selected = offsets[:count] < ids.new_tensor([len(path) for path in paths])[:, None]
                history = rom.history_update(tokens.gather(1, slot), selected, history)
        if profile and rom is not None:
            stats["copied_kv_slots"] = stats.get("copied_kv_slots", 0) + sum(
                start + node != frontier + pos
                for path, frontier in zip(paths, frontiers) for pos, node in enumerate(path)
            )
        frontiers, start = _pack(cache, paths, frontiers, start, tokens.shape[1])

    lengths = [len(sequence) for sequence in sequences]
    stats["lengths"] = lengths
    stats["draft_forward_calls"] = stats["draft_calls"]
    stats["draft_head_calls"] = stats["head_calls"]
    for counter in _PER_ROW:
        stats[counter] = sum(stats[f"{counter}_per_row"])
    longest = max(lengths)
    result = [sequence + [pad_token_id] * (longest - length) for sequence, length in zip(sequences, lengths)]
    return ids.new_tensor(result), stats

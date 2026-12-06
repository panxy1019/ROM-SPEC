"""Trace first BF16 ROM/native disagreements at exactly the same consumed prefix."""
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path

import torch

from benchmarks import paired_rom as p, upgrade_horizon as legacy
from benchmarks.next_legacy import frozen_inputs, read
from src.target_graph import TargetGraphArena


@contextmanager
def record_head(model, destination):
    def observe(_module, _inputs, logits):
        destination.append(logits.detach())
    handle = model.lm_head.register_forward_hook(observe)
    try:
        yield
    finally:
        handle.remove()


def model_last(logits):
    return logits[:, -1] if logits.ndim == 3 else logits


def ancestors(node, parents):
    chain = []
    while node >= 0:
        chain.append(node)
        parent = parents[node]
        if parent >= node:
            raise ValueError("Non-topological parent relation")
        node = parent
    return list(reversed(chain))


@contextmanager
def record_tree(model, decode, prompt_ids, prompt_mask, native):
    # The variant wrapper holds the actual ROM branch function when packing is enabled.
    original_decode = inspect.unwrap(inspect.getclosurevars(decode).nonlocals.get("variant_decode", decode))
    env = original_decode.__globals__
    stage, pack = env["_stage"], env["_pack"]
    ledger = {"first_divergence": {}, "rounds": 0, "live_queries": 0, "verified_cache_slots": 0}
    head_outputs = []
    last = {}
    prompt_width = prompt_ids.shape[1]
    prompts = [mask.nonzero().flatten().tolist() for mask in prompt_mask]

    def capture_stage(ids, mask, lengths, offsets, frontiers, start, plans, pad, dtype, static_width=None):
        tokens, positions, attention = stage(ids, mask, lengths, offsets, frontiers, start, plans, pad, dtype,
                                            static_width=static_width)
        actual_positions = positions.tolist()
        actual_tokens = tokens.tolist()
        visible = attention[:, 0].eq(0).to(device="cpu")
        row_layout = []
        for row, (indices, frontier, plan) in enumerate(zip(prompts, frontiers, plans)):
            history = set(indices) | set(range(prompt_width, frontier))
            chains = [ancestors(i, plan.parents) for i in range(len(plan.tokens))]
            for i, chain in enumerate(chains):
                expected_keys = sorted(history | {start+j for j in chain})
                expected_pos = len(indices) + (frontier - prompt_width) + len(chain) - 1
                if (actual_tokens[row][i] != plan.tokens[i] or actual_positions[row][i] != expected_pos
                        or visible[row, i].nonzero().flatten().tolist() != expected_keys):
                    raise ValueError(f"Packed node {i} in row {row} has incorrect token, position or mask")
            row_layout.append(dict(
                row=row, frontier=frontier, tokens=plan.tokens.copy(), parents=plan.parents.copy(),
                chains=chains, visible=visible[row], logical_positions=actual_positions[row]))
        last.update(layout=row_layout, start=start, width=tokens.shape[1], attention_dtype=str(attention.dtype))
        ledger["rounds"] += 1
        ledger["live_queries"] += sum(len(v["tokens"]) for v in row_layout)
        return tokens, positions, attention

    def capture_pack(cache, paths, frontiers, start, width):
        # Compare copied cache entries across the first and last transformer layer.
        snapshots = []
        for layer_index in (0, len(cache.layers)-1):
            layer = cache.layers[layer_index]
            for name in ("keys", "values"):
                tensor = getattr(layer, name)
                for row, path in enumerate(paths):
                    if path:
                        prev = tensor[row, :, [start+i for i in path]].clone()
                        snapshots.append((tensor, row, frontiers[row], len(path), prev))
        actual = pack(cache, paths, frontiers, start, width)
        expected = [frontier+len(path) for frontier, path in zip(frontiers, paths)]
        if list(actual[0]) != expected or actual[1] != max(expected):
            raise ValueError(f"Pack changed the logical frontiers: {actual}, expected {expected}")
        for tensor, row, start_of_commit, length, prev in snapshots:
            curr = tensor[row, :, start_of_commit:start_of_commit+length]
            if not torch.equal(prev, curr):
                raise ValueError("Packed KV slots did not preserve the selected ancestry")
        ledger["verified_cache_slots"] += sum(len(path) for path in paths)

        logits = head_outputs[-1]
        for row, path in enumerate(paths):
            if not path or row in ledger["first_divergence"]:
                continue
            n = frontiers[row] - prompt_width + 1
            pred = logits[row, path].argmax(dim=-1).tolist()
            for j, token in enumerate(pred):
                if token == native[row][n+j]:
                    continue
                lay = last["layout"][row]
                node = path[j]
                if [lay["tokens"][k] for k in lay["chains"][node]] != native[row][n-1:n+j]:
                    raise ValueError("First divergence was reached on a different consumed prefix")
                ledger["first_divergence"][row] = dict(
                    output_index=n+j, node=node, physical_start=start, physical_width=width,
                    frontier=frontiers[row], row_plan_tokens=lay["tokens"], row_plan_parents=lay["parents"],
                    row_plan_positions=lay["logical_positions"], allowed_kv_slots=lay["visible"][node].nonzero().flatten().tolist(),
                    committed_node_path=list(path), attention_dtype=last["attention_dtype"],
                    cache_commits=[dict(source=start+k, destination=frontiers[row]+i) for i,k in enumerate(path)],
                    tree_logits=logits[row, node].detach().cpu().clone().float())
                break
        if len(head_outputs) > 1:
            del head_outputs[:-1]
        return actual

    env["_stage"], env["_pack"] = capture_stage, capture_pack
    try:
        with record_head(model, head_outputs):
            yield ledger
    finally:
        env["_stage"], env["_pack"] = stage, pack


def contrasts(reference, packed):
    anchor, other = int(reference.argmax()), int(packed.argmax())
    top_ref = reference.topk(2)
    top_packed = packed.topk(2)
    difference = packed-reference
    local = max(abs(float(reference[anchor])), abs(float(reference[other])), 1.0)
    exponent = int(torch.frexp(torch.tensor(local)).exponent) - 1
    unit = 2.0**(exponent-7)
    margin = float(reference[anchor]-reference[other])
    erosion = margin-float(packed[anchor]-packed[other])
    return dict(reference_winner=anchor, packed_winner=other,
                ref_top2_ids=top_ref.indices.tolist(), ref_top2_logits=top_ref.values.tolist(),
                tree_top2_ids=top_packed.indices.tolist(), tree_top2_logits=top_packed.values.tolist(),
                reference_winner_runner_margin=float(top_ref.values[0]-top_ref.values[1]),
                reference_margin_vs_packed_winner=margin, signed_pair_erosion=erosion, bfloat16_ulp_local=unit,
                max_abs_difference=float(difference.abs().max()), rms_difference=float(difference.square().mean().sqrt()),
                reranked=(erosion >= margin and anchor != other), near_tie_within_two_ulp=margin <= 2*unit)


def recompute(model, consumed, trace_backend=False):
    ids = torch.tensor(consumed, device=next(model.parameters()).device)[None]
    if not trace_backend:
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        return model.lm_head(h)[0].float().cpu(), []
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        logits = model.lm_head(h)[0].float().cpu()
    names = sorted({value.key for value in profile.key_averages() if "attention" in value.key.lower()})
    return logits, names


def case_groups(receipt, batch):
    """Choose the earliest two groups with archived mismatches per task."""
    selected = []
    for task in legacy.DATASETS:
        rows = [x for x in receipt["pairs"] if x["batch"] == batch and x["task"] == task
                and x["arms"]["hf_graph"]["tokens"] != x["arms"]["rom_graph"]["tokens"]]
        selected.extend(rows[:2])
    return selected


@torch.inference_mode()
def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    rows, metadata, args = frozen_inputs(out)
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    model, tokenizer = p.load_model(args.model, args.dtype, device, args.attn_implementation)
    rom, rom_meta = p.load_rom(args, device)
    cert = p.configure_tree(rom, rom_meta, args, device)
    decode, verifier = p.verifier_decoder(args)
    pad = p.pad_id_for(tokenizer, p.stop_ids(model, tokenizer))
    config = legacy.make_generation_config(model, pad)
    tokens_by_id = {r["id"]: p.group_prompts(tokenizer, [r], pad)[0][0].tolist() for r in rows}
    cases, records = [], []
    receipt = read("q8.json")
    for batch in (1, 4):
        native_arena = TargetGraphArena(model, batch, legacy.CAPACITY, (1,))
        tree_arena = TargetGraphArena(model, batch, legacy.CAPACITY, legacy.ROM_WIDTHS)
        for group in case_groups(receipt, batch):
            group_inputs = [tokens_by_id[key] for key in group["ids"]]
            inputs, mask = (x.to(device) for x in p.padded(group_inputs, pad))
            native_head = []
            with record_head(model, native_head):
                native = legacy.measure_hf(model, (inputs, mask), config, native_arena)["tokens"]
            assert len(native_head) == legacy.BUDGET
            with record_tree(model, decode, inputs, mask, native) as trace:
                rom_tokens, _ = p.measure(
                    model, decode, rom, (inputs, mask), device, legacy.BUDGET, args.k, True,
                    tree_certificate=cert, tree_prune_ratio=args.tree_prune_ratio,
                    fixed_shortlist=args.fixed_shortlist, tree_protected_depth=args.tree_protected_depth,
                    tree_rank_routing=args.tree_rank_routing, target_graph=tree_arena)
            rom_tokens = rom_tokens.tolist()
            trace_counts = {k: v for k,v in trace.items() if k != "first_divergence"}
            records.append(dict(batch=batch, task=group["task"], ids=group["ids"], **trace_counts))
            for row, (base, result) in enumerate(zip(native, rom_tokens)):
                diff = next((i for i, (a, b) in enumerate(zip(base, result)) if a != b), None)
                if diff is None:
                    assert row not in trace["first_divergence"]
                    continue
                if diff == 0:
                    raise ValueError("The native and tree prefill tokens differ")
                entry = trace["first_divergence"][row]
                assert entry["output_index"] == diff
                tree = entry.pop("tree_logits")
                reference = model_last(native_head[diff])[row].float().cpu()
                assert reference.argmax() == base[diff] and tree.argmax() == result[diff]
                consumed = group_inputs[row] + base[:diff]
                bf16, operators = recompute(model, consumed, trace_backend=not cases)
                numeric = contrasts(reference, tree)
                # A same-prefix recomputation is independent of both generation caches.
                file = out / f"case-{len(cases):03d}.pt"
                torch.save(dict(native=reference, tree=tree, bf16_fresh=bf16), file)
                cases.append(dict(batch=batch, prompt_id=group["ids"][row], task=group["task"],
                                  consumed_ids=consumed, raw_logits=file.name, **entry, **numeric,
                                  bf16_fresh_winner=int(bf16.argmax()), bf16_fresh_backend_ops=operators))
            del native_head
            print(f"B={batch} group {group['ids'][0]} checked, {len(cases)} divergences", flush=True)
        del native_arena, tree_arena
        torch.cuda.empty_cache()

    if cases:
        # Release graph objects first. Float32 recomputation uses identical stored BF16 weights.
        del rom, cert
        torch.cuda.empty_cache()
        model.float()
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            for result in cases:
                fp32, operators = recompute(model, result["consumed_ids"], trace_backend=result is cases[0])
                path = out/result["raw_logits"]
                recovered = torch.load(path, map_location="cpu", weights_only=True)
                recovered["fp32_fresh"] = fp32
                replacement = path.with_suffix(".with_fp32")
                torch.save(recovered, replacement)
                replacement.replace(path)
                info = fp32.topk(2)
                result["fp32_fresh_top2_ids"] = info.indices.tolist()
                result["fp32_fresh_top2_values"] = info.values.tolist()
                result["fp32_fresh_pair_gap"] = float(fp32[result["reference_winner"]]-fp32[result["packed_winner"]])
                result["fp32_fresh_backend_ops"] = operators
    with (out/"divergences.jsonl").open("x") as handle:
        for row in cases:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    p.save_json(out/"correctness_summary.json", dict(
        classification="case-enriched historical diagnostic",
        tape_sha256=p.file_digest(out/"divergences.jsonl"), verifier_sha256=verifier, rom_sha256=rom_meta["sha256"],
        legacy_cohort_sha256=metadata["cohort_sha256"], scope="graph B=1/4 with observed v0 widths",
        cache_layers_checked=[0, model.config.num_hidden_layers-1], groups=records, cases=len(cases),
        source_sha256=p.file_digest(__file__), near_tie_two_ulp=sum(v["near_tie_within_two_ulp"] for v in cases),
        fp32_fresh_winner_in_observed_pair=sum(v["fp32_fresh_top2_ids"][0] in
                                                (v["reference_winner"], v["packed_winner"]) for v in cases)))


if __name__ == "__main__":
    main()

"""Verify compacted target rows against a full-prefix FP64 oracle."""

import argparse
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from benchmarks.check_tree_certificate import make_certificate, specimen
from benchmarks.check_verify import oracle, stopping_lengths
from benchmarks.paired_rom import verifier_decoder
from src.retiring_verifier import RetiringTargetGraph
from src.stacked_cache import LayerStackCache
from src.target_graph import TargetGraphArena


class EagerStackedArena:
    def __init__(self, model, batch, capacity, widths):
        self.model, self.batch, self.capacity, self.widths = model, batch, capacity, widths
        self.offsets = torch.arange(capacity)
        self.cache = LayerStackCache(config=model.config, max_cache_len=capacity)
        self.cache.early_initialization(batch, model.config.num_key_value_heads, model.config.head_dim,
                                        model.dtype, torch.device("cpu"))
        self.capture_seconds = 0.0

    def reset(self):
        torch._foreach_zero_([layer.cumulative_length for layer in self.cache.layers])

    def verify(self, tokens, positions, attention):
        return self.model.model(input_ids=tokens, position_ids=positions, attention_mask=attention,
                                past_key_values=self.cache, use_cache=True).last_hidden_state


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--balanced", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(6540)
    device = torch.device("cuda" if args.capture else "cpu")
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, pad_token_id=0,
    )).double().to(device).eval()
    caps = {1: 28, 2: 16, 3: 12, 4: 12}
    if args.balanced:
        from src.balanced_retirement import capacities
        caps = capacities(8, 4)
    graph_widths = tuple(sorted({4, 8, *caps.values()}))
    arenas = {}
    for batch in range(1, 5):
        widths = (tuple(width for width in graph_widths if width <= caps[batch]) if args.balanced
                  else graph_widths if batch == 1 else graph_widths[:3])
        if args.capture:
            arena = TargetGraphArena(model, batch, 64, widths, cache_type=LayerStackCache)
        else:
            arena = EagerStackedArena(model, batch, 64, widths)
        arenas[batch] = arena
    decode, _ = verifier_decoder(SimpleNamespace(
        target_graph="retire", stacked_kv=True, packed_stage=True, frozen_source_dir=None,
        balanced_retirement=args.balanced,
    ))
    prompts = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7], [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]], device=device)
    for wide_tail in ((False,) if args.balanced else (False, True)):
        graph = RetiringTargetGraph(arenas, graph_widths, wide_tail=wide_tail)
        for inputs in (prompts, prompts.flip(0)):
            mask = inputs.ne(0)
            limit = 19
            sequences, _, _ = oracle(model, inputs, mask, limit)
            eos = {sequences[0][2], sequences[1][3], sequences[2][4]}
            lengths = stopping_lengths(sequences, eos)
            expected = torch.tensor([seq[:n] + [0] * (max(lengths) - n) for seq, n in zip(sequences, lengths)], device=device)
            rom = specimen(model).to(device)
            rom.config.update(tree_fanout=8, tree_query_budget=caps[4])
            if args.balanced:
                rom.config["balanced_retirement_caps"] = caps
            result, stats = decode(
                model, inputs, mask, limit, rom, tree=True, k=6, tree_certificate=make_certificate(rom, 5.0),
                tree_rank_routing=True, tree_prune_ratio=20.0, tree_protected_depth=4, eos_token_id=sorted(eos),
                target_graph=graph, profile=True,
            )
            torch.testing.assert_close(result, expected)
            assert lengths == stats["lengths"]
            assert stats["retirement_cache_transfers"] >= 1
            assert stats["retirement_rounds"] >= 1
            rectangular = 4 * sum(width * stats.get(f"target_graph_width_{width}_calls", 0) for width in graph_widths)
            assert stats["verify_active_row_tokens"] <= stats["verify_scheduled_row_tokens"] < rectangular
            if args.balanced:
                assert stats["verify_scheduled_row_tokens"] <= 32 * stats["verify_calls"]
        print(f"{device.type} retirement preserves exact cached outputs and physical query accounting, wide tail {wide_tail}")


if __name__ == "__main__":
    main()

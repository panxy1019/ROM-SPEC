"""Validate stacked KV storage with branch moves and independent EOS stopping."""

from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from benchmarks.check_tree_certificate import make_certificate, specimen
from benchmarks.check_verify import oracle, stopping_lengths
from benchmarks.paired_rom import verifier_decoder
from src.packed_stage import stage_packed
from src.stacked_cache import LayerStackCache, pack_layers
from src.verify import _Proposal, _stage


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(6540)
    config = Qwen3Config(
        vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
    )
    model = Qwen3ForCausalLM(config).double().eval()
    cache = LayerStackCache(config, max_cache_len=16)
    keys = torch.arange(3 * 16 * 8, dtype=torch.float64).reshape((3, 1, 16, 8))
    for i in range(2):
        cache.update(keys + i, -keys - i, i)
        cache.layers[i].cumulative_length.fill_(10)
    before = cache.storage.clone()
    frontiers, start = pack_layers(cache, ((0, 2, 4), (0, 3), ()), (5, 3, 4), 5, 5)
    assert frontiers == [8, 5, 4] and start == 8
    torch.testing.assert_close(cache.storage[:, :, 0, :, 5:8], before[:, :, 0, :, [5, 7, 9]])
    torch.testing.assert_close(cache.storage[:, :, 1, :, 3:5], before[:, :, 1, :, [5, 8]])
    torch.testing.assert_close(cache.storage[:, :, 2], before[:, :, 2])
    assert all(int(layer.cumulative_length) == 8 for layer in cache.layers)

    decode, _ = verifier_decoder(SimpleNamespace(stacked_kv=True, packed_stage=True, frozen_source_dir=None))
    ids = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7],
                        [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]])
    plans = [_Proposal([3, 5, 9, 7], [-1, 0, 1, 0]), _Proposal([], [])]
    mask = ids[:2].ne(0)
    for width in (None, 8, 64):
        arguments = (ids[:2], mask, mask.sum(1), torch.arange(80), [7, 6], 7, plans, 0, torch.float64)
        packed = stage_packed(*arguments, static_width=width)
        reference = _stage(*arguments, static_width=width)
        for result, expected_mask in zip(packed, reference):
            torch.testing.assert_close(result, expected_mask, rtol=0, atol=0)
    for batch in (1, 4):
        group = ids[:batch]
        mask = group.ne(0)
        expected, _, _ = oracle(model, group, mask, 14)
        rom = specimen(model)
        rom.config.update(tree_fanout=8, tree_query_budget=12)
        options = dict(k=6, tree=True, tree_certificate=make_certificate(rom, 5.0),
                       tree_rank_routing=True, tree_prune_ratio=20.0, tree_protected_depth=3, profile=True)
        for eos in (set(), {expected[-1][3]}):
            lengths = stopping_lengths(expected, eos)
            output, work = decode(model, group, mask, 14, rom=rom, eos_token_id=sorted(eos), **options)
            expected_output = [row[:n] + [0] * (max(lengths) - n) for row, n in zip(expected, lengths)]
            torch.testing.assert_close(output, torch.tensor(expected_output))
            if batch == 4:
                assert work["copied_kv_slots"] > 0
        print(f"B={batch} stacked cache matches the independent oracle during branching and EOS")
    print("Overlapping KV moves and packed masks agree with their independent references")


if __name__ == "__main__":
    main()

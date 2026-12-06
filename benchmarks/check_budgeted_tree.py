"""Check capped ancestry and independent EOS stopping against full-prefix inference."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from benchmarks.check_tree_certificate import make_certificate, specimen
from benchmarks.check_verify import oracle, stopping_lengths
from src.verify import decode


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(6540)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
    )).double().eval()
    ids = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7],
                        [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]])
    for batch in (1, 4):
        group = ids[:batch]
        mask = group.ne(0)
        expected, _, _ = oracle(model, group, mask, 14)
        eos = {expected[-1][3]}
        for limit in (4, 12):
            rom = specimen(model)
            rom.config.update(tree_fanout=8, tree_query_budget=limit)
            rom.compile_drafter(backend="eager")
            certificate = make_certificate(rom, 5.0)
            for finishes in (set(), eos):
                lengths = stopping_lengths(expected, finishes)
                result, stats = decode(
                    model, group, mask, 14, rom, k=6, tree=True, tree_certificate=certificate,
                    tree_rank_routing=True, tree_prune_ratio=20.0, tree_protected_depth=2,
                    eos_token_id=sorted(finishes), pad_token_id=0, profile=True,
                )
                assert stats["max_verify_queries_per_row"] <= limit
                assert stats["certificate_checks"] == stats["head_active_row_tokens"]
                assert stats["lengths"] == lengths
                longest = max(lengths)
                correct = [row[:n] + [0] * (longest - n) for row, n in zip(expected, lengths)]
                torch.testing.assert_close(result, torch.tensor(correct))
            print(f"B={batch} query budget {limit} respects ancestry, EOS and the independent oracle")


if __name__ == "__main__":
    main()

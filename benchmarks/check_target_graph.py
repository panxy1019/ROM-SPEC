"""Validate graph-shaped masks, resets and rollback against sequential generation."""

import argparse
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import StaticCache

from benchmarks.check_tree_certificate import make_certificate, specimen
from benchmarks.check_verify import oracle
from benchmarks.paired_rom import verifier_decoder
from src.stacked_cache import LayerStackCache
from src.target_graph import TargetGraphArena
from src.verify import decode


class EagerArena:
    """Run the graph-shaped inputs eagerly to exercise the portable verifier control flow."""

    def __init__(self, model, batch, capacity, widths):
        self.model, self.batch, self.capacity, self.widths = model, batch, capacity, widths
        self.offsets = torch.arange(capacity)
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.cache.early_initialization(batch, model.config.num_key_value_heads, model.config.head_dim,
                                        model.dtype, torch.device("cpu"))

    def reset(self):
        for layer in self.cache.layers:
            layer.cumulative_length.zero_()

    width_for = TargetGraphArena.width_for

    def verify(self, tokens, positions, attention):
        return self.model.model(
            input_ids=tokens, position_ids=positions, attention_mask=attention,
            past_key_values=self.cache, use_cache=True,
        ).last_hidden_state


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--architecture", choices=("qwen", "llama"), default="qwen")
    parser.add_argument("--stacked", action="store_true", help="Validate replay with layer-stacked KV storage")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(6540)
    device = torch.device("cuda" if args.capture else "cpu")
    if args.stacked and not args.capture:
        parser.error("The stacked arena smoke test uses CUDA replay")
    arena_type = TargetGraphArena if args.capture else EagerArena
    active_decode = decode
    options = {}
    if args.stacked:
        active_decode, _ = verifier_decoder(SimpleNamespace(stacked_kv=True, frozen_source_dir=None))
        options["cache_type"] = LayerStackCache
    config_type, model_type = (LlamaConfig, LlamaForCausalLM) if args.architecture == "llama" else (Qwen3Config, Qwen3ForCausalLM)
    cfg = config_type(vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0)
    model = model_type(cfg).double().to(device).eval()
    inputs = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7],
                           [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]], device=device)
    for b in (1, 4):
        graph = arena_type(model, b, 48, (2, 8, 16, 25), **options)
        for group in (inputs[:b], inputs.flip(1)[:b]):
            rom = specimen(model).to(device)
            cert = make_certificate(rom, 5.0)
            mask = group.ne(0)
            expected = torch.tensor(oracle(model, group, mask, 13)[0], device=device)
            result, stats = active_decode(
                model, group, mask, 13, rom, k=6, tree=True,
                tree_certificate=cert, tree_prune_ratio=2., tree_protected_depth=2,
                target_graph=graph, profile=True,
            )
            torch.testing.assert_close(expected, result)
            scheduled = sum(width * stats.get(f"target_graph_width_{width}_calls", 0) for width in graph.widths)
            assert b * scheduled == stats["verify_scheduled_row_tokens"]
        print(f"{args.architecture} {device.type} B={b} reuse, ancestry and physical-width accounting match the oracle")


if __name__ == "__main__":
    main()

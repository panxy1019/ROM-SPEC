"""Check fixed-shortlist certification against independent tiny-model generation."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from benchmarks.check_verify import oracle
from src.certificate import StateCertificate, rom_signature
from src.rom import ROMSpec
from src.verify import decode


def specimen(model):
    d = model.config.hidden_size
    vocab = model.config.vocab_size
    rank = 4
    eye = torch.eye(rank)
    config = {
        "basis_mode": "final", "hidden_size": d, "dynamics": "ridge",
        "tree_beam": 4, "tree_depth": 6, "tree_branch_margin": 20.0,
        "tensor_beam": True, "primary_first": True, "shortlist_ids": list(range(vocab)),
    }
    buffers = {
        "basis": torch.eye(d, rank), "center": torch.zeros(d),
        "feature_scale": torch.ones(d), "latent_scale": torch.ones(rank),
        "embedding_lookup": model.model.embed_tokens.weight[:, :rank].detach().float().contiguous(),
        "head_weight": model.lm_head.weight[:, :rank].detach().float().contiguous(),
        "head_bias": torch.zeros(vocab), "ridge_weight": torch.cat((0.8 * eye, 0.2 * eye)),
        "ridge_bias": torch.zeros(rank), "error_thresholds": torch.full((2, 7), 0.05),
    }
    return ROMSpec(config, buffers).eval()


def make_certificate(rom, uncertainty):
    return StateCertificate(
        mean=torch.zeros(5), deviation=torch.ones(5), coefficient=torch.zeros(5),
        intercept=torch.tensor(-12.), supported=torch.tensor([False, True, True, True, True, True, True]),
        multiplier=uncertainty, metadata={
            "rom": rom_signature(rom), "tree_certificate": True,
            "shortlist_size": 40, "conformal_mode": "additive",
            "rank_routing": {
                "center": [0.] * 7, "scale": [1.] * 7,
                "coefficients": [[0.1, -0.1, 0.] for _ in range(7)], "bias": [0., 0., 0.],
            },
        },
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(6540)
    cfg = Qwen3Config(vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0)
    model = Qwen3ForCausalLM(cfg).double().eval()
    ids = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7],
                        [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]])
    for b in (1, 4):
        group = ids[:b]
        mask = group.ne(0)
        expected = torch.tensor(oracle(model, group, mask, 14)[0])
        rom = specimen(model)
        control, ordinary = decode(model, group, mask, 14, rom, k=6, tree=True,
                                   shortlist=rom.shortlist_ids(size=40), profile=True)
        low = make_certificate(rom, 0.0)
        certain, stats = decode(model, group, mask, 14, rom, k=6, tree=True, tree_certificate=low)
        assert stats["certified_top_one"] > 0
        torch.testing.assert_close(expected, certain)
        high = make_certificate(rom, 25.0)
        rom.compile_drafter(backend="eager")
        uncertain, stats = decode(model, group, mask, 14, rom, k=6, tree=True,
                                  tree_certificate=high, tree_prune_ratio=2.0,
                                  tree_protected_depth=2, tree_rank_routing=True, profile=True)
        assert stats["ratio_pruned_tails"] > 0 and stats["certified_top_one"] == 0
        assert stats["max_verify_queries_per_row"] < ordinary["max_verify_queries_per_row"]
        assert stats["certificate_checks"] == stats["head_active_row_tokens"]
        torch.testing.assert_close(expected, uncertain)
        torch.testing.assert_close(expected, control)
        print(f"B={b} compiled tree, strict winner pruning, and protected high-ratio pruning match oracle")


if __name__ == "__main__":
    main()

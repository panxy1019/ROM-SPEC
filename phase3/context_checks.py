"""CPU checks for zero fall-through, shared branch context and greedy replay boundaries."""

from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

from phase3.context_model import R2_ARMS, ContextROM, load_context_rom, save_context_checkpoint, sha256_file
from phase3.context_train import make_panel, model_budget, replay_chain, replay_tree, train_windows
from src.rom import ROMSpec
from src.tensor_beam import _roll


def base_fixture() -> ROMSpec:
    return ROMSpec(
        {"dynamics": "swiglu", "network_hidden": 24, "hidden_size": 128, "basis_mode": "final",
         "shortlist_ids": list(range(8192))},
        {"basis": torch.eye(128), "center": torch.zeros(128), "feature_scale": torch.ones(128),
         "latent_scale": torch.ones(128), "embedding_lookup": torch.randn(8200, 64),
         "head_weight": torch.randn(8200, 128), "head_bias": torch.zeros(8200),
         "ridge_weight": torch.randn(192, 128) / (192 ** 0.5), "ridge_bias": torch.randn(128),
         "error_thresholds": torch.zeros(2, 4)},
    )


class ContextChecks(unittest.TestCase):
    def test_zero_adapter_and_shared_branch_state(self):
        torch.manual_seed(9)
        base = base_fixture()
        model = ContextROM(base, "A5")
        z = torch.randn(2, 8, 128)
        layers = torch.randn(2, 8, 2, 32)
        tokens = torch.randint(0, 8192, (2, 8))
        valid = torch.tensor([[False] * 7 + [True], [True] * 8])
        context = model.encode_context(z, layers, tokens, valid)
        altered_z = z.masked_fill(~valid[..., None], float("nan"))
        altered_layers = layers.masked_fill(~valid[..., None, None], float("nan"))
        self.assertTrue(torch.equal(context, model.encode_context(altered_z, altered_layers, tokens, valid)))
        self.assertTrue(torch.allclose(
            context[:1], model.encode_context(z[:1, -1:], layers[:1, -1:], tokens[:1, -1:], valid[:1, -1:]),
            atol=1e-7, rtol=1e-6,
        ))
        seed = z[:, -1]
        chosen = tokens[:, -1].contiguous()
        plain, _ = base._advance(seed, seed, chosen)
        corrected, returned = model._advance(seed, context, chosen)
        self.assertTrue(torch.equal(plain, corrected))
        self.assertIs(context, returned)
        shortlist = base.shortlist_ids(size=8192)
        self.assertTrue(torch.equal(base.logits(plain, shortlist), base.logits(corrected, shortlist)))
        head = base.prepare_head(shortlist)
        plain_model = ContextROM(base, "A0")
        fixed = (chosen, chosen.new_full((2,), 4), *head, seed.new_full((4,), -torch.inf),
                 chosen.new_empty((0,)), 4, 2, 6.0)
        self.assertTrue(torch.equal(_roll(plain_model, seed, seed, *fixed), _roll(model, seed, context, *fixed)))
        labels = torch.arange(8).repeat(2, 1)
        available = torch.ones_like(labels, dtype=torch.bool)
        tree0, _ = replay_tree(plain_model, seed, seed, chosen, labels, available, head, set())
        tree5, _ = replay_tree(model, seed, context, chosen, labels, available, head, set())
        self.assertTrue(torch.equal(tree0, tree5))
        with torch.no_grad():
            model.correction[-1].weight.normal_(std=0.03)
        split_c = context.index_select(0, torch.tensor([0, 0, 1]))
        split_z = seed.index_select(0, torch.tensor([0, 0, 1]))
        split_tokens = torch.tensor([5, 9, 12])
        before = split_c.clone()
        joined, returned = model._advance(split_z, split_c, split_tokens)
        self.assertTrue(torch.equal(before, returned))
        self.assertIs(returned, split_c)
        independent, _ = model._advance(split_z[1:2], split_c[1:2], split_tokens[1:2])
        self.assertTrue(torch.allclose(joined[1:2], independent, atol=1e-5, rtol=1e-5))
        with TemporaryDirectory() as folder:
            source, adapter = Path(folder) / "qwen-scaled.pt", Path(folder) / "A5.pt"
            base.save(source)
            save_context_checkpoint(adapter, model, sha256_file(source), projection={}, metadata={})
            restored = load_context_rom(source, adapter)
            self.assertTrue(torch.equal(joined, restored._advance(split_z, split_c, split_tokens)[0]))

    def test_real_closed_loop_and_eos(self):
        class Predictor:
            def __init__(self):
                self.inputs = []

            def _advance(self, z, memory, token):
                self.inputs.append(token.tolist())
                return torch.nn.functional.one_hot((token + 1).remainder(4), 4).float(), memory

        # One row matches through EOS. The other misses immediately and never consumes a teacher token.
        model = Predictor()
        z = torch.zeros(2, 4)
        roots = torch.tensor([0, 0])
        labels = torch.tensor([[1, 2, 3], [2, 2, 3]])
        available = torch.ones_like(labels, dtype=torch.bool)
        reached, matches = replay_chain(
            model, z, z, roots, labels, available,
            (torch.eye(4), torch.zeros(4), torch.arange(4)), torch.tensor([2]),
        )
        self.assertEqual(model.inputs, [[0, 0], [1]])
        self.assertEqual(reached.tolist(), [[True, True, False], [True, False, False]])
        self.assertEqual(matches.tolist(), [[True, True, False], [False, False, False]])

    def test_r2_budget_gradient_and_reload(self):
        torch.manual_seed(11)
        z = torch.randn(3, 8, 128)
        layers = torch.randn(3, 8, 2, 32)
        tokens = torch.randint(0, 8192, (3, 8))
        valid = torch.ones(3, 8, dtype=torch.bool)
        shape = (3, 128)
        seed = z[:, -1]
        picked = tokens[:, -1]
        with TemporaryDirectory() as folder:
            source = Path(folder) / "qwen-scaled.pt"
            initial = base_fixture()
            initial.residual.down.weight.data.normal_(std=0.02)
            initial.save(source)
            base_hash = sha256_file(source)
            f0, _ = initial._advance(seed, seed, picked)
            budgets = {}
            for arm in R2_ARMS:
                model = ContextROM(ROMSpec.load(source), arm)
                context = model.encode_context(z, layers, tokens, valid)
                predicted, memory = model._advance(seed, context, picked)
                self.assertEqual(predicted.shape, shape)
                self.assertIs(memory, context)
                if arm in ("A2-FT", "A5-FT", "B3-A2", "B3"):
                    self.assertTrue(torch.equal(predicted, f0), arm)
                else:
                    self.assertFalse(torch.equal(predicted, f0), arm)
                predicted.square().mean().backward()
                for name, module in model.adapter_modules().items():
                    if name == "encoder" and arm in ("A2-FT", "A5-FT", "B3-A2", "B3"):
                        continue  # A zero last layer defers encoder gradient until the second update.
                    self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in module.parameters()), arm)
                self.assertIsNone(model.base.ridge_weight.grad)
                self.assertIsNone(model.base.head_weight.grad)
                nearest = model_budget(model)
                budgets[arm] = nearest["trainable_params"]
                self.assertEqual(nearest["persistent_z_per_node_dim"], 128)
                self.assertEqual(nearest["context_dim"], 64)
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-1e-2)
                adapter = Path(folder) / f"{arm}.pt"
                save_context_checkpoint(adapter, model, base_hash, projection={}, metadata={})
                restored = load_context_rom(source, adapter)
                observed = [m._advance(seed, m.encode_context(z, layers, tokens, valid), picked)[0] for m in (model, restored)]
                self.assertTrue(torch.equal(*observed), arm)
            self.assertLess(abs(budgets["A5-FT"] - budgets["A2-FT"]), 384)
            self.assertLess(abs(budgets["B3"] - budgets["B3-A2"]), 384)
            for arm in ("B6", "B7"):
                self.assertLess(abs(budgets[arm] - budgets["A5-FT"]), 384)

    def test_archived_rows_cannot_cross_trajectory_or_greedy_mismatch(self):
        data = {
            "z": torch.zeros(11, 128), "token": torch.tensor([0, 1, 2, 2, 3, 5, 1, 2, 3, 4, 5]),
            "winner": torch.tensor([1, 2, 9, 3, 5, 9, 2, 3, 4, 5, 9]),
            "trajectory": torch.tensor([0] * 6 + [1] * 5), "position": torch.tensor([*range(6), *range(5)]),
            "prompt": torch.tensor([True, False, False, False, False, False, True, False, False, False, False]),
            "records": {i: {"prompt_length": 1, "prompt_id": f"p{i}", "domain": "text"} for i in range(2)},
        }
        eos = torch.tensor([9])
        self.assertEqual(train_windows(data, eos).tolist(), [0, 1, 6])
        panel = make_panel(data, (0,), eos)
        self.assertEqual(panel.valid.sum(1).tolist(), [2, 4])


if __name__ == "__main__":
    unittest.main()

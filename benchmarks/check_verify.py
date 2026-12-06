"""CPU full-prefix greedy oracles for chain and tree verification."""
from types import SimpleNamespace

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from src.rom import ROMSpec
from src.verify import _pack, decode


def oracle(model, ids, mask, budget):
    sequences, final_states, middle_states = [], [], []
    for row, present in zip(ids, mask):
        prefix = row[present][None]
        sequence, final, middle = [], [], []
        for _ in range(budget):
            output = model.model(input_ids=prefix, use_cache=False, output_hidden_states=True)
            hidden = output.last_hidden_state[:, -1]
            token = model.lm_head(hidden).argmax(dim=-1)
            sequence.append(int(token))
            final.append(hidden[0])
            middle.append(output.hidden_states[model.config.num_hidden_layers // 2][0, -1])
            prefix = torch.cat((prefix, token[:, None]), dim=1)
        sequences.append(sequence)
        final_states.append(torch.stack(final))
        middle_states.append(torch.stack(middle))
    return sequences, torch.stack(final_states), torch.stack(middle_states)


def stopping_lengths(sequences, eos):
    return [next((index + 1 for index, token in enumerate(row) if token in eos), len(row)) for row in sequences]


class ScriptedROM:
    """Make rows retire at different rates, and force an accepted alternate branch."""
    requires_middle = True
    error_thresholds = torch.full((2, 16), 0.2)

    def __init__(self, reference, width, vocab_size, *, tree=False, eos=()):
        self.sequences, self.final, self.middle = reference
        self.width = width
        self.vocab_size = vocab_size
        self.tree = tree
        self.stops = stopping_lengths(self.sequences, eos)
        self.counts = [1] * len(self.sequences)

    def initial_state(self, final, middle):
        for row, count in enumerate(self.counts):
            if count == self.stops[row]:
                continue
            torch.testing.assert_close(final[row], self.final[row, count - 1], rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(middle[row], self.middle[row, count - 1], rtol=1e-6, atol=1e-7)
        return final

    def rollout(self, state, max_tokens, *, first_token, shortlist=None, halt=False):
        assert not halt
        tokens, seconds, margins = [], [], []
        for row, sequence in enumerate(self.sequences):
            count = self.counts[row]
            anchor = int(first_token[row])
            assert anchor == sequence[count - 1]
            future = [sequence[min(count + offset, len(sequence) - 1)] for offset in range(max_tokens - 1)]
            alternate = [(token + 1) % self.vocab_size for token in future]
            confidence = [1.0] * len(future)
            if count < self.stops[row]:
                width = min(self.width, len(sequence) - count - 1)
                accepted = width + 1
                if row % 2 == 0 and width:
                    fork = min(1, width - 1)
                    future[fork], alternate[fork] = alternate[fork], future[fork]
                    confidence[fork] = 0.1
                    accepted = fork + 1 + int(self.tree)
                self.counts[row] = min(count + accepted, self.stops[row])
            tokens.append([anchor, *future])
            seconds.append([-1, *alternate])
            margins.append([float("inf"), *confidence])
        return SimpleNamespace(
            tokens=torch.tensor(tokens), second_tokens=torch.tensor(seconds),
            margins=torch.tensor(margins), lengths=torch.full((len(tokens),), max_tokens),
            draft_forward_calls=max_tokens, head_calls=max_tokens - 1,
        )


def check_provenance(stats):
    fields = ("matched_draft", "bonus_tokens", "correction_tokens", "target_only_tokens")
    by_row = [stats[f"{field}_per_row"] for field in fields]
    assert [sum(row) for row in zip(*by_row)] == stats["committed_by_verification_per_row"]
    assert sum(stats[field] for field in fields) == stats["committed_by_verification"]


def check_aligned_commit():
    layers = [SimpleNamespace(cumulative_length=torch.tensor(14)) for _ in range(2)]
    cache = SimpleNamespace(layers=layers)
    # These layers have no KV tensors. An aligned chain needs only its counter update.
    frontiers, start = _pack(cache, [[0, 1]] * 4, [10] * 4, 10, 4)
    assert frontiers == [12] * 4 and start == 12
    assert all(int(layer.cumulative_length) == 12 for layer in layers)


def check_model(model, ids, mask):
    budget, width = 17, 3
    reference = oracle(model, ids, mask, budget)
    sequences = reference[0]
    expected = torch.tensor(sequences)
    baseline, target = decode(model, ids, mask, budget, profile=True)
    torch.testing.assert_close(baseline, expected)
    assert target["verify_calls"] == budget - 1 and target["prefill_calls"] == 1
    assert target["committed_by_verification"] == len(ids) * (budget - 1)
    assert target["verify_wall_seconds"] > 0 and target["prefill_wall_seconds"] > 0
    assert target["draft_wall_seconds"] == 0 and target["draft_calls"] == 0
    assert target["target_only_tokens"] == len(ids) * (budget - 1)
    assert target["prefill_active_row_tokens_per_row"] == mask.sum(1).tolist()
    check_provenance(target)

    calls = {}
    for tree, gate in [(False, None), (True, None), (False, True), (True, True), (True, 0.4)]:
        rom = ScriptedROM(reference, width, model.config.vocab_size, tree=tree)
        actual, stats = decode(model, ids, mask, budget, rom, k=width, tree=tree, gate=gate, profile=True)
        torch.testing.assert_close(actual, expected)
        assert stats["lengths"] == [budget] * len(ids)
        assert stats["draft_rounds"] <= stats["verify_calls"]
        assert stats["draft_calls"] == stats["head_calls"] + stats["draft_rounds"]
        assert stats["matched_draft"] > 0 and stats["draft_wall_seconds"] > 0
        assert stats["committed_by_verification"] == len(ids) * (budget - 1)
        assert stats["prefill_calls"] == 1
        assert stats["bonus_tokens"] > 0 or not tree
        check_provenance(stats)
        calls[tree, gate] = stats["verify_calls"]
    assert calls[True, None] < calls[False, None]
    assert calls[True, True] < calls[False, True]

    if len(ids) > 1:
        # Finish one row in prefill while others continue through staged branches.
        eos = [sequences[0][0]]
        lengths = stopping_lengths(sequences, set(eos))
        assert min(lengths) != max(lengths)
        pad = model.config.vocab_size - 1
        expected = torch.tensor([row[:size] + [pad] * (max(lengths) - size) for row, size in zip(sequences, lengths)])
        rom = ScriptedROM(reference, width, model.config.vocab_size, tree=True, eos=eos)
        actual, stats = decode(
            model, ids, mask, budget, rom, k=width, tree=True,
            eos_token_id=eos, pad_token_id=pad,
        )
        torch.testing.assert_close(actual, expected)
        assert stats["lengths"] == lengths
        assert stats["committed_by_verification"] == sum(lengths) - len(ids)
        for field in ("verify_active_row_tokens", "draft_active_row_tokens", "head_active_row_tokens"):
            assert stats[f"{field}_per_row"][0] == 0
        check_provenance(stats)

    empty, stats = decode(model, ids, mask, 0, profile=True)
    assert empty.shape == (len(ids), 0)
    assert not stats["prefill_calls"] and not stats["verify_calls"]
    print(type(model).__name__, model.config._attn_implementation, f"B={len(ids)}",
          f"oracle matched, chain {calls[False, None]}, tree {calls[True, None]} verification calls", flush=True)


def check_real_rom(model, ids, mask):
    hidden = model.config.hidden_size
    rank, width, budget = 4, 3, 9
    eye = torch.eye(rank)
    head = model.lm_head.weight.detach().float()
    lookup = model.model.embed_tokens.weight.detach().float()
    config = {"basis_mode": "final", "hidden_size": hidden, "dynamics": "ridge"}
    buffers = {
        "basis": torch.eye(hidden, rank), "center": torch.zeros(hidden),
        "feature_scale": torch.ones(hidden), "latent_scale": torch.ones(rank),
        "embedding_lookup": lookup[:, :rank].contiguous(),
        "head_weight": head[:, :rank].contiguous(), "head_bias": torch.zeros(model.config.vocab_size),
        "ridge_weight": torch.cat((0.8 * eye, 0.2 * eye)), "ridge_bias": torch.zeros(rank),
        "error_thresholds": torch.full((2, width + 1), 0.2),
    }
    rom = ROMSpec(config, buffers).eval()
    expected = torch.tensor(oracle(model, ids, mask, budget)[0])
    shortlist = torch.arange(0, model.config.vocab_size, 2)
    for selected in (None, shortlist):
        actual, stats = decode(model, ids, mask, budget, rom, k=width, tree=True, shortlist=selected)
        torch.testing.assert_close(actual, expected)
        assert stats["draft_calls"] == stats["head_calls"] + stats["draft_rounds"]
        assert stats["draft_head_vocab_size"] == (model.config.vocab_size if selected is None else len(selected))
        check_provenance(stats)

    for size in (1, len(ids)):
        arguments = (model, ids[:size], mask[:size], budget, rom)
        for tree in (False, True):
            options = dict(k=width, tree=tree, gate=float("inf"), shortlist=shortlist)
            fixed, fixed_stats = decode(*arguments, **options)
            adaptive, adaptive_stats = decode(*arguments, **options, adaptive=True)
            torch.testing.assert_close(fixed, expected[:size])
            torch.testing.assert_close(adaptive, fixed)
            assert fixed_stats["draft_head_vocab_size"] == adaptive_stats["draft_head_vocab_size"] == model.config.vocab_size
            assert adaptive_stats["verify_calls"] == fixed_stats["verify_calls"]
            for key in ("matched_draft", "bonus_tokens", "correction_tokens", "target_only_tokens"):
                assert adaptive_stats[f"{key}_per_row"] == fixed_stats[f"{key}_per_row"]
            assert adaptive_stats["draft_calls"] == adaptive_stats["head_calls"] == adaptive_stats["draft_rounds"]
            for count in ("draft_calls", "head_calls", "draft_active_row_tokens", "head_active_row_tokens"):
                assert adaptive_stats[count] < fixed_stats[count], (size, tree, count)
            check_provenance(adaptive_stats)
        print(f"ROMSpec B={size} adaptive and fixed gates agree, with fewer draft and head calls", flush=True)


    eos = int(expected[0, 0])
    reference, reference_stats = decode(model, ids, mask, budget, eos_token_id=eos, pad_token_id=0)
    emitted, stats = decode(
        model, ids, mask, budget, rom, k=width, tree=True, gate=float("inf"), adaptive=True,
        eos_token_id=eos, pad_token_id=0,
    )
    torch.testing.assert_close(emitted, reference)
    assert stats["lengths"] == reference_stats["lengths"]
    assert stats["lengths"][0] == 1 and max(stats["lengths"]) > 1
    for field in ("verify_active_row_tokens", "draft_active_row_tokens", "head_active_row_tokens"):
        assert stats[f"{field}_per_row"][0] == 0
    check_provenance(stats)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    check_aligned_commit()
    print('CPU oracle runtime', torch.__version__, transformers.__version__, flush=True)
    ids = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7], [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]])
    mask = ids.ne(0)
    for config_class, model_class in [(Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)]:
        for backend in ("eager", "sdpa"):
            torch.manual_seed(904)
            config = config_class(
                vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
            )
            config._attn_implementation = backend
            model = model_class(config).double().eval()
            for size in (1, 4):
                check_model(model, ids[:size], mask[:size])
            if config_class is Qwen3Config and backend == 'sdpa':
                check_real_rom(model, ids, mask)


if __name__ == "__main__":
    main()

"""CPU sequential coupling checks with fixed logical-position uniforms."""
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from benchmarks.check_beam import ScriptedBeamROM
from benchmarks.check_verify import ScriptedROM, check_provenance, stopping_lengths
from src.sampling import categorical_from_uniform, uniform_table
from src.verify import decode


def full_prefix_sample(model, ids, mask, draws):
    sequences, final_states, middle_states = [], [], []
    for row, present, draws_row in zip(ids, mask, draws):
        prefix = row[present][None]
        sequence, final, middle = [], [], []
        for uniform in draws_row:
            mapped = model.model(input_ids=prefix, use_cache=False, output_hidden_states=True)
            hidden = mapped.last_hidden_state[0, -1]
            normalized = model.lm_head(hidden).double().softmax(dim=-1).cumsum(dim=-1)
            token = (normalized <= uniform).sum().clamp_max(len(normalized) - 1)
            sequence.append(int(token))
            final.append(hidden)
            middle.append(mapped.hidden_states[model.config.num_hidden_layers // 2][0, -1])
            prefix = torch.cat((prefix, token.reshape(1, 1)), dim=1)
        sequences.append(sequence)
        final_states.append(torch.stack(final))
        middle_states.append(torch.stack(middle))
    return sequences, torch.stack(final_states), torch.stack(middle_states)


def check_boundaries():
    logits = torch.tensor([[float("-inf"), 0.0, 0.0, float("-inf")]] * 4, dtype=torch.float64)
    one = torch.tensor(1.0, dtype=torch.float64)
    previous = torch.nextafter(one, torch.zeros_like(one))
    uniforms = torch.tensor([0.0, 0.25, 0.5, previous], dtype=torch.float64)
    assert categorical_from_uniform(logits, uniforms).tolist() == [1, 1, 2, 2]
    for invalid in (torch.tensor([[1.0]]), torch.tensor([[float("nan")]]), torch.zeros(1, 2)):
        try:
            uniform_table(invalid, 1, 1, torch.device("cpu"))
        except ValueError:
            continue
        raise AssertionError("invalid uniforms should be rejected")


def check_coupled(model, ids, mask, uniforms):
    budget, width = uniforms.shape[1], 4
    reference = full_prefix_sample(model, ids, mask, uniforms)
    expected = torch.tensor(reference[0])
    original_uniforms = uniforms.clone()
    rng = torch.random.get_rng_state()
    greedy, _ = decode(model, ids, mask, budget)
    assert not torch.equal(expected, greedy), "the fixture should exercise stochastic alternatives"
    singleton, base = decode(model, ids, mask, budget, sampling_uniforms=uniforms)
    torch.testing.assert_close(singleton, expected)

    for tree in (False, True):
        rom = ScriptedROM(reference, width, model.config.vocab_size, tree=tree)
        verified, stats = decode(
            model, ids, mask, budget, rom, k=width, tree=tree, sampling_uniforms=uniforms,
        )
        torch.testing.assert_close(verified, expected)
        assert stats["matched_draft"] > 0 and stats["verify_calls"] < base["verify_calls"]
        check_provenance(stats)

    rom = ScriptedBeamROM(reference, model.config.vocab_size, lanes=4)
    verified, stats = decode(
        model, ids, mask, budget, rom, k=6, tree=True, sampling_uniforms=uniforms,
    )
    torch.testing.assert_close(verified, expected)
    assert stats["matched_draft_per_row"][0] >= 6, "the alternate must be followed through descendants"
    assert stats["verify_calls"] < base["verify_calls"]
    check_provenance(stats)

    eos = [reference[0][0][2]]
    lengths = stopping_lengths(reference[0], set(eos))
    pad = model.config.vocab_size - 1
    eos_expected = torch.tensor([
        row[:length] + [pad] * (max(lengths) - length)
        for row, length in zip(reference[0], lengths)
    ])
    singleton, target_stats = decode(
        model, ids, mask, budget, eos_token_id=eos, pad_token_id=pad, sampling_uniforms=uniforms,
    )
    verified, stats = decode(
        model, ids, mask, budget, ScriptedBeamROM(reference, model.config.vocab_size, lanes=4),
        k=6, tree=True, eos_token_id=eos, pad_token_id=pad, sampling_uniforms=uniforms,
    )
    torch.testing.assert_close(singleton, eos_expected)
    torch.testing.assert_close(verified, eos_expected)
    assert stats["lengths"] == target_stats["lengths"] == lengths
    assert min(lengths) < budget
    if len(ids) > 1:
        assert min(lengths) < max(lengths)
    check_provenance(stats)
    assert torch.equal(rng, torch.random.get_rng_state())
    torch.testing.assert_close(uniforms, original_uniforms)
    print(f"B={len(ids)} singleton, chain and both trees coupled exactly, including EOS", flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    check_boundaries()
    torch.manual_seed(904)
    config = Qwen3Config(
        vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).double().eval()
    ids = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7], [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]])
    rng = torch.Generator().manual_seed(20261202)
    uniforms = torch.rand((len(ids), 13), generator=rng, dtype=torch.float64)
    for size in (1, len(ids)):
        check_coupled(model, ids[:size], ids[:size].ne(0), uniforms[:size])


if __name__ == "__main__":
    main()

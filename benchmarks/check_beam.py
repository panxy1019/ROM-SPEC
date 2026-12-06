"""CPU checks for a winning alternate branch with verified descendants."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from benchmarks.check_verify import check_provenance, oracle
from src import beam
from src.rom import ROMSpec, ROMState
from src.verify import _Proposal, decode


class ScriptedBeamROM:
    """A projected linear head that makes the alternate branch win by log-probability."""
    requires_middle = True

    def __init__(self, reference, vocab_size, lanes):
        self.sequences, self.final, self.middle = reference
        self.config = {"tree_beam": lanes, "tree_depth": 6, "tree_branch_margin": 0.25}
        batch, horizon = len(self.sequences), len(self.sequences[0])
        blocks = batch * horizon
        self.unknown = 2 * blocks + 1
        sink = self.unknown - 1
        self.next_states = torch.full((self.unknown + 1, vocab_size), sink)
        logits = torch.full((self.unknown + 1, vocab_size), -8.0)
        # These logits are larger than the true branch logits, but their
        # probability is low because the entire vocabulary is tied.
        logits[sink] = 10.0
        for row, sequence in enumerate(self.sequences):
            for position, anchor in enumerate(sequence):
                before = row * horizon + position
                after = blocks + before
                self.next_states[before, anchor] = after
                if position + 1 == horizon:
                    continue
                correct = sequence[position + 1]
                self.next_states[after, correct] = after + 1
                logits[after, correct] = 5.0
                if position == 0:
                    wrong = (correct + 1) % vocab_size
                    logits[after, wrong] = 5.1
                    if row % 2:
                        logits[after, correct] = -8.0
                        logits[after, (correct + 2) % vocab_size] = 5.0
        self.head_weight = logits.T.contiguous()
        self.head_bias = torch.zeros(vocab_size)
        self.error_thresholds = torch.zeros((2, 7))
        self.advance_sizes = []

    def initial_state(self, final, middle):
        errors = (final[:, None] - self.final).abs().amax(dim=-1)
        minimum, positions = errors.min(dim=-1)
        present = minimum < 1e-6
        row_ids = torch.arange(len(final))
        torch.testing.assert_close(
            middle[present], self.middle[row_ids[present], positions[present]], rtol=1e-6, atol=1e-7,
        )
        state_ids = row_ids * self.final.shape[1] + positions
        state_ids = torch.where(present, state_ids, self.unknown)
        z = torch.nn.functional.one_hot(state_ids, self.unknown + 1).float()
        return ROMState(z, z)

    def _head(self, shortlist):
        if shortlist is None:
            return self.head_weight, self.head_bias
        return self.head_weight.index_select(0, shortlist), self.head_bias.index_select(0, shortlist)

    def _advance(self, z, ema, tokens):
        states = z.argmax(dim=-1)
        assert not states.eq(self.unknown).any(), "a live lane was initialized from the wrong committed hidden state"
        self.advance_sizes.append(len(tokens))
        next_ids = self.next_states[states, tokens]
        result = torch.nn.functional.one_hot(next_ids, self.unknown + 1).float()
        return result, result


def check_plan(rom, reference):
    sequence, final, middle = reference
    anchors = torch.tensor([row[0] for row in sequence])
    state = rom.initial_state(final[:, 0], middle[:, 0])
    settings = beam.BeamSettings.from_config(rom.config)
    plans = [_Proposal([int(token)], [-1]) for token in anchors]
    work = beam.expand_tree(
        rom, state, anchors, [6] * len(anchors), plans,
        settings=settings, gate=None, eos=set(), shortlist=None,
    )
    plan = plans[0]
    assert len(plan.tokens) <= 1 + settings.width * settings.depth
    assert plan.tokens[2] == sequence[0][1] and plan.parents[2] == 0
    assert plan.tokens[3] == sequence[0][2] and plan.parents[3] == 2
    assert work.draft_calls == work.head_calls == 6
    assert work.draft_rows == work.head_rows
    for row in plans:
        depths = [0]
        for node, parent in enumerate(row.parents[1:], start=1):
            assert 0 <= parent < node
            depths.append(depths[parent] + 1)
        for depth in range(1, 7):
            assert depths.count(depth) <= settings.width

    gated = [_Proposal([int(token)], [-1]) for token in anchors]
    work = beam.expand_tree(
        rom, state, anchors, [6] * len(anchors), gated,
        settings=settings, gate=float("inf"), eos=set(), shortlist=None,
    )
    assert work.draft_calls == work.head_calls == 1
    assert gated[0].parents == [-1, 0, 0]
    assert gated[0].tokens[2] == sequence[0][1]

    eos = {sequence[0][1]}
    terminal = [_Proposal([int(token)], [-1]) for token in anchors]
    beam.expand_tree(
        rom, state, anchors, [6] * len(anchors), terminal,
        settings=settings, gate=None, eos=eos, shortlist=None,
    )
    assert terminal[0].tokens[2] == sequence[0][1] and 2 not in terminal[0].parents
    rom.advance_sizes.clear()


def check_decode(model, ids, mask, lanes):
    budget = 13
    reference = oracle(model, ids, mask, budget)
    expected = torch.tensor(reference[0])
    rom = ScriptedBeamROM(reference, model.config.vocab_size, lanes)
    check_plan(rom, reference)
    traces = []

    def trace(_model, _args, kwargs):
        traces.append(tuple(kwargs[name].detach().clone() for name in (
            "input_ids", "position_ids", "attention_mask", "cache_position",
        )))

    hook = model.model.register_forward_pre_hook(trace, with_kwargs=True)
    try:
        with patch("src.beam.linear", wraps=beam.linear) as projected:
            actual, stats = decode(model, ids, mask, budget, rom, tree=True, k=6, profile=True)
    finally:
        hook.remove()
    torch.testing.assert_close(actual, expected)
    check_provenance(stats)
    assert len(traces) == stats["prefill_calls"] + stats["verify_calls"]
    assert 1 < stats["verify_calls"] < budget - 1
    assert stats["matched_draft_per_row"][0] >= 6
    assert stats["draft_wall_seconds"] > 0
    assert stats["draft_calls"] == len(rom.advance_sizes)
    assert stats["draft_scheduled_row_tokens"] == sum(rom.advance_sizes)
    assert stats["head_calls"] == projected.call_count
    assert stats["head_scheduled_row_tokens"] == sum(call.args[0].shape[0] for call in projected.call_args_list)
    assert stats["prefill_scheduled_row_tokens"] == ids.numel()
    assert stats["verify_scheduled_row_tokens"] == sum(tokens.numel() for tokens, *_ in traces[1:])
    assert stats["max_verify_queries_per_row"] <= 1 + lanes * 6

    tokens, positions, attention, cache_positions = traces[1]
    start = int(cache_positions[0])
    assert tokens[0, 2] == expected[0, 1] and tokens[0, 3] == expected[0, 2]
    assert int(positions[0, 1]) == int(positions[0, 2])
    assert int(positions[0, 3]) == int(positions[0, 2]) + 1
    assert attention[0, 0, 3, start + 2] == 0
    assert attention[0, 0, 3, start + 1] < 0
    assert attention[0, 0, 3, start + 3] == 0

    rom.config["local_closure"] = True
    try:
        decode(model, ids, mask, budget, rom, tree=True)
    except ValueError as error:
        assert "row-conditioned local closure" in str(error)
    else:
        raise AssertionError("row-conditioned closure should reject expanded beam lanes")
    print(f"B={len(ids)} beam={lanes} matched the oracle and verified an alternate with descendants", flush=True)


def check_archive(model, ids, mask):
    hidden, vocab_size = model.config.hidden_size, model.config.vocab_size
    rank = 4
    direct = torch.eye(rank)
    config = {
        "basis_mode": "final", "hidden_size": hidden, "dynamics": "ridge",
        "tree_beam": 4, "tree_depth": 6, "tree_branch_margin": 0.5,
    }
    buffers = {
        "basis": torch.eye(hidden, rank), "center": torch.zeros(hidden),
        "feature_scale": torch.ones(hidden), "latent_scale": torch.ones(rank),
        "embedding_lookup": model.model.embed_tokens.weight[:, :rank].detach().float().contiguous(),
        "head_weight": model.lm_head.weight[:, :rank].detach().float().contiguous(),
        "head_bias": torch.zeros(vocab_size),
        "ridge_weight": torch.cat((0.8 * direct, 0.2 * direct)), "ridge_bias": torch.zeros(rank),
        "error_thresholds": torch.full((2, 7), 0.05),
    }
    budget = 9
    expected = torch.tensor(oracle(model, ids, mask, budget)[0])
    shortlist = torch.arange(0, vocab_size, 2)
    with TemporaryDirectory(dir="runtime/tmp", prefix="beam-archive-") as temporary:
        archive = Path(temporary) / "rom.pt"
        ROMSpec(config, buffers).save(archive)
        for dtype in (torch.float32, torch.bfloat16):
            rom = ROMSpec.load(archive, dtype=dtype)
            assert rom.config == config
            for gate, size in ((None, len(shortlist)), (True, vocab_size)):
                actual, stats = decode(
                    model, ids, mask, budget, rom, tree=True, k=6, gate=gate, shortlist=shortlist,
                )
                torch.testing.assert_close(actual, expected)
                assert stats["tree_beam"] == 4 and stats["tree_depth"] == 6
                assert stats["draft_head_vocab_size"] == size
            original, stats = decode(model, ids, mask, budget, rom, k=3, tree=False)
            torch.testing.assert_close(original, expected)
            assert "tree_beam" not in stats
    print("ROMSpec FP32 and BF16 archive round trips retained the beam settings", flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert _Proposal([1, 2, 3, 4], [-1, 0, 0, 2]).has_branch
    ids = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7], [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]])
    mask = ids.ne(0)
    for backend in ("eager", "sdpa"):
        torch.manual_seed(904)
        config = Qwen3Config(
            vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
        )
        config._attn_implementation = backend
        model = Qwen3ForCausalLM(config).double().eval()
        check_decode(model, ids[:1], mask[:1], 2)
        check_decode(model, ids, mask, 4)
    check_decode(model, ids, mask, 8)
    check_archive(model, ids, mask)


if __name__ == "__main__":
    main()

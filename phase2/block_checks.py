"""CPU qualification of prefix conditioning, gradients and replay provenance."""

import argparse
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json, sha256
from phase2.block_data import (
    data_receipt,
    development_panels,
    draw_windows,
    legal_starts,
    load_verified_assets,
    pod_checkpoint,
    teacher_alignment,
    training_bank,
)
from phase2.block_model import ARMS, WARM_ARMS, BlockDrafter, Draft, Pass, draft_objective, training_masks


def example_pass(tokens):
    return Pass(None, None, torch.tensor(tokens, dtype=torch.long))


def assert_alignments():
    targets = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    coarse = example_pass([[1, 9, 3, 4], [1, 2, 9, 4]])
    expected = torch.tensor([[True, True, False, False], [True, True, False, False]])
    recurrent = Draft(coarse.tokens, ())
    assert torch.equal(training_masks("B0", recurrent, targets, valid)[0], expected)
    refined = Draft(targets, (), coarse)
    actual, primary = training_masks("B3", refined, targets, valid)
    assert torch.equal(actual, expected) and torch.equal(primary, valid)
    semi = Draft(targets, (example_pass([[1, 9], [1, 2]]), example_pass([[3, 4], [3, 4]])))
    assert torch.equal(training_masks("B4", semi, targets, valid)[0], expected)
    sequences = torch.tensor([0, 0, 0, 0, 1, 1, 0, 0])
    assert legal_starts(sequences, 2).tolist() == [0, 1]
    edge_tokens = torch.tensor([19, 1, 9, 3, 2])
    edge_greedy = torch.tensor([1, 2, 3, 2, 5])
    mask = teacher_alignment(edge_tokens, edge_greedy, torch.tensor([[1, 2, 3, 4]]))
    assert mask.tolist() == [[True, False, False, False]]


def check_models():
    torch.manual_seed(4249)
    coverage = []
    for rank in (64, 128):
        shortlist = torch.arange(96)
        weight, bias = torch.randn(96, rank) / rank**0.5, torch.randn(96)
        embedding = torch.randn(211, 64)
        affine = (torch.randn(rank + 64, rank) / (rank + 64)**0.5, torch.zeros(rank))
        initial = torch.randn(3, rank)
        anchor = torch.tensor([98, 31, 13])
        for horizon in (2, 4, 6):
            true_states = torch.randn(3, horizon, rank)
            target = torch.randint(0, len(shortlist), (3, horizon))
            available = torch.ones_like(target, dtype=torch.bool)
            available[0, -1] = False
            expected = target.clone()
            expected[1, 0] = -100
            weights = torch.arange(1, horizon + 1, dtype=torch.float32).rsqrt()[None]
            for arm in ARMS:
                model = BlockDrafter(arm, rank, horizon, embedding, shortlist, weight, bias, affine)
                draft = model(initial, anchor, collect=True)
                assert draft.tokens.shape == (len(initial), horizon)
                assert torch.equal(draft.tokens, model(initial, anchor).tokens)
                assert not draft.tokens.ge(len(shortlist)).any()
                n = sum(p.numel() for p in model.parameters())
                assert n <= model.budget
                loss, mask = draft_objective(arm, draft, target, expected, true_states, available, weights)
                altered = true_states + 500 * (~available).unsqueeze(-1)
                altered_loss, other = draft_objective(arm, draft, target, expected, altered, available, weights)
                torch.testing.assert_close(loss, altered_loss, atol=0, rtol=0)
                assert torch.equal(mask, other)
                loss.backward()
                for p in model.parameters():
                    assert p.grad is not None and p.grad.isfinite().all()
                assert sum(float(p.grad.abs().sum()) for p in model.parameters()) > 0
                with torch.inference_mode():
                    if arm == "B5":
                        model.pack_head()
                        assert torch.equal(model(initial, anchor).tokens, draft.tokens)
                    cpu_bf16 = model.eval().to(dtype=torch.bfloat16)
                    assert cpu_bf16(initial.bfloat16(), anchor).tokens.shape == (len(initial), horizon)
                coverage.append(dict(arm=arm, rank=rank, horizon=horizon, parameters=n))
    return coverage


def check_frozen_first_step(horizon):
    torch.manual_seed(7171)
    rank = 128
    ids = torch.arange(96)
    embed = torch.randn(211, 64)
    weight, bias = torch.randn(96, rank) / rank**0.5, torch.randn(96)
    affine = (torch.randn(rank + 64, rank) / (rank + 64)**0.5, torch.zeros(rank))
    start = torch.randn(5, rank)
    anchor = torch.tensor([98, 31, 13, 201, 81])
    ref = BlockDrafter("B0-phase1", rank, horizon, embed, ids, weight, bias, affine)
    with torch.no_grad():
        ref.first.down.weight.uniform_(-.1, .1)
    fixed = ref.first.state_dict()
    raw_first = ref(start, anchor).tokens[:, 0]
    ref.to(dtype=torch.bfloat16)
    bf16_first = ref(start.bfloat16(), anchor).tokens[:, 0]
    for arm in WARM_ARMS:
        model = BlockDrafter(arm, rank, horizon, embed, ids, weight, bias, affine, warm_state=fixed)
        draft = model(start, anchor, collect=True)
        assert torch.equal(draft.tokens[:, 0], raw_first)
        targets = draft.tokens.clone()
        targets[0, 0] = (targets[0, 0] + 1) % len(ids)
        targets[2, 1] = (targets[2, 1] + 1) % len(ids)
        valid = torch.ones_like(targets, dtype=torch.bool)
        loss, mask = draft_objective(
            arm, draft, targets, targets, torch.randn(5, horizon, rank), valid,
            torch.arange(1, horizon + 1, dtype=torch.float32).rsqrt()[None],
        )
        assert not mask[:, 0].any() and not mask[0].any() and mask[1, 1:].all()
        if horizon > 2:
            assert mask[2, 2:].all().item() == (arm != "B0-warm")
        loss.backward()
        for parameter in model.warm_closure.parameters():
            assert parameter.grad is None and not parameter.requires_grad
        with torch.inference_mode():
            model.pack_head()
            model.to(dtype=torch.bfloat16)
            assert torch.equal(model(start.bfloat16(), anchor).tokens[:, 0], bf16_first)
    return len(WARM_ARMS)



def check_screen_draw_order(bank, path):
    protocol_path, result_path = path / "protocol.json", path / "summary.json"
    config = json.loads(protocol_path.read_text())["config"]
    results = json.loads(result_path.read_text())["records"]
    if (path / "status").read_text().strip() != "passed" or config["horizons"] != [4]:
        raise ValueError("The sampling reference must be a completed four-proposal screen")
    _, ledger, starts, _ = bank
    legal_two = legal_starts(ledger["seq"], 2)
    if not torch.isin(starts, legal_two).all():
        raise ValueError("A frozen four-proposal window crosses the two-proposal boundary")
    matched = []
    for seed in config["seeds"]:
        draws = draw_windows(starts, config["steps"], config["batch"], seed, config["window_limit"])
        digest = sha256(draws.numpy().tobytes())
        arms = [r for r in results if r["rank"] == 128 and r["seed"] == seed
                and r["training_status"] == "new matched training"]
        if not arms or any(r["windows_order_sha256"] != digest for r in arms):
            raise ValueError("The reconstructed draw order differs from the completed screen")
        matched.append(dict(
            seed=seed, shape=list(draws.shape), matched_rank128_arms=[r["arm"] for r in arms],
            unique_window_draws=int(draws.unique().numel()), exposed_window_draws=draws.numel(),
            window_order_sha256=digest,
        ))
    return dict(
        source_protocol_sha256=file_digest(protocol_path), source_result_sha256=file_digest(result_path),
        first_horizon=2, longer_training_window_horizon=4, legal_shorter_windows=len(legal_two),
        legal_matched_windows=len(starts), samples=matched,
    )


def check_panel_and_readout():
    from collections import Counter
    import random
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from benchmarks.next_development_split import CODE, MATH, main as select_prompts, rows
    from benchmarks.next_oracle import MODEL
    from benchmarks.next_output_metric import PANEL
    from torch.nn import functional as F

    frozen_panel = json.loads(PANEL.read_text())
    with TemporaryDirectory(prefix="block-panel-audit-") as temporary:
        with patch.dict(os.environ, ROM_NEXT_RUN=temporary):
            select_prompts()
        replay_digest = file_digest(Path(temporary) / PANEL.name)
    panel_digest = file_digest(PANEL)
    assert panel_digest == replay_digest

    math = rows(MATH)
    code = {r["task_id"]: r["text"] for r in rows(CODE)}
    order = list(range(len(math)))
    random.Random(7921).shuffle(order)
    fit_math_positions = set(order[:2640])
    prompts = Counter()
    for record in frozen_panel["selected"]:
        prompts[record["domain"]] += 1
        split, index = record["id"].rsplit("/", 1)
        num = int(index)
        if split == "gsm8k/train":
            assert num not in fit_math_positions and math[num]["question"] == record["prompt"]
        elif split == "mbpp":
            assert num < 601 and code[num] == record["prompt"]
        else:
            raise ValueError(f"Unknown prompt source {split}")
    assert prompts == {"math": 32, "code": 32}

    summary, _, shared = load_verified_assets()
    checkpoint, _ = pod_checkpoint(summary)
    panels = development_panels("cpu")
    end = json.loads((MODEL / "generation_config.json").read_text())["eos_token_id"]
    ends = torch.tensor(end if isinstance(end, list) else [end])
    ids = shared["shortlist"]
    coverage = {}
    for offset, panel in panels.items():
        target = panel.targets[:, :2]
        coverage[str(offset)] = dict(
            paired_prompts=len(panel.problems), unknown_target_rows=target.numel(),
            known_anchor_covered=int(torch.isin(panel.anchor, ids).sum()),
            shortlist_covered_by_unknown_horizon=torch.isin(target, ids).sum(dim=0).tolist(),
            eos_by_unknown_horizon=torch.isin(target, ends).sum(dim=0).tolist(),
            bf16_fp32_disagreements_by_unknown_horizon=target.ne(
                panel.fp32_readout_targets[:, :2]
            ).sum(dim=0).tolist(),
        )

    original = F.linear
    traced = []
    rank, vocabulary = checkpoint["encoder"].shape[1], ids.numel()

    def observe(source, weight, bias=None):
        if weight.shape == (vocabulary, rank):
            traced.append(dict(input=list(source.shape), weight=list(weight.shape), dtype=str(source.dtype)))
        return original(source, weight, bias)

    shapes = {}
    torch.manual_seed(19081)
    with torch.inference_mode():
        for arm in ("B0", "B1", "B1-token", "B5", *WARM_ARMS):
            draft = BlockDrafter(
                arm, rank, 2, shared["embedding"], ids, checkpoint["head_weight"],
                checkpoint["head_bias"], checkpoint["affine"], warm_state=checkpoint["net"],
            ).eval()
            draft.pack_head()
            draft.bfloat16()
            warm_or_recurrent = draft.warm or draft.recurrent
            shapes[arm] = {}
            for batch in (1, 8):
                traced.clear()
                panel = panels[0]
                state = ((panel.initial[:batch].float() - checkpoint["mean"]) @ checkpoint["encoder"]).bfloat16()
                with patch.object(F, "linear", observe):
                    guess = draft(state, panel.anchor[:batch]).tokens
                assert guess.shape == (batch, 2)
                assert [row["input"] for row in traced] == (
                    [[batch, 1, rank], [batch, 1, rank]] if warm_or_recurrent else [[batch, 2, rank]]
                )
                shapes[arm][str(batch)] = traced.copy()

    return dict(
        status="passed", frozen_manifest_sha256=panel_digest, recomputed_manifest_sha256=replay_digest,
        included_prompts=dict(prompts), duplicate_filter_threshold=frozen_panel["near_duplicate_jaccard"],
        duplicate_rejections=len(frozen_panel["rejected"]), data_source_sha256=frozen_panel["source_sha256"],
        anchors=coverage, before_verification_bf16_head_shapes=shapes,
        scope="Deterministic Phase I prompt replay and K2 readout shapes on CPU",
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Also validate the full replay bank on CPU")
    parser.add_argument("--match-screen", type=Path, help="Rebuild the four-proposal A40 sample for a shorter fit")
    parser.add_argument("--panel-head", action="store_true", help="Replay the panel and check K2 head calls")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assert_alignments()
    checked = check_models()
    warm = sum(check_frozen_first_step(horizon) for horizon in (2, 4, 6))
    receipt = dict(status="passed", torch_version=torch.__version__, alignment_cases=5, models=checked,
                   exact_warm_first_step_arms=warm)
    if args.archive or args.match_screen is not None:
        device = torch.device("cpu")
        summary, checks, shared = load_verified_assets()
        _, checkpoint_sha = pod_checkpoint(summary)
        panels = development_panels(device)
        bank = training_bank(device, summary)
        data = data_receipt(summary, checks, shared, checkpoint_sha, bank, panels)
        receipt["replay"] = data
        receipt["panel_prompt_counts"] = {str(k): len(p.problems) for k, p in panels.items()}
        receipt["bf16_fp32_target_disagreements"] = {
            str(k): int(p.targets.ne(p.fp32_readout_targets).sum()) for k, p in panels.items()
        }
        if args.match_screen is not None:
            receipt["matched_sampling"] = check_screen_draw_order(bank, args.match_screen)
    if args.panel_head:
        receipt["panel_head"] = check_panel_and_readout()
    dest = args.output
    if dest is None and "ROM_NEXT_RUN" in os.environ:
        dest = Path(os.environ["ROM_NEXT_RUN"]) / "receipt.json"
    if dest is not None:
        save_json(dest, receipt)
    print(f"Qualified {len(checked)} CPU model configurations, {warm} warm anchors and five alignment cases", flush=True)
    if "replay" in receipt:
        print(f"Validated {receipt['replay']['full_state_shape'][0]} full replay states and both anchors", flush=True)
    if "matched_sampling" in receipt:
        print(json.dumps(receipt["matched_sampling"]), flush=True)
    if "panel_head" in receipt:
        print(f"Reproduced the frozen prompt bytes and verified K2 head calls for {len(receipt['panel_head']['before_verification_bf16_head_shapes'])} arms", flush=True)


if __name__ == "__main__":
    main()

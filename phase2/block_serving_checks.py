"""Check the adapter's finite-output chains and registration on CPU."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmarks.next_sglang_rom import tree_geometry
from benchmarks.paired_rom import save_json
from phase2.block_online import paired_sequences
from phase2.block_serving import BlockWorker, MODEL, ROMNextWorker, Selection, make_chain


def check_geometry():
    rows = 0
    for horizon in (2, 4, 6):
        for prefix in (0, 1, 127, 255, 256):
            cap = horizon + 1
            for remain in range(1, horizon + 3):
                proposal = list(range(100, 100 + horizon))
                requested = min(horizon, remain - 1)
                valid = 1 + requested
                chain = make_chain(5, proposal, remain)
                assert chain.tokens == [5, *proposal[:requested]]
                assert chain.parents == [-1, *range(requested)]
                geometry = tree_geometry([chain], [prefix], cap, "cpu")
                tokens, mask, positions, indices, child, sibling = geometry
                assert tokens.tolist() == chain.tokens + [0] * (cap - valid)
                assert positions.tolist() == [prefix + i if i < valid else prefix for i in range(cap)]
                assert indices.tolist() == [list(range(cap))]
                assert child.tolist() == [[i + 1 if i < requested else -1 for i in range(cap)]]
                assert sibling.tolist() == [[-1] * cap]
                visibility = torch.eye(cap, dtype=torch.bool)
                visibility[:valid, :valid] = torch.ones(valid, valid, dtype=torch.bool).tril()
                expected = torch.cat((torch.ones(cap, prefix, dtype=torch.bool), visibility), dim=1)
                assert torch.equal(mask.view_as(expected), expected)
                rows += cap
    return rows


def check_reordering():
    worker = BlockWorker.__new__(BlockWorker)
    worker.device = torch.device("cpu")
    worker.drafter = lambda state, ids: SimpleNamespace(tokens=(ids[:, None] + state).long())
    first = SimpleNamespace(rom_next_state=(4, torch.tensor([1, 2])), output_ids=[11],
                            sampling_params=SimpleNamespace(max_new_tokens=9))
    second = SimpleNamespace(rom_next_state=(5, torch.tensor([3, 4])), output_ids=[16],
                             sampling_params=SimpleNamespace(max_new_tokens=3))
    order = SimpleNamespace(reqs=[second, first])
    plans = worker.prepare_tree(order, [5, 4])
    assert [p.tokens for p in plans] == [[16, 19], [11, 12, 13]]
    try:
        worker.prepare_tree(order, [4, 5])
    except ValueError:
        pass
    else:
        raise AssertionError("A verified state crossed request boundaries")
    assert BlockWorker.forward_batch_generation is ROMNextWorker.forward_batch_generation
    assert BlockWorker.prefill is ROMNextWorker.prefill


def check_gate():
    with TemporaryDirectory(prefix="block-gate-check-") as directory:
        root = Path(directory)
        selection = Selection(root, "B1", 128, 4, 98171)
        control = Selection(root, "B0", 128, 4, 98171)
        data = dict(
            records=[
                dict(arm=arm, rank=128, horizon=4, seed=98171)
                for arm in ("B0", "B0-phase1", "B1")
            ],
            paired=[
                dict(arm="B1", control=arm, rank=128, proposals=4, anchor="paired_anchors",
                     training_seeds=[98171], development_integration_screen=arm == "B0")
                for arm in ("B0", "B0-phase1")
            ],
        )
        (root / "status").write_text("passed\n")
        (root / "summary.json").write_text(json.dumps(data))
        assert control.record()["arm"] == "B0"
        try:
            selection.record()
        except ValueError:
            pass
        else:
            raise AssertionError("A candidate that lost to a historical control entered serving")
        data["paired"][1]["development_integration_screen"] = True
        (root / "summary.json").write_text(json.dumps(data))
        try:
            selection.record()
        except ValueError as failure:
            assert "three independent fits" in str(failure)
        else:
            raise AssertionError("A one-seed result entered serving")
        for row in data["paired"]:
            row["training_seeds"] = [98171, 98173, 98177]
        (root / "summary.json").write_text(json.dumps(data))
        assert selection.record()["arm"] == "B1"
    first = dict(rows=[dict(id="x", output_ids=[5, 8, 9])])
    second = dict(rows=[dict(id="x", output_ids=[5, 7, 9])])
    d = paired_sequences(first, second)
    assert d["first_divergences"] == [dict(request="x", output_index=1, target_native=8, target_chain=7)]


def check_registry():
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    plugins = importlib.metadata.entry_points(group="sglang.srt.plugins")
    [plugin] = [ep for ep in plugins if ep.name == "rom_phase2_block"]
    plugin.load()()
    algorithm = SpeculativeAlgorithm.from_string("ROMBLOCK")
    assert algorithm.is_ngram() and not algorithm.supports_spec_v2()
    for depth in (2, 4, 6):
        args = SimpleNamespace(
            model_path=str(MODEL.resolve()), disable_overlap_schedule=True, enable_mixed_chunk=False,
            tp_size=1, dp_size=1, page_size=1, chunked_prefill_size=-1, dtype="bfloat16",
            speculative_num_draft_tokens=depth + 1,
        )
        selection = Selection(Path("."), "B0", 128, depth, 98171)
        with patch.object(Selection, "from_env", return_value=selection):
            algorithm.validate_server_args(args)
            assert (args.speculative_eagle_topk, args.speculative_num_steps) == (1, depth)
            assert algorithm.create_worker(args) is BlockWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = check_geometry()
    check_reordering()
    check_gate()
    check_registry()
    data = dict(status="passed", geometry_queries=rows, same_upstream_target_worker=True,
                checked_request_reordering=True, gate_rejects_failed_matches=True,
                compatibility="Pinned SGLang plugin registration and CPU geometry only")
    dest = args.output
    if dest is None and "ROM_NEXT_RUN" in os.environ:
        dest = Path(os.environ["ROM_NEXT_RUN"]) / "block_adapter_cpu.json"
    if dest is not None:
        save_json(dest, data)
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    main()

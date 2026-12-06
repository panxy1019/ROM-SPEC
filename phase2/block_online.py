"""Target-verified narrow-chain qualification on the archived smoke workload."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

from benchmarks import next_sglang_smoke as existing
from benchmarks.next_sglang_state_audit import check
from benchmarks.paired_rom import file_digest, save_json
from phase2.block_serving import Selection


@contextmanager
def qual_env(out, settings):
    updates = dict(
        ROM_NEXT_RUN=str(out),
        ROM_PHASE2_PLUGINS=None,
        ROM_NEXT_LOAD_SERVING_PLUGIN=None,
        ROM_NEXT_SERVING_TRACE=None,
        ROM_NEXT_LIFECYCLE=None,
        ROM_NEXT_SERVING_PROFILE=None,
        **settings,
    )
    original = {key: os.environ.get(key) for key in updates}

    def set_env(values):
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    set_env(updates)
    try:
        yield
    finally:
        set_env(original)


def paired_sequences(native, candidate):
    reference = {r["id"]: r["output_ids"] for r in native["rows"]}
    proposed = {r["id"]: r["output_ids"] for r in candidate["rows"]}
    if reference.keys() != proposed.keys():
        raise ValueError("Native and narrow chain completed different requests")
    differences, tokens = [], 0
    for ident, expected in reference.items():
        actual = proposed[ident]
        tokens += len(expected)
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            if a != b:
                differences.append(dict(request=ident, output_index=i, target_native=a, target_chain=b))
                break
    return dict(completed_requests=len(reference), native_output_tokens=tokens, first_divergences=differences)


def run(selection, out, graph=False):
    record = selection.record()
    receipts = {
        "screen_summary": file_digest(selection.root / "summary.json"),
        "screen_protocol": file_digest(selection.root / "protocol.json"),
        "checkpoint": record["checkpoint_sha256"],
    }
    existing.MODES["romblock"] = [
        "--speculative-algorithm", "ROMBLOCK", "--chunked-prefill-size", "-1",
        "--page-size", "1", "--speculative-num-draft-tokens", str(selection.horizon + 1),
    ]
    settings = dict(
        ROM_PHASE2_BLOCK_SCREEN=str(selection.root),
        ROM_PHASE2_BLOCK_ARM=selection.arm, ROM_PHASE2_BLOCK_RANK=str(selection.rank),
        ROM_PHASE2_BLOCK_K=str(selection.horizon), ROM_PHASE2_BLOCK_SEED=str(selection.seed),
    )
    save_json(out / "block_qualification_protocol.json", dict(
        arm=selection.name, selected_screen=receipts, graph=graph,
        proposed_width=selection.horizon, physical_target_width=selection.horizon + 1,
        workload="Six archived tokenized requests with staggered arrivals and fixed output lengths",
        target_verification="Unchanged ROMNEXT v1 target path with a linear candidate chain",
    ))

    paths = {}
    for mode in ("native", "romblock"):
        path = out / mode
        path.mkdir()
        with qual_env(path, settings):
            if mode == "romblock":
                os.environ["ROM_PHASE2_PLUGINS"] = "rom_phase2_block"
            existing.main(mode, lifecycle_trace=True, graph=graph)
        paths[mode] = path

    native, block = (json.loads((paths[m] / "smoke_result.json").read_text()) for m in paths)
    exact = paired_sequences(native, block)
    state = check(paths["romblock"])
    save_json(out / "block_qualification.json", dict(
        qualification="passed" if not exact["first_divergences"] else "first_divergence_requires_audit",
        paired_target=exact,
        verification_and_allocator=state,
        short_outputs=sorted({len(row["output_ids"]) for row in block["rows"]}),
        physical_target_width=selection.horizon + 1,
        target_probe="BF16 fixed-output correctness; no timing or best-to-best serving inference",
    ))
    if exact["first_divergences"]:
        raise ValueError(f"{len(exact['first_divergences'])} target first divergences require BF16 analysis")
    print(json.dumps({"candidate": selection.name, **exact, **state}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--rank", type=int, choices=(64, 128), default=128)
    parser.add_argument("--horizon", type=int, choices=(2, 4, 6), default=4)
    parser.add_argument("--seed", type=int, default=98171)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    run(Selection(args.screen.resolve(), args.arm, args.rank, args.horizon, args.seed),
        Path(os.environ["ROM_NEXT_RUN"]).resolve(), args.graph)


if __name__ == "__main__":
    main()

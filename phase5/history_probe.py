"""Vary the visible verified history while holding the trained C2 coordinates fixed."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase4.closed_loop import evaluate
from phase4.fit import base_and_basis
from phase4.indexed_bank import Bank
from phase4.qualify import new_model, paired
from phase4.teacher_bank import SIZES


CORE = Path("results/raw/P4-R1-D1-bank-core-001")
REST = Path("results/raw/P4-R1-D1-bank-rest-001")
CHECKPOINT = Path("results/raw/P4-R3-512-capacity-001/C2-periodic-best.pt")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    cli.add_argument("--bank", type=Path, nargs="+", default=[CORE, REST])
    cli.add_argument("--basis", type=Path, default=CORE/"basis.pt")
    cli.add_argument("--histories", nargs="+", default=["192", "512", "1024", "full"])
    cli.add_argument("--batch", type=int, default=24)
    opt = cli.parse_args()
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    base, basis = base_and_basis(opt.basis, device=device)
    model, config = new_model(opt.checkpoint, opt.basis, base, basis, device=device)
    if model.arch.kind != "transformer" or model.affine:
        raise ValueError("The long-context diagnostic requires the trained no-affine C2")
    bank = Bank(opt.bank, "dev", rank=model.arch.rank, device=device)
    original = model.arch
    full = int(bank.d["position"].max()) + 2
    summary = dict(checkpoint=str(opt.checkpoint), checkpoint_sha256=file_digest(opt.checkpoint),
                   basis_sha256=bank.basis_sha, cohort="dev", independent_prompts=len(bank.records),
                   reference_history=original.history, arms={}, paired={},
                   scope="Archived real consumed-token histories, identical checkpoint, tree 4x2x6, whole-task resampling.")
    out = Path(os.environ["ROM_NEXT_RUN"])
    rows = {}
    for key in opt.histories:
        history = full if key == "full" else int(key)
        if history < 1:
            cli.error("History length must be positive")
        model.arch = replace(original, history=history)
        for block in model.blocks:
            block.history = history
        score, rows[key] = evaluate(model, bank, depth=4, lanes=2, cap=6,
                                    short_index=SIZES.index(config["shortlist_count"]), batch=opt.batch)
        summary["arms"][key] = dict(history=history, **score)
        with (out/f"history-{key}.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows[key]:
                print(json.dumps(row, separators=(",", ":")), file=handle)
        print(key, history, {group: score["metrics"][group]["tree_accepted"]
                            for group in ("all", "late_offsets_128plus", "offset_512", "offset_1024")}, flush=True)
    ref = str(original.history)
    if ref in rows:
        for key, result in rows.items():
            if key != ref:
                summary["paired"][key] = paired(result, rows[ref], 8, 508019)
    save_json(out/"history_probe.json", summary)


if __name__ == "__main__":
    main()

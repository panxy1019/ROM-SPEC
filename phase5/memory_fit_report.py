"""Quantify the paired final-update effect of trained C2 history summaries."""

import argparse
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase4.qualify import paired


def evaluate(directory):
    state = (directory / "status").read_text().strip()
    if state != "passed":
        raise ValueError(f"Training is {state} in {directory}")
    measured = json.loads((directory / "fit_summary.json").read_text())["arms"]
    recipe = json.loads((directory / "fit_protocol.json").read_text())
    arms = {}
    prefix_rows = []
    for name in ("C2G", "C2Local"):
        summary = measured[name]
        path = directory / f"{name}.pt"
        checksum = file_digest(path)
        if checksum != summary["weights_sha256"] or summary["curve"][-1]["update"] != recipe["updates"]:
            raise ValueError(f"Incomplete or changed final-update artifact {path}")
        rows = directory / f"{name}-rows.jsonl"
        prefix_rows.append([json.loads(line) for line in rows.read_text().splitlines()])
        archived = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        gates = {key: dict(mean_abs=float(value.abs().mean()), max_abs=float(value.abs().amax()))
                 for key, value in archived["weights"].items() if key.endswith(".remote_gate")}
        scopes = {scope: dict(A=value["tree_accepted"], prefix=value["chain_prefix"], anchors=value["anchors"])
                  for scope, value in summary["metrics"].items() if value}
        arms[name] = dict(parameters=summary["trainable_params"], final_weights_sha256=checksum,
                          row_sha256=file_digest(rows), memory_gate=gates, final_update=scopes,
                          dev_selected=summary.get("periodic_best_dev"))
    differences = paired(*prefix_rows, 8, 10511)
    return dict(completed_updates=recipe["updates"], training_prompts=recipe.get("eligible_train_prompts", recipe["train_prompts"]),
                shared_index_sha256=recipe.get("train_index_sha256"), arms=arms, contrasts=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", nargs="+", type=Path)
    args = parser.parse_args()
    results = {directory.name: evaluate(directory) for directory in args.fits}
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "paired_memory_fits.json", dict(
        training_runs=results, bootstrap_unit="independent source document",
        scope="Final-update development acceptance and fixed Q6 prefix effects in the saved paired rows. "
              "Periodic selections are recorded for provenance. Pairing is within each training run.",
    ))
    for run, result in results.items():
        for name in ("all", "late_offsets_128plus", "offset_512", "offset_1024"):
            if name in result["contrasts"]:
                print(run, name, result["contrasts"][name]["accepted"], flush=True)


if __name__ == "__main__":
    main()

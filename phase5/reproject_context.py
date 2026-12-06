"""Replay target features for the same immutable draft supervision under new context maps."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture, save_output
from phase4.teacher_bank import bucket, input_rows
from phase5.shared_data_index import RAW, checked
from phase5.teacher_capture import LAYERS, TARGET, target_replay


def sources(index, requests):
    if len(requests) != len(set(requests)):
        raise ValueError("Each requested teacher store and split must be unique")
    cohorts = {row["run_ids"]["dspark"]: row for row in index["cohorts"]}
    for store, split in requests:
        cohort = cohorts[store]
        source = RAW / cohort["run_ids"]["target"] / "trajectories.jsonl"
        original = RAW / store / f"{split}-draft-teacher.pt"
        eligible = {name for name, row in cohort["requests"].items()
                    if row["split"] == split and {"c2", "dspark", "eagle"} <= row.keys()}
        if not eligible:
            raise ValueError(f"No shared target supervision in {store}/{split}")
        yield store, split, source, original, eligible


def open_sidecar(folder, method, train_index=None):
    if folder is None:
        return None
    receipt = checked(folder, "context_replay.json")
    if train_index and file_digest(train_index) != receipt["source_index_sha256"]:
        raise ValueError("The replay was measured on a different shared target index")
    metadata = receipt["methods"][method]
    path = Path(metadata["basis"])
    if file_digest(path) != metadata["basis_sha256"]:
        raise ValueError("The projected context basis changed since replay")
    return path, metadata["basis_sha256"], metadata["archives"]


def load_context_override(contexts, root, split, entries):
    if contexts is None:
        return None
    _, _, archives = contexts
    archive = archives[f"{root.name}/{split}"]
    path = Path(archive["file"])
    if file_digest(path) != archive["sha256"]:
        raise ValueError(f"Unverified projected context sidecar {path}")
    teacher = checked(root, "teacher_capture.json")["reports"][split]["sha256"]
    if teacher != archive["original_sha256"]:
        raise ValueError(f"Context replay has a different frozen label archive for {root}/{split}")
    projected = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if projected.keys() != {r["id"] for r in entries}:
        raise ValueError(f"Context replay must cover the exact requested prefixes at {root}/{split}")
    return projected


def coordinates(layers, maps):
    return torch.stack([((features.float() - center) @ basis).bfloat16()
                        for features, (center, basis) in zip(layers, maps, strict=True)], dim=1)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--calibration", required=True, type=Path)
    cli.add_argument("--index", required=True, type=Path)
    cli.add_argument("--store", action="append", required=True, nargs=2, metavar=("DSPARK_RUN", "SPLIT"))
    args = cli.parse_args()
    torch.set_float32_matmul_precision("high")
    start = perf_counter()
    out = Path(os.environ["ROM_NEXT_RUN"])
    calibration = checked(args.calibration, "shared_context_calibration.json")
    index = checked(args.index.parent, args.index.name)
    ledger = {}
    maps = {}
    for method in ("pod512", "joint512"):
        basis_path = (args.calibration / f"{method}.pt").resolve(strict=True)
        sha = file_digest(basis_path)
        if sha != calibration["projection_sha256"][method]:
            raise ValueError(f"Calibration artifact changed for {method}")
        item = torch.load(basis_path, map_location="cpu", mmap=True, weights_only=True)
        if tuple(item["layers"]) != LAYERS:
            raise ValueError("The context features differ from the five agreed target layers")
        ledger[method] = dict(basis=str(basis_path), basis_sha256=sha, archives={})
        maps[method] = [(p["mean"].cuda(), p["basis"].cuda()) for p in item["context_maps"]]
    target = AutoModelForCausalLM.from_pretrained(TARGET, local_files_only=True, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").eval().cuda()
    capture = Capture(target, None, LAYERS)
    pad = int(target.generation_config.pad_token_id or 151643)
    try:
        for store, split, source, teacher, expected in sources(index, [tuple(x) for x in args.store]):
            rows, _ = input_rows([source])
            identifier = (store, split)
            source_sha = checked(teacher.parent, "teacher_capture.json")["reports"][split]["sha256"]
            if file_digest(teacher) != source_sha:
                raise ValueError(f"Original target labels changed for {identifier}")
            original = {r["id"]: r["tokens"] for r in
                        torch.load(teacher, map_location="cpu", mmap=True, weights_only=True)
                        if r["id"] in expected}
            if original.keys() != expected:
                raise ValueError(f"Missing actual target paths for {identifier}")
            captured = defaultdict(dict)
            for group in bucket([rows[k] for k in sorted(expected)], 12288, 12):
                for row, _, layers in target_replay(capture, group, pad):
                    key = row["id"]
                    if not torch.equal(original[key], torch.tensor(row["consumed"], dtype=torch.int32)):
                        raise ValueError(f"Projection replays a changed consumed trajectory {key}")
                    for method, projection in maps.items():
                        captured[method][key] = coordinates(layers, projection).cpu()
            for method, entries in captured.items():
                if entries.keys() != expected:
                    raise ValueError(f"Incomplete projected archive for {identifier}")
                path = out / f"{store}-{split}-{method}.pt"
                save_output(path, entries)
                ledger[method]["archives"][f"{store}/{split}"] = dict(
                    file=str(path), sha256=file_digest(path), original_sha256=source_sha,
                    trajectories=len(entries), rows=sum(len(values) for values in entries.values()))
            print(store, split, len(expected), "true target trajectories re-encoded", flush=True)
    finally:
        capture.close()
    save_json(out / "context_replay.json", dict(
        methods=ledger, source_index_sha256=file_digest(args.index),
        calibration_sha256=file_digest(args.calibration / "shared_context_calibration.json"),
        elapsed_seconds=perf_counter()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        scope="Every projected row is paired to its frozen verified target tokens. Sparse target distributions, "
              "teacher proposals and teacher labels are read from the same original archives during training.",
    ))


if __name__ == "__main__":
    main()

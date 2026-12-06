"""Qwen3-8B regression on the frozen 128-token timing cohort."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import transformers

from benchmarks import paired_rom as p, upgrade_external as ext, upgrade_horizon as legacy
from src.target_graph import TargetGraphArena

ASSETS = Path("assets/legacy")
ARMS = ("hf_graph", "rom_v0", "recycling", "dense_4096")
ARM_SEED, BOOTSTRAP_SEED = 83109, 29177
HISTORICAL_ARMS = {"hf_graph": "hf_graph", "rom_v0": "rom_graph", "recycling": "recycling",
                   "dense_4096": "dense"}


def read(name):
    return json.loads((ASSETS / name).read_text())


def frozen_inputs(out):
    legacy.OUT = out
    legacy.prior.REFERENCES["q8"] = str(ASSETS / "paired-qwen-refined-original-b1.json")
    rows, meta = legacy.load_cohort()
    if meta != read("cohort.json"):
        raise ValueError("The pinned legacy cohort changed")
    args, _ = legacy.choose_settings("q8", out / "timing.json")
    return rows, meta, args


def order(index, batch, task):
    """Four explicitly counterbalanced orders within each task and batch stratum."""
    arms = list(ARMS)
    random.Random(ARM_SEED + batch + task).shuffle(arms)
    rotation = index % len(arms)
    return [arms[(j + rotation) % len(arms)] for j in (0, 1, 3, 2)]


def summary(run):
    cells = []
    for batch in (1, 4):
        pairs = [g for g in run["groups"] if g["batch"] == batch]
        by_task = [[i for i, group in enumerate(pairs) if group["task"] == task] for task in legacy.DATASETS]
        rng = np.random.default_rng(BOOTSTRAP_SEED + batch)
        sampled = np.concatenate([rng.choice(ids, (10000, len(ids)), replace=True) for ids in by_task], 1)
        samples = {}
        for arm in ARMS:
            seconds = np.array([g["arms"][arm]["seconds"] for g in pairs])
            if not np.isfinite(seconds).all() or np.any(seconds <= 0):
                raise ValueError("Every measured time must be finite and positive")
            base_time = np.array([g["arms"]["hf_graph"]["seconds"] for g in pairs])
            ratios = base_time / seconds
            matching = sum(x == y for g in pairs for x, y in
                           zip(g["arms"]["hf_graph"]["tokens"], g["arms"][arm]["tokens"]))
            old_receipt = read("q8.json" if arm in ("hf_graph", "rom_v0") else "external-q8.json")
            old = {tuple(g["ids"]): g["arms"][HISTORICAL_ARMS[arm]] for g in old_receipt["pairs"]
                   if g["batch"] == batch}
            old_times = [old[tuple(g["ids"])]["seconds"] for g in pairs]
            exact_v0 = sum(x == y for g in pairs for x, y in zip(
                g["arms"][arm]["tokens"], old[tuple(g["ids"])]["tokens"]))
            drift = float(np.median(old_times) / np.median(seconds) - 1)
            low, high = np.quantile(np.median(ratios[sampled], axis=1), [.025, .975])
            record = dict(median_tokens_s=float(np.median(batch * legacy.BUDGET / seconds)),
                          historical_same_groups_median_tokens_s=float(np.median(batch * legacy.BUDGET / np.array(old_times))),
                          throughput_fraction_change=drift, flag_over_10_percent=abs(drift) > .10,
                          paired_speedup=float(np.median(ratios)), paired_iqr=np.quantile(ratios,[.25,.75]).tolist(),
                          paired_ci95=[float(low),float(high)], n_exact_graph=matching, n_exact_historical=exact_v0)
            if arm != "hf_graph":
                counter = [g["arms"][arm] for g in pairs]
                count = sum(c["verify_calls"] for c in counter)
                matches = sum(c["matched_draft"] for c in counter)
                commits = sum(c["committed_by_verification"] for c in counter)
                assert commits == batch * (legacy.BUDGET - 1) * len(pairs)
                record |= dict(accepted=matches, verify_calls=count, committed=commits,
                               a=matches/(batch*count), tau=1+matches/(batch*count), u=commits/(batch*count))
            samples[arm] = record
        cells.append(dict(batch=batch, prompts=batch*len(pairs), groups=len(pairs), arms=samples))
    return cells


@torch.inference_mode()
def main(smoke):
    out = Path(os.environ["ROM_NEXT_RUN"])
    rows, meta, args = frozen_inputs(out)
    ext.VERIFIER_DIR = ASSETS / "verifier"
    historical = read("q8.json")
    rom_decode, verifier = p.verifier_decoder(args)
    external_decode, original_sha, overlay_sha = ext.check_source(historical)
    assert verifier == original_sha
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    print("Loading pinned Qwen3-8B", flush=True)
    model, tokenizer = p.load_model(args.model, args.dtype, device, args.attn_implementation)
    rom, rom_metadata = p.load_rom(args, device)
    certificate = p.configure_tree(rom, rom_metadata, args, device)
    dense_path = ASSETS / "dense_4096.pt"
    assert p.file_digest(dense_path) == read("dense_fit.json")["checkpoint_sha256"]
    dense = ext.DenseTree(model, dense_path)
    recycling = ext.TokenRecycling(model.config.vocab_size)
    pad = p.pad_id_for(tokenizer, p.stop_ids(model, tokenizer))
    config = legacy.make_generation_config(model, pad)
    by_id = {row["id"]: p.group_prompts(tokenizer, [row], pad)[0][0].tolist() for row in rows}
    for receipt in historical["prompts"]:
        token_hash = p.sha256(json.dumps(by_id[receipt["id"]]).encode("utf8"))
        if token_hash != receipt["token_ids_sha256"]:
            raise ValueError(f"Tokenized input changed for {receipt['id']}")
    report = dict(complete=False, smoke=smoke, cohort_sha256=meta["cohort_sha256"],
                  model=args.model, dtype=args.dtype, attention_backend=args.attn_implementation,
                  rom=rom_metadata, base_verifier_sha256=verifier, overlay_verifier_sha256=overlay_sha,
                  torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device), runner_sha256=p.file_digest(__file__),
                  length=legacy.BUDGET, capacity=legacy.CAPACITY, capture={}, warmup={}, groups=[])

    for batch in (4, 1):
        native_arena = TargetGraphArena(model, batch, legacy.CAPACITY, (1,))
        tree_arena = TargetGraphArena(model, batch, legacy.CAPACITY, legacy.ROM_WIDTHS)
        report["capture"][str(batch)] = dict(native=native_arena.capture_seconds,
                                             target_tree=tree_arena.capture_seconds, dense=dense.capture(batch))
        def rom_arm(inputs):
            token_ids, stats = p.measure(
                model, rom_decode, rom, inputs, device, legacy.BUDGET, args.k, True,
                tree_certificate=certificate, tree_prune_ratio=args.tree_prune_ratio,
                fixed_shortlist=args.fixed_shortlist, tree_protected_depth=args.tree_protected_depth,
                tree_rank_routing=args.tree_rank_routing, target_graph=tree_arena)
            return {**stats, "seconds": stats["wall_seconds"], "tokens": token_ids.tolist()}

        controls = dict(
            hf_graph=lambda inputs: legacy.measure_hf(model, inputs, config, native_arena),
            rom_v0=rom_arm,
            recycling=lambda inputs: ext.external_measure(
                model, external_decode, inputs, pad, legacy.BUDGET, tree_arena, recycling),
            dense_4096=lambda inputs: ext.external_measure(
                model, external_decode, inputs, pad, legacy.BUDGET, tree_arena, dense))
        warmups = []
        for start in (0, legacy.PER_TASK):
            group = rows[start:start+batch]
            inputs = tuple(x.to(device) for x in p.padded([by_id[row["id"]] for row in group], pad))
            warm = {arm: controls[arm](inputs) for arm in ARMS}
            warmups.append({arm: warm[arm]["seconds"] for arm in ARMS})
        recycling.reset()
        report["warmup"][str(batch)] = warmups
        print(f"B={batch} capture/warmup complete", flush=True)
        per_task = 8 if smoke else legacy.PER_TASK
        for task, name in enumerate(legacy.DATASETS):
            offset = task * legacy.PER_TASK
            for index, start in enumerate(range(offset, offset + per_task, batch)):
                group = rows[start:start+batch]
                ids = [row["id"] for row in group]
                inputs = tuple(x.to(device) for x in p.padded([by_id[key] for key in ids], pad))
                run_order = order(index, batch, task)
                observations = {arm: controls[arm](inputs) for arm in run_order}
                if any(len(v["tokens"]) != batch or any(len(seq) != legacy.BUDGET for seq in v["tokens"])
                       for v in observations.values()):
                    raise ValueError("All arms must finish the same fixed horizon")
                report["groups"].append(dict(batch=batch, ids=ids, task=name, order=run_order, arms=observations))
                p.save_json(out / "timing.json", report)
                if index % 4 == 3 or index == per_task // batch - 1:
                    print(f"B={batch} {name}: {index+1}/{per_task//batch} pairs", flush=True)
        del controls, tree_arena, native_arena
        del dense.graph, dense.result, dense.static_state, dense.anchors, dense.widths
        torch.cuda.empty_cache()
    report["summary"] = summary(report)
    report["complete"] = True
    p.save_json(out / "timing.json", report)
    p.save_json(out / "summary.json", report["summary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args().smoke)

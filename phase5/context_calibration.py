"""Fit shared target context maps using both draft teachers' linear responses."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture, save_output
from phase4.qualify import sample_ci
from phase4.teacher_bank import bucket
from phase5.context_subspace import FactorizedFusion, fit_shared_context
from phase5.eagle_capture import TEACHER, official_eagle
from phase5.eagle_rollout import packed_rollout
from phase5.teacher_capture import (DSPARK, LAYERS, STEP, TARGET, accepted, anchor_geometry, choose,
                                    greedy_from_base, load_sources, official_dspark, parallel_hidden,
                                    target_replay)


RANKS = (256, 512)
METHODS = ("native", "legacy256", "pod256", "pod512", "joint256", "joint512")


def distinct(rows, split, count):
    """Keep one draw per source document and guarantee a substantial late stratum."""
    selected = {}
    for index, minimum in enumerate((512, 0)):
        candidates = [r for r in rows if r["document"] not in selected
                      and r.get("inherited_output_tokens", 0) + len(r["output_ids"]) >= minimum]
        limit = count // 2 if index == 0 else count
        for row in choose(candidates, split, 0, f"context-fit-v1/{split}/{minimum}"):
            selected.setdefault(row["document"], row)
            if len(selected) >= limit:
                break
    if len(selected) != count or any(row["split"] != split for row in selected.values()):
        raise ValueError(f"Could not freeze {count} distinct source documents for {split}")
    return list(selected.values())


def collect(capture, rows, padding):
    samples = [[] for _ in LAYERS]
    for group in bucket(rows, 12288, 8):
        for _, _, layers in target_replay(capture, group, padding):
            use = torch.linspace(0, len(layers[0]) - 1, min(len(layers[0]), 64), device="cuda").long()
            for values, layer in zip(samples, layers, strict=True):
                values.append(layer[use].cpu())
    return [torch.cat(chunks) for chunks in samples]


def eagle_chain(model, raw, source, anchors, truth):
    cache = DynamicCache()
    words = torch.tensor(source["consumed"][1:] + source["output_ids"][-1:], device="cuda")[None]
    positions = torch.arange(raw.shape[1], device="cuda")[None]
    hidden = model(hidden_states=raw, input_ids=words, position_ids=positions, use_cache=True,
                   attention_mask=torch.ones_like(positions), past_key_values=cache)
    return torch.stack([scores[len(anchors):].argmax(-1)
                        for _, scores in packed_rollout(model, hidden, cache, anchors, truth)], dim=-1)


def score(model, family, source, layers, fusions):
    offsets, anchors, valid, previous, labels = anchor_geometry(source, "cuda")
    raw = torch.cat(layers, dim=-1)[None]
    baseline = fusions["native"](raw).float()
    scale = baseline.square().sum().clamp_min(1e-9)
    records, residual = {}, {}
    try:
        for name, fc in fusions.items():
            model.fc = fc
            if family == "dspark":
                latent = parallel_hidden(model, raw, anchors, previous[:, 0])
                proposal, _ = greedy_from_base(model, model.compute_logits(latent), previous[:, 0])
            else:
                proposal = eagle_chain(model, raw, source, anchors, labels)
            records[name] = accepted(proposal, labels, valid).tolist()
            if name != "native":
                residual[name] = float((fc(raw).float() - baseline).square().sum() / scale)
    finally:
        model.fc = fusions["native"]
    rows = []
    for i, offset in enumerate(offsets):
        rows.append(dict(document=source["document"], id=source["id"], offset=offset,
                         accepted={name: values[i] for name, values in records.items()}))
    return rows, dict(document=source["document"], relative_fusion_mse=residual)


def summarise(rows):
    result = {}
    for label, floor in (("all", 0), ("late_128", 128), ("late_512", 512), ("late_1024", 1024)):
        cases = [r for r in rows if r["offset"] >= floor]
        if not cases:
            continue
        comparisons = {}
        for a, b in (("joint256", "pod256"), ("joint512", "pod512"), ("joint512", "native")):
            by_document = {}
            for row in cases:
                totals = by_document.setdefault(row["document"], [0, 0])
                totals[0] += row["accepted"][a] - row["accepted"][b]
                totals[1] += 1
            comparisons[f"{a}_minus_{b}"] = sample_ci(by_document, 11197 + floor, 6000)
        result[label] = dict(
            documents=len({r["document"] for r in cases}), anchors=len(cases),
            A={arm: sum(r["accepted"][arm] for r in cases) / len(cases) for arm in METHODS},
            survival={arm: [sum(r["accepted"][arm] >= step for r in cases) / len(cases)
                            for step in range(1, STEP + 1)] for arm in METHODS},
            contrasts=comparisons,
        )
    return result


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, nargs="+", required=True)
    cli.add_argument("--legacy", type=Path, required=True)
    cli.add_argument("--train-documents", type=int, default=144)
    cli.add_argument("--dev-documents", type=int, default=80)
    args = cli.parse_args()
    if min(args.train_documents, args.dev_documents) < 2:
        cli.error("Need multiple independent parent documents in each cohort")
    torch.manual_seed(991351)
    torch.set_float32_matmul_precision("high")
    start = perf_counter()
    all_rows, receipts = load_sources(args.source)
    training = distinct(all_rows, "train", args.train_documents)
    held_out = distinct(all_rows, "dev", args.dev_documents)
    if {r["document"] for r in training} & {r["document"] for r in held_out}:
        raise ValueError("Calibration and evaluation source documents overlap")
    legacy = torch.load(args.legacy, map_location="cpu", weights_only=True, mmap=True)
    if tuple(legacy["layers"]) != LAYERS or any(p["basis"].shape != (4096, 256) for p in legacy["context_maps"]):
        raise ValueError("Expected the frozen shared five-layer 256-rank context maps")
    target = AutoModelForCausalLM.from_pretrained(TARGET, local_files_only=True, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").eval().cuda()
    capture = Capture(target, None, LAYERS)
    pad = int(target.generation_config.pad_token_id or 151643)
    dspark, eagle = official_dspark(), official_eagle()
    teachers = dict(dspark=dspark, eagle=eagle)
    try:
        samples = collect(capture, training, pad)
        maps = fit_shared_context({name: model.fc.weight for name, model in teachers.items()}, samples, RANKS)
        maps["legacy256"] = legacy["context_maps"]
        output = Path(os.environ["ROM_NEXT_RUN"])
        recipe = dict(layers=list(LAYERS), training_ids=[r["id"] for r in training],
                      rows=len(samples[0]), frozen_sources=receipts)
        for name, blocks in maps.items():
            if name != "legacy256":
                save_output(output / f"{name}.pt", recipe | dict(context_maps=blocks, method=name))
        fusions = {family: {"native": model.fc} |
                  {name: FactorizedFusion(model.fc, maps[name], family) for name in METHODS[1:]}
                  for family, model in teachers.items()}
        cases = {name: [] for name in teachers}
        errors = {name: [] for name in teachers}
        count = 0
        for group in bucket(held_out, 12288, 8):
            for source, _, layers in target_replay(capture, group, pad):
                for family, model in teachers.items():
                    rows, error = score(model, family, source, layers, fusions[family])
                    cases[family].extend(rows)
                    errors[family].append(error)
                count += 1
                if count % 8 == 0:
                    print(f"{count}/{len(held_out)} matched reference trajectories", flush=True)
    finally:
        capture.close()
    paired = {name: summarise(rows) for name, rows in cases.items()}
    out = Path(os.environ["ROM_NEXT_RUN"])
    save_json(out / "shared_context_calibration.json", dict(
        scopes=paired, cases=cases, reconstruction=errors, calibration=recipe,
        development_ids=[row["id"] for row in held_out], legacy_sha256=file_digest(args.legacy),
        teachers={name: file_digest(path/"model.safetensors") for name, path in
                  (("dspark", DSPARK), ("eagle", TEACHER))},
        projection_sha256={name: file_digest(out / f"{name}.pt") for name in METHODS[2:]},
        elapsed_seconds=perf_counter()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        scope="Only official five-layer context fusion is varied. Joint calibration emits the same "
              "encoder for both backbones and decodes each teacher response analytically. Quantized coordinates "
              "and actual native winner labels are used. All choices use development trajectories only.",
    ))
    for name, result in paired.items():
        for stratum, entries in result.items():
            print(name, stratum, entries, flush=True)


if __name__ == "__main__":
    main()

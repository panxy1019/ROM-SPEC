"""Freeze a new natural-EOS IFEval panel using the original Phase II rates."""

import json
import os
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

VERSION = "ROM-Spec-phase3-holdout-natural-v1"
LOCAL_MODEL = Path("models/Qwen3-8B")
CLUSTER_MODEL = Path("/data/panxy/deim-anderson-20261202/models/Qwen3-8B")
PHASE2_TRACE = Path("results/raw/P2-R3-holdout-arrivals-003/holdout_natural.json")
PHASE2_NATURAL_SHA256 = "8357c55d630b68421f3e449b3a2042b45c834772cd4ffbd96d20d4f1ad0075ae"
PHASE2_FIXED_SHA256 = "a3e2ab4e0765e6aca5f7029c463b3c0fe211b1b7973ed2a79ef2b0e2c23c752f"
CAPS = (128, 256, 384, 512)
CASES_PER_BLOCK = 32
SEEDS = (193133, 193153, 193181)
SMOKE_CASES = 8
SMOKE_SEED = 193201
PHASE2_RATES = (1.4809444371466527, 2.9618888742933054, 4.739022198869288,
                6.516155523445272, 7.700911073162594)


def resolve_model(model=None):
    candidates = (model,) if model is not None else (LOCAL_MODEL, CLUSTER_MODEL)
    for path in candidates:
        if (path / "tokenizer.json").is_file():
            return path.resolve()
    raise FileNotFoundError(f"Qwen3-8B tokenizer.json was unavailable at {', '.join(map(str, candidates))}; pass --model")


def build_traces(selection, rates, seeds):
    """Hold per-prompt caps constant across rates with normalized Poisson arrivals."""
    block_size = len(selection) // len(seeds)
    if block_size % len(CAPS) or len(selection) != len(seeds) * block_size:
        raise ValueError("Each block must balance all four caps")
    traces = []
    for block, seed in enumerate(seeds):
        start = block * block_size
        cases = selection[start:start + block_size]
        caps = np.repeat(CAPS, block_size // len(CAPS))
        np.random.default_rng(seed).shuffle(caps)
        for rate_number, rate in enumerate(rates):
            rng = np.random.default_rng(seed + (rate_number + 1) * 100_000)
            order = rng.permutation(block_size)
            offsets = np.r_[0, np.cumsum(rng.exponential(1 / rate, block_size - 1))]
            offsets *= (block_size - 1) / (rate * offsets[-1])
            requests = [
                dict(id=f"p3-if-{seed}-{rate_number}-{position}", problem=cases[index]["id"],
                     prompt_row=start + int(index), input_ids=cases[index]["input_ids"],
                     planned_s=float(offsets[position]), output_length=int(caps[index]))
                for position, index in enumerate(order)
            ]
            traces.append(dict(trace=f"{seed}-{rate_number}", seed=seed, rate=rate, requests=requests))
    return traces


def validate_panel(manifest):
    smoke = manifest["smoke"]
    seeds = (SMOKE_SEED,) if smoke else SEEDS
    rates = (PHASE2_RATES[2],) if smoke else PHASE2_RATES
    size = SMOKE_CASES if smoke else CASES_PER_BLOCK * len(SEEDS)
    selected = manifest["selection"]
    keys = {str(row["source_key"]) for row in selected}
    excluded = set(manifest["phase2_excluded_source_keys"])
    if (manifest["phase2_natural_sha256"] != PHASE2_NATURAL_SHA256 or len(excluded) != 256
            or len(selected) != size or len(keys) != size or keys & excluded
            or tuple(manifest["rates"]) != rates or tuple(manifest["seeds"]) != seeds):
        raise ValueError("The Phase III panel differs from the sealed source-key, rate, or block design")
    if manifest["traces"] != build_traces(selected, rates, seeds):
        raise ValueError("The sealed requests differ from the deterministic paired arrivals")


def freeze(source, phase2_trace, smoke, model=None):
    from benchmarks.paired_rom import file_digest, sha256
    from benchmarks.upgrade_horizon import load_cohort
    from phase2.independent_workload import (
        CAL,
        CODE,
        MATH,
        PANEL,
        PUBLIC_SHA256,
        REVISION,
        Exclusions,
    )
    from transformers import AutoTokenizer

    if file_digest(source) != PUBLIC_SHA256:
        raise ValueError("The public IFEval source bytes differ from the pinned release")
    if file_digest(phase2_trace) != PHASE2_NATURAL_SHA256:
        raise ValueError("Expected the exact Phase II five-rate plus quality-extension manifest")
    phase2 = json.loads(phase2_trace.read_text(encoding="utf-8"))
    raw = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key = {str(item["key"]): item for item in raw}
    if len(raw) != 541 or len(by_key) != len(raw):
        raise ValueError("The pinned IFEval release must contain 541 unique source keys")
    used = {str(item["source_key"]) for item in phase2["selection"]}
    if len(used) != 256 or not used <= by_key.keys():
        raise ValueError("Expected all 256 Phase II performance and quality-only source keys")
    model = resolve_model(model)
    tokenizer_hash = file_digest(model / "tokenizer.json")
    if tokenizer_hash != phase2["tokenizer_sha256"]:
        raise ValueError("The tokenizer differs from the original Phase II serving target")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def read_rows(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    historic, _ = load_cohort()
    development = json.loads(PANEL.read_text(encoding="utf-8"))["selected"]
    reference = (
        [by_key[key]["prompt"] for key in sorted(used)]
        + [row["question"] for row in read_rows(MATH)]
        + [row["text"] for row in read_rows(CODE)]
        + [row["prompt"] for row in read_rows(CAL) + historic + development]
        + [row["question"] for row in read_rows(Path("data/prior/raw/gsm8k_test.jsonl"))]
        + [turn for row in read_rows(Path("data/prior/mt_bench.jsonl")) for turn in row["turns"]]
    )
    exclusions = Exclusions(tokenizer, reference)
    removed = {}
    selected = []
    required = CASES_PER_BLOCK * len(SEEDS) + (SMOKE_CASES if smoke else 0)
    for item in sorted(raw, key=lambda row: sha256(f"{VERSION}/{row['key']}".encode())):
        key = str(item["key"])
        reason = "phase2_sealed_source_key" if key in used else exclusions.detect(item["prompt"])
        if reason:
            removed[key] = reason
            continue
        tokens = tokenizer.apply_chat_template(
            [dict(role="user", content=item["prompt"])],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        if len(tokens) + max(CAPS) > phase2["context_cap"]:
            removed[key] = "exceeds_frozen_service_context_budget"
            continue
        selected.append(dict(id=f"ifeval/{key}", source_key=item["key"], input_ids=tokens,
                             input_token_count=len(tokens), text_sha256=sha256(item["prompt"].encode("utf-8"))))
        exclusions.add(item["prompt"])
        if len(selected) == required:
            break
    if len(selected) != required:
        raise ValueError(f"Only {len(selected)} distinct, eligible IFEval prompts for {required} cases")
    rates, seeds = phase2["rates"], SEEDS
    if tuple(rates) != PHASE2_RATES:
        raise ValueError("Expected five original natural serving rates")
    if smoke:
        selected, rates, seeds = selected[-SMOKE_CASES:], [phase2["quality_rate"]], (SMOKE_SEED,)
    instruction_counts = Counter(kind for row in selected for kind in by_key[str(row["source_key"])]["instruction_id_list"])
    return dict(version=VERSION, smoke=smoke, revision=REVISION, source_sha256=PUBLIC_SHA256,
                phase2_natural_sha256=PHASE2_NATURAL_SHA256, phase2_fixed_sha256=PHASE2_FIXED_SHA256,
                phase2_excluded_source_keys=sorted(used), tokenizer_sha256=tokenizer_hash,
                seeds=seeds, rates=rates, quality_rate=phase2["quality_rate"], caps=CAPS,
                obey_eos=True, enable_thinking=False, context_cap=phase2["context_cap"],
                ttft_slo_s=phase2["ttft_slo_s"], tpot_slo_s=phase2["tpot_slo_s"],
                tokenizer_format=phase2["tokenizer_format"], selection=selected,
                performance_selection_count=len(selected), removed=removed,
                instruction_counts=dict(instruction_counts), traces=build_traces(selected, rates, seeds))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Pinned official IFEval source, defaults to Phase II asset")
    parser.add_argument("--phase2-trace", type=Path, default=PHASE2_TRACE)
    parser.add_argument("--model", type=Path, help="Pinned local Qwen3-8B model directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Freeze eight separate prompts at the middle load")
    args = parser.parse_args()
    if args.output is None and "ROM_NEXT_RUN" not in os.environ:
        parser.error("Set ROM_NEXT_RUN or pass --output")

    from benchmarks.paired_rom import file_digest, save_json
    from phase2.independent_workload import SOURCE

    output = args.output or Path(os.environ["ROM_NEXT_RUN"]) / "phase3_natural_arrivals.json"
    manifest = freeze(args.source or SOURCE, args.phase2_trace, args.smoke, args.model)
    validate_panel(manifest)
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
            raise FileExistsError(f"Refusing to replace a different frozen panel at {output}")
    else:
        save_json(output, manifest)
    print(f"{len(manifest['selection'])} prompts, {len(manifest['traces'])} traces, SHA-256 {file_digest(output)}")


if __name__ == "__main__":
    main()

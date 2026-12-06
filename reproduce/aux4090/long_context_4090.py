"""Compare full and clipped DSpark history on local, EOS-respecting long target trajectories."""

import argparse
import json
from random import Random
import sys
from time import perf_counter

import numpy as np
import torch
import transformers

from aux_target_bank import LAYERS, ROOT, TARGET, digest
from aux_teacher_oracle import STEPS, cond_accept, markov, parallel
from stage_public_teachers import PIN

OFFSETS = (0, 128, 256, 512, 768, 1024)
WINDOWS = (None, 1024, 512, 192)
OUTPUT_LIMIT = 1152
SAMPLE_COUNT = 40
BANK = ROOT / "long_context_4090.pt"
RECEIPT = ROOT / "long_context_4090_receipt.json"
SUMMARY = ROOT / "dspark_long_context_4090.json"


def prompts(count=SAMPLE_COUNT, seed_start=40009):
    for index in range(count):
        seed = seed_start + index
        rng = Random(seed)
        group = index % 4
        if group == 0:
            edges = [(i, i + 1, rng.randrange(1, 12)) for i in range(11)]
            pairs = [(i, j) for i in range(12) for j in range(i + 2, 12)]
            edges += [(i, j, rng.randrange(1, 20)) for i, j in rng.sample(pairs, 16)]
            task = (
                f"Audit the directed weighted graph {edges}. Run Dijkstra from 0 in full, "
                "show each settled distance and the shortest route to every node, then contrast "
                "it with the unweighted routes. Provide a Python implementation with explicit "
                "tie handling, a reproducible test of every returned route, and a complexity argument."
            )
        elif group == 1:
            rows = [(rng.randint(45, 245), rng.randint(3, 43)) for _ in range(16)]
            task = (
                f"A packet batch has (payload bytes, elapsed milliseconds) records {rows}. "
                "Build an auditable comparison of the per-record median transfer rate, its 10% "
                "trimmed mean, and the pooled rate. Show intermediate quantities, unit conversions, "
                "why the estimates differ, and a complete standard-library Python implementation with tests "
                "for incomplete data, zero time, singletons, and exact fractions."
            )
        elif group == 2:
            values = [rng.randrange(1, 650) for _ in range(13)]
            modulus = rng.choice([35, 77, 105, 143])
            task = (
                f"Teach linear congruences using modulus {modulus} and the coefficient sequence {values}. "
                "For each coefficient, solve a*x == 6 modulo the modulus and explain existence and "
                "multiplicity. Derive the extended Euclidean solution and include a tested Python program "
                "that enumerates the solution set to cross-check the symbolic derivation. Include the "
                "worked steps for both a soluble case and an insoluble case."
            )
        else:
            records = [(i, rng.randrange(3, 9), rng.randrange(2, 14)) for i in range(16)]
            target = rng.randrange(17, 28)
            task = (
                f"Given item records (id, weight, benefit) {records} and capacity {target}, "
                "derive a 0/1 knapsack recurrence, give the optimal selection and a compact trace "
                "of the decisions, and implement two algorithms in Python: reconstruction by dynamic "
                "programming and an independent small-instance brute-force oracle. Include tests and "
                "show how a deterministic tie policy affects reconstruction."
            )
        yield f"aux-long-{seed}", group, task


@torch.inference_mode()
def generate(suite=None, bank=BANK, receipt_path=RECEIPT, output_limit=OUTPUT_LIMIT):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if bank.exists() or receipt_path.exists():
        raise ValueError("Use a fresh output path for target generation")
    if suite is None:
        suite = list(prompts())
    target = AutoModelForCausalLM.from_pretrained(
        TARGET, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    tok = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    tok.padding_side = "left"
    eos = target.generation_config.eos_token_id
    marked = set(eos if isinstance(eos, list) else [eos])
    rows = []
    for start in range(0, len(suite), 8):
        group = suite[start:start + 8]
        rendered = tok.apply_chat_template(
            [[{"role": "user", "content": text}] for _, _, text in group],
            tokenize=False, enable_thinking=False, add_generation_prompt=True,
        )
        inputs = tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        generated = target.generate(**inputs, do_sample=False, max_new_tokens=output_limit)
        for j, (key, family, _) in enumerate(group):
            initial = inputs.input_ids[j, inputs.attention_mask[j].bool()]
            raw = generated[j, inputs.input_ids.size(1):]
            end = next((i + 1 for i, token in enumerate(raw.tolist()) if token in marked), None)
            tokens = raw[:end]
            consumed = torch.cat((initial, tokens[:-1]))[None]
            replay = target.model(
                consumed, position_ids=torch.arange(consumed.size(1), device="cuda")[None],
                use_cache=False, output_hidden_states=True,
            )
            replayed = torch.cat([
                target.lm_head(block).argmax(-1)
                for block in replay.last_hidden_state[0, initial.numel() - 1:].split(192)
            ])
            features = torch.stack([replay.hidden_states[layer + 1][0] for layer in LAYERS], dim=1)
            rows.append(dict(id=key, family=family, initial=initial.int().cpu(), generated=tokens.int().cpu(),
                             replayed=replayed.int().cpu(), eos=end is not None, hidden=features.cpu()))
        print("Generated and replayed", len(rows), "real local sequences", flush=True)
    partial = bank.with_suffix(".partial")
    torch.save(rows, partial)
    partial.replace(bank)
    receipt = dict(
        hardware=torch.cuda.get_device_name(0), torch_version=torch.__version__, layers=LAYERS,
        transformers_version=transformers.__version__, seeds=[key for key, _, _ in suite],
        prompt_spec=[dict(id=key, stratum=family, text=text) for key, family, text in suite],
        max_generated_tokens=output_limit,
        natural_eos_count=sum(row["eos"] for row in rows),
        output_lengths=[row["generated"].numel() for row in rows],
        replay_aligned=sum(int(row["replayed"].eq(row["generated"]).sum()) for row in rows),
        recorded_tokens=sum(row["generated"].numel() for row in rows),
        bank_sha256=digest(bank),
        target_manifest_sha256=digest(ROOT / "qwen_public_receipt.json"),
    )
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("Archive", receipt["recorded_tokens"], "real tokens,", receipt["natural_eos_count"], "EOS", flush=True)


def name(window):
    return "full" if window is None else str(window)


def stats(rows):
    result = {}
    for off in OFFSETS:
        matches = [r for r in rows if r["offset"] == off and r["verified_steps"] > 0]
        per_offset = {"matched_anchors": len(matches)}
        result[str(off)] = per_offset
        if not matches:
            continue
        ref = np.asarray([r["accepted"]["full"] for r in matches])
        rng = np.random.default_rng(59201 + off)
        draw = rng.integers(0, len(matches), size=(4096, len(matches)))
        for window in WINDOWS:
            key = name(window)
            observed = np.asarray([r["accepted"][key] for r in matches])
            diffs = observed - ref
            per_offset[key] = dict(
                A=float(observed.mean()),
                P_accept_ge_k=[float((observed >= step).mean()) for step in range(1, STEPS + 1)],
                paired_mean_delta_from_full=float(diffs.mean()),
                paired_ci95_from_full=np.quantile(diffs[draw].mean(-1), [.025, .975]).tolist(),
            )
    return result


@torch.inference_mode()
def measure():
    if not RECEIPT.is_file():
        raise ValueError("Generate the local long-context bank before evaluating it")
    receipt = json.loads(RECEIPT.read_text())
    if digest(BANK) != receipt["bank_sha256"]:
        raise ValueError("Independent long-context bank changed")
    sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel

    name_on_disk = "dspark_qwen3_8b_block7"
    exact = digest(ROOT / name_on_disk / "model.safetensors")
    if exact != PIN[name_on_disk][1]:
        raise ValueError("Different DSpark teacher")
    model = Qwen3DSparkModel.from_pretrained(
        ROOT / name_on_disk, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()
    if tuple(model.target_layer_ids) != LAYERS or int(model.block_size) != STEPS:
        raise ValueError("Unexpected teacher feature contract")
    rows, censored = [], {str(off): 0 for off in OFFSETS}
    for record in torch.load(BANK, mmap=True, weights_only=True, map_location="cpu"):
        source = torch.cat((record["initial"], record["generated"])).long().cuda()
        offset = torch.tensor([i for i in OFFSETS if i + 1 < record["generated"].numel()], device="cuda")
        if not offset.numel():
            continue
        anchors = offset + record["initial"].numel()
        positions = offset[:, None] + 1 + torch.arange(STEPS, device="cuda")
        observed = positions < record["generated"].numel()
        index = positions.clamp_max(record["generated"].numel() - 1)
        truth = record["generated"].cuda()[index].long()
        replay = record["replayed"].cuda()[index]
        verified = (observed & truth.eq(replay)).cumprod(-1).bool()
        hidden = record["hidden"].flatten(1).cuda()[None]
        previous = source[anchors]
        accepted = {}
        for window in WINDOWS:
            contextual = parallel(model, hidden, anchors, previous, history_window=window)
            proposed = markov(model, model.compute_logits(contextual), previous)
            accepted[name(window)] = cond_accept(proposed, truth, verified).tolist()
        for j, value in enumerate(offset.tolist()):
            legal = int(verified[j].sum())
            censored[str(value)] += int(legal == 0)
            rows.append(dict(id=record["id"], family=record["family"], offset=value, verified_steps=legal,
                             output_tokens=record["generated"].numel(),
                             accepted={key: arm[j] for key, arm in accepted.items()}))
    first = {row["id"]: row for row in rows if row["offset"] == 0 and row["verified_steps"] == STEPS}
    last = {row["id"]: row for row in rows if row["offset"] == 1024 and row["verified_steps"] == STEPS}
    complete = sorted(first.keys() & last.keys())
    restricted = {}
    for window in WINDOWS:
        key = name(window)
        a = [first[i]["accepted"][key] for i in complete]
        b = [last[i]["accepted"][key] for i in complete]
        if a:
            restricted[key] = dict(initial_A=float(np.mean(a)), late_A=float(np.mean(b)),
                                   paired_mean_late_delta=float(np.mean(np.subtract(b, a))))
    result = dict(
        hardware=torch.cuda.get_device_name(0), torch_version=torch.__version__,
        transformers_version=transformers.__version__, teacher_sha256=exact,
        bank_sha256=receipt["bank_sha256"], receipt_sha256=digest(RECEIPT),
        offset_statistics=stats(rows), anchors_without_aligned_first_token=censored,
        paired_0_and_1024_full_labels=dict(prompts=len(complete), arms=restricted),
        arms=[name(w) for w in WINDOWS], cases=rows,
        scope="Independent constructed long-answer workloads on RTX 4090. Real generated continuations are "
              "censored at native EOS and at the first BF16 target-replay label disagreement within each block. "
              "The intervention changes only access to verified history and is evaluated at the same absolute "
              "RoPE positions. No serving latency or production workload inference is made.",
    )
    SUMMARY.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for off, summary in result["offset_statistics"].items():
        print(off, summary["matched_anchors"], {key: round(points["A"], 3)
              for key, points in summary.items() if key != "matched_anchors"}, flush=True)
    print("Paired initial/late with complete labels", result["paired_0_and_1024_full_labels"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("generate", "measure"))
    parser.add_argument("--count", type=int, default=SAMPLE_COUNT)
    parser.add_argument("--seed-start", type=int, default=40009)
    parser.add_argument("--output-limit", type=int, default=OUTPUT_LIMIT)
    parser.add_argument("--output-stem", default=BANK.stem)
    args = parser.parse_args()
    if (args.count < 1 or args.seed_start < 0 or args.output_limit < 8
            or not args.output_stem.replace("_", "").isalnum()):
        parser.error("Choose positive data counts and a site-local output stem")
    start = perf_counter()
    if args.operation == "generate":
        bank = ROOT / f"{args.output_stem}.pt"
        receipt = ROOT / f"{args.output_stem}_receipt.json"
        generate(list(prompts(args.count, args.seed_start)), bank, receipt, args.output_limit)
    else:
        measure()
    print(f"{args.operation} took {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()

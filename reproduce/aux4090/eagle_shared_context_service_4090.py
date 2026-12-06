"""Pair the two learned context maps in closed-loop DeepSpec EAGLE-3 verification."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from aux_target_bank import ROOT, digest
from dspark_shared_context_service_4090 import (
    HORIZON, PREFIX, TRAINED, FactorizedFusion, paired, selection,
)
from eagle_live_cache_4090 import (
    TEACHER, Reference, autoregression, crop_compatibility, verify_target_capture,
)
from stage_public_teachers import PIN


def frozen_panel(tokenizer, source, target_hash):
    panel = json.loads(source.read_text())
    if (panel["target_receipt_sha256"], panel["prefix_generated_tokens"], panel["horizon"]) != (
        target_hash, PREFIX, HORIZON
    ):
        raise ValueError("The matched DSpark experiment used different target data or lengths")
    rows = panel["rows"]
    for row, expected in zip(rows, selection(), strict=True):
        text_ids = tokenizer.apply_chat_template(
            [dict(role="user", content=expected["text"])], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        if ((row["id"], row["stratum"], row["input_ids"]) !=
                (expected["id"], expected["stratum"], text_ids)
                or len(row["prefix_new_tokens"]) != PREFIX):
            raise ValueError("Changed independent prompt, tokenization or native continuation")
    return rows


def execute(evaluator, fusions, name, inputs, horizon):
    if name == "autoregressive":
        return dict(tokens=autoregression(evaluator.target_model, inputs, horizon))
    evaluator.draft_model.fc = fusions[name]
    return evaluator.run_speculative(inputs, "official", horizon)


CONTEXT_COMPARISONS = (
    ("trained_joint512", "trained_pod512"),
    ("trained_joint512", "official"),
    ("trained_pod512", "official"),
)


def summarize(rows, fusions, comparisons=CONTEXT_COMPARISONS):
    metrics = {}
    for name in ("autoregressive", *fusions):
        arms = [row["arms"][name] for row in rows]
        metrics[name] = dict(
            median_tokens_per_second=median(row["tokens_per_second"] for row in arms),
            exact_vs_autoregressive=sum(row["exact_vs_autoregressive"] for row in arms),
            median_peak_allocated_mib=median(row["peak_allocated_mib"] for row in arms),
        )
        if name in fusions:
            rounds = sum(row["rounds"] for row in arms)
            metrics[name].update(
                accepted_per_round=sum(row["accepted"] for row in arms) / rounds,
                realized_u=sum(len(row["tokens"]) - 1 for row in arms) / rounds,
                target_verifier_rows=sum(row["verifier_rows"] for row in arms),
                fusion_logical_mib=sum(t.numel() * t.element_size()
                                       for t in fusions[name].state_dict().values()) / (1 << 20),
            )
    effects = {}
    for left, right in comparisons:
        effects[f"{left}_vs_{right}"] = paired(rows, left, right)
        effects[f"{left}_vs_{right}"]["exact_output_pairs"] = sum(
            row["arms"][left]["tokens"] == row["arms"][right]["tokens"] for row in rows
        )
    return metrics, effects


def measure_panel(evaluator, fusions, panel, out):
    names = ("autoregressive", *fusions)
    rows = []
    for i, record in enumerate(panel):
        inputs = torch.tensor([record["input_ids"] + record["prefix_new_tokens"]], device="cuda")
        if not i:
            for name in names:
                execute(evaluator, fusions, name, inputs, 16)
        order = record["order"]
        if len(order) != len(names) or set(order) != set(names):
            raise ValueError("Changed paired rotation schedule")
        arms = {}
        for name in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            arm = execute(evaluator, fusions, name, inputs, HORIZON)
            torch.cuda.synchronize()
            arm["seconds"] = perf_counter() - start
            arm["tokens_per_second"] = HORIZON / arm["seconds"]
            arm["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / (1 << 20)
            if len(arm["tokens"]) != HORIZON:
                raise ValueError("A measured arm changed the fixed output horizon")
            arms[name] = arm
        native = arms["autoregressive"]["tokens"]
        if "arms" in record and native != record["arms"]["autoregressive"]["tokens"]:
            raise ValueError(f"Different frozen-target autoregression on {record['id']}")
        for arm in arms.values():
            arm["exact_vs_autoregressive"] = arm["tokens"] == native
        row = {field: record[field] for field in ("id", "stratum", "input_ids", "prefix_new_tokens", "order")}
        row["arms"] = arms
        rows.append(row)
        with (out / "cases.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        print(i + 1, record["id"],
              {name: (round(arm["tokens_per_second"], 2), round(arm.get("accepted_per_round", 0), 3))
               for name, arm in arms.items()}, flush=True)

    return rows


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-stem", default="eagle_shared_context_service_4090")
    args = cli.parse_args()
    if not args.output_stem.replace("_", "").isalnum():
        cli.error("Use a fresh site-local directory name")
    out = ROOT / args.output_stem
    out.mkdir(exist_ok=False)
    crop_compatibility()
    torch.set_float32_matmul_precision("high")
    teacher_hash = digest(ROOT / TEACHER / "model.safetensors")
    target_hash = digest(ROOT / "qwen_public_receipt.json")
    proof = json.loads((TRAINED / "eagle.json").read_text())
    if (proof["family"], proof["checkpoint_sha256"], teacher_hash) != ("eagle", PIN[TEACHER][1], PIN[TEACHER][1]):
        raise ValueError("Changed official EAGLE-3 weights or fusion fitting receipt")
    checkpoints = {name: proof["training"][name]["checkpoint_sha256"] for name in ("pod512", "joint512")}
    evaluator = Reference()
    verify_target_capture(evaluator.target_model, evaluator.tokenizer)
    source = ROOT / "dspark_shared_context_service_4090.json"
    panel = frozen_panel(evaluator.tokenizer, source, target_hash)
    fusions = {"official": evaluator.draft_model.fc}
    fusions.update({f"trained_{name}": FactorizedFusion(TRAINED / f"{name}.pt", sha, teacher="eagle")
                    for name, sha in checkpoints.items()})

    rows = measure_panel(evaluator, fusions, panel, out)

    metrics, effects = summarize(rows, fusions)
    report = dict(
        hardware=torch.cuda.get_device_name(), target_receipt_sha256=target_hash,
        teacher_sha256=teacher_hash, context_checkpoint_sha256=checkpoints,
        matched_dspark_panel_sha256=digest(source), source_sha256=digest(Path(__file__)),
        prefix_generated_tokens=PREFIX, horizon=HORIZON, metrics=metrics, paired=effects, rows=rows,
        scope="RTX 4090 paired batch-one DeepSpec reference with intact official shifted recurrence, "
              "dense draft cache and full width-eight target verification. The two fitted fusion maps "
              "use the same rank, training budget and runtime. Timed runs re-prefill a fixed native "
              "512-token continuation. All fusion modules are co-resident for the comparison.",
    )
    pending = out / "report.pending"
    with pending.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    pending.rename(out / "report.json")
    print(metrics, effects, flush=True)


if __name__ == "__main__":
    main()

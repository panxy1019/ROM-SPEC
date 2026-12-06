"""Select DSpark verification policies on independent RTX 4090 development prompts."""
from collections import Counter
from dataclasses import replace
import json
import math
from statistics import median
from time import perf_counter

import torch

from aux_target_bank import ROOT, digest
from dspark_projected_reference_4090 import Reference
from dspark_verify_width_4090 import crop_compatibility
from long_context_4090 import RECEIPT
from stage_public_teachers import PIN


class AdaptiveReference(Reference):
    cut_logit = None

    def _propose(self, **kwargs):
        proposal = super()._propose(**kwargs)
        if self.cut_logit is None:
            return proposal
        confidence = proposal.confidence_logits
        if proposal.draft_token_count != 7 or confidence is None or confidence.shape != (1, 7):
            raise ValueError("The discrete scheduler needs all seven official confidence scores")
        if confidence[0, 3].item() >= self.cut_logit:
            return proposal
        return replace(
            proposal, draft_token_count=3, verify_input_ids=proposal.verify_input_ids[:, :4],
            draft_probs=proposal.draft_probs[:, :3], confidence_logits=confidence[:, :3],
        )


def measure(model, arm, ids, length):
    policy, threshold = arm
    model.args.confidence_threshold = threshold if policy == "official" else 0.
    model.cut_logit = math.log(threshold / (1. - threshold)) if policy == "discrete" else None
    model.args.max_new_tokens = length
    model.physical.clear()
    torch.cuda.synchronize()
    start = perf_counter()
    result = model.generate_one_sample(input_ids=ids, stop_token_ids=None)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    emitted = result.output_ids[0, ids.shape[1]:].tolist()
    widths = Counter(model.physical)
    rounds = sum(widths.values())
    actual = result.accepted_draft_lengths
    if len(emitted) != length or rounds != len(actual) or not rounds:
        raise ValueError("Unexpected verifier round or emitted length")
    if any(a >= q or not 1 <= q <= 8 for a, q in zip(actual, model.physical, strict=True)):
        raise ValueError("A round accepted beyond its physical verifier width")
    if policy == "wide" and set(widths) != {8}:
        raise ValueError("The fixed-width control left Q8")
    if policy == "discrete" and set(widths) - {4, 8}:
        raise ValueError("The discrete policy must use Q4 or Q8")
    return dict(tokens=emitted, seconds=elapsed, Tok_s=length / elapsed, rounds=rounds,
                accepted=sum(actual), rows=sum(model.physical), widths=dict(widths))


def panel(model):
    source = json.loads(RECEIPT.read_text(encoding="utf-8"))
    count = Counter()
    folds = [[], []]
    used = set()
    for row in source["prompt_spec"]:
        name, stratum = row["id"], row["stratum"]
        if name in used:
            raise ValueError("Duplicate prompt between the policy-selection and holdout panel")
        used.add(name)
        group = 0 if count[stratum] < 5 else 1
        count[stratum] += 1
        encoded = model.tokenizer.apply_chat_template(
            [dict(role="user", content=row["text"])], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        folds[group].append((name, torch.tensor([encoded], device="cuda")))
    if sorted(count.values()) != [10, 10, 10, 10] or [len(f) for f in folds] != [20, 20]:
        raise ValueError("Expected two balanced, disjoint twenty-prompt panels")
    return folds


def pair(model, arm_names, arms, prompts, length, stage):
    results = []
    for i, (name, ids) in enumerate(prompts):
        offset = i % len(arm_names)
        order = arm_names[offset:] + arm_names[:offset]
        values = {tag: measure(model, arms[tag], ids, length) for tag in order}
        results.append(dict(prompt=name, input_tokens=ids.shape[1], order=order, arms=values))
        print(stage, name, {k: round(x["Tok_s"], 2) for k, x in values.items()}, flush=True)
    return results


def summarize(rows):
    report = {}
    for arm in rows[0]["arms"]:
        runs = [case["arms"][arm] for case in rows]
        baseline = [case["arms"]["wide"] for case in rows]
        count = sum(x["rounds"] for x in runs)
        widths = Counter()
        for x in runs:
            widths.update(x["widths"])
        report[arm] = dict(
            median_Tok_s=median(x["Tok_s"] for x in runs),
            median_paired_ratio=median(x["Tok_s"] / b["Tok_s"] for x, b in zip(runs, baseline, strict=True)),
            raw_accepted_per_round=sum(x["accepted"] for x in runs) / count,
            realized_emitted_per_round=sum(len(x["tokens"]) - 1 for x in runs) / count,
            verification_rows=sum(x["rows"] for x in runs), widths=dict(widths),
            full_sequence_matches=sum(x["tokens"] == b["tokens"] for x, b in zip(runs, baseline, strict=True)),
        )
    return report


@torch.inference_mode()
def main():
    torch.manual_seed(20261204)
    name = "dspark_qwen3_8b_block7"
    exact = digest(ROOT / name / "model.safetensors")
    if exact != PIN[name][1]:
        raise ValueError("Unexpected DSpark teacher weights")
    crop_compatibility()
    model = AdaptiveReference(name)
    development, holdout = panel(model)
    arms = {
        "wide": ("wide", 0.),
        "official-025": ("official", .25),
        "official-050": ("official", .50),
        "discrete-025": ("discrete", .25),
        "discrete-050": ("discrete", .50),
    }
    for arm in arms.values():
        measure(model, arm, development[0][1], 24)
    dev_length, holdout_length = 128, 256
    dev_runs = pair(model, list(arms), arms, development, dev_length, "development")
    dev = summarize(dev_runs)
    chosen = [
        max(sorted(tag for tag in arms if tag.startswith(family)),
            key=lambda tag: dev[tag]["median_paired_ratio"])
        for family in ("official-", "discrete-")
    ]
    print("frozen selections", chosen, json.dumps(dev), flush=True)
    test_runs = pair(model, ["wide", *chosen], arms, holdout, holdout_length, "holdout")
    test = summarize(test_runs)
    evidence = dict(
        hardware=torch.cuda.get_device_name(0), teacher_sha256=exact, prompts_sha256=digest(RECEIPT),
        policies=arms, selected=chosen, development_tokens=dev_length, holdout_tokens=holdout_length,
        development=dev, holdout=test, development_cases=dev_runs, holdout_cases=test_runs,
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() >> 20,
        scope="Separate RTX 4090 pinned DeepSpec greedy BF16 reference including prefill. All policies"
              " draft seven tokens. The fixed caps change only physical target verification."
              " Horizons are fixed and EOS stopping is disabled.",
    )
    path = ROOT / "dspark_adaptive_width_4090.json"
    path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(test, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

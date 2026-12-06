"""Use new native prefixes to measure the two EAGLE-3 readout objectives in serving."""

import argparse
import json
from pathlib import Path

import torch

from aux_target_bank import ROOT, digest
from dspark_shared_context_service_4090 import (
    COUNT, HORIZON, PREFIX, TRAINED, FactorizedFusion, selection,
)
from eagle_live_cache_4090 import (
    TEACHER, Reference, autoregression, crop_compatibility, verify_target_capture,
)
from eagle_shared_context_service_4090 import measure_panel, summarize
from long_context_4090 import prompts
from stage_public_teachers import PIN


SEED = 770191
FIT = ROOT / "eagle_rollout_readout_4090"
ARMS = ("autoregressive", "official", "response", "rollout")
COMPARISONS = (("rollout", "response"), ("rollout", "official"), ("response", "official"))
FROZEN_FIT_SHA = "37bd2a530ccf4b25e5bef51d8b56c87bc68a2d285b9aacd189648082eb589fe7"


def fresh_prompts():
    old = [(row["id"], row["text"]) for row in selection()]
    for file in ("long_context_4090_receipt.json", "context_train_long_receipt.json", "context_confirm_long_receipt.json"):
        receipt = json.loads((ROOT / file).read_text())
        old.extend((row["id"], row["text"]) for row in receipt["prompt_spec"])
    identifiers = {key for key, _ in old}
    texts = {text for _, text in old}
    chosen = list(prompts(COUNT, seed_start=SEED))
    if len(chosen) != COUNT or len({p[0] for p in chosen}) != COUNT or len({p[2] for p in chosen}) != COUNT:
        raise ValueError("The closed-loop case list has duplicate requests")
    if any(key in identifiers or text in texts for key, _, text in chosen):
        raise ValueError("An evaluation prompt was already used for model fitting or selection")
    return chosen


def panel(evaluator, chosen, prefix):
    seen = set()
    for i, (key, stratum, text) in enumerate(chosen):
        ids = evaluator.tokenizer.apply_chat_template(
            [dict(role="user", content=text)], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        signature = tuple(ids)
        if not ids or signature in seen:
            raise ValueError("The sealed panel must have distinct nonempty tokenized prompts")
        seen.add(signature)
        prompt = torch.tensor([ids], device="cuda")
        burn = autoregression(evaluator.target_model, prompt, prefix)
        if len(burn) != prefix:
            raise ValueError("Expected a fixed-length native continuation")
        offset = (i // len(ARMS) + i % len(ARMS)) % len(ARMS)
        order = [ARMS[(offset + turn) % len(ARMS)] for turn in (0, 1, 3, 2)]
        yield dict(id=key, stratum=stratum, input_ids=ids, prefix_new_tokens=burn, order=order)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-stem", default="eagle_rollout_service_4090")
    args = cli.parse_args()
    if not args.output_stem.replace("_", "").isalnum():
        cli.error("Use a new site-local output name")
    out = ROOT / args.output_stem
    out.mkdir(exist_ok=False)
    crop_compatibility()
    torch.set_float32_matmul_precision("high")
    teacher_sha = digest(ROOT / TEACHER / "model.safetensors")
    report = FIT / "report.json"
    if teacher_sha != PIN[TEACHER][1] or digest(report) != FROZEN_FIT_SHA:
        raise ValueError("Changed frozen EAGLE-3 teacher or matched fit evidence")
    fit = json.loads(report.read_text())
    if fit["training_updates"] != 320 or fit["smoke"] or fit["teacher_sha256"] != teacher_sha:
        raise ValueError("Use both matched full-budget readouts")
    chosen = fresh_prompts()
    with (out / "prompt_panel.json").open("x", encoding="utf-8") as handle:
        json.dump([dict(id=key, stratum=kind, text=text) for key,kind,text in chosen], handle, ensure_ascii=False)
    evaluator = Reference()
    verify_target_capture(evaluator.target_model, evaluator.tokenizer)
    fusions = {"official": evaluator.draft_model.fc}
    checkpoints = {}
    for method in ("response", "rollout"):
        p = FIT / f"{method}.pt"
        checkpoints[method] = digest(p)
        if checkpoints[method] != fit["fits"][method]["checkpoint_sha256"]:
            raise ValueError(f"{method} deployment decoder differs from the reported training")
        trained = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        if (trained["steps"], trained["base_sha256"]) != (320, fit["base_sha256"]):
            raise ValueError("Different context mapping or readout budget")
        fusions[method] = module = FactorizedFusion(TRAINED/"joint512.pt", fit["base_sha256"], teacher="eagle")
        value = trained["decoder"]
        if value.shape != module.decoder.shape or value.dtype != module.decoder.dtype:
            raise ValueError("Changed decoder geometry or precision")
        module.decoder.copy_(value)

    rows = measure_panel(evaluator, fusions, panel(evaluator, chosen, PREFIX), out)
    metrics, effects = summarize(rows, fusions, COMPARISONS)
    result = dict(
        hardware=torch.cuda.get_device_name(), source_sha256=digest(Path(__file__)),
        target_receipt_sha256=digest(ROOT / "qwen_public_receipt.json"), teacher_sha256=teacher_sha,
        fit_receipt_sha256=FROZEN_FIT_SHA, decoder_sha256=checkpoints, base_sha256=fit["base_sha256"],
        fresh_panel_sha256=digest(out / "prompt_panel.json"), seed=SEED, prefix_generated_tokens=PREFIX,
        horizon=HORIZON, metrics=metrics, paired=effects, rows=rows,
        scope="Matched site-local RTX 4090 B1 EAGLE-3 DeepSpec verification. Uses all seven speculative "
              "positions, fixed native continuations and a dense draft cache. Timing includes prefill of "
              "the exact common late prefix. The frozen teacher and both readouts are simultaneously resident.",
    )
    pending = out / "report.pending"
    with pending.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    pending.rename(out / "report.json")
    print(metrics, effects, flush=True)


if __name__ == "__main__":
    main()

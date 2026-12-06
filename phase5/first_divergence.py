"""Re-evaluate first differing generation decisions on the exact shared token prefixes."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch
from torch.nn.functional import linear
from transformers import AutoModelForCausalLM

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import pad_tokens
from phase4.corpus import TARGET
from phase4.horizon_report import align, index, runtime


def mismatches(native, variants):
    signature, reference, _ = index(native)
    pending = defaultdict(list)
    for arm, path in variants.items():
        receipt, cases, _ = index(path)
        if runtime(signature) != runtime(receipt) or cases.keys() != reference.keys():
            raise ValueError(f"{arm} differs in runtime resources or request groups")
        for key, original in reference.items():
            measured = cases[key]
            align(measured, original)
            for request, old, new in zip(
                    original["input_and_length"], original["rows"], measured["rows"], strict=True):
                old_ids, new_ids = old["output_ids"], new["output_ids"]
                for position, (a, b) in enumerate(zip(old_ids, new_ids, strict=True)):
                    if a == b:
                        continue
                    prefix = tuple(request["input_ids"]) + tuple(old_ids[:position])
                    pending[prefix].append(dict(arm=arm, batch=key[0], id=request["id"],
                                                offset=position, native=a, other=b))
                    break
    return pending


@torch.inference_mode()
def inspect(pending, batch):
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    weights = model.get_output_embeddings().weight.float()
    pad = int(model.generation_config.pad_token_id or 151643)
    prefixes = sorted(pending, key=len)
    findings = []
    for start in range(0, len(prefixes), batch):
        inputs = prefixes[start:start + batch]
        ids, mask = pad_tokens([list(prefix) for prefix in inputs], pad, "cuda")
        absolute = (mask.cumsum(-1) - 1).clamp_min(0)
        latent = model.model(input_ids=ids, attention_mask=mask, position_ids=absolute,
                             use_cache=False).last_hidden_state[:, -1]
        highest = linear(latent.float(), weights)
        for row, prefix in zip(highest, inputs, strict=True):
            best_value, best_token = torch.max(row, dim=0)
            rounded = best_value.bfloat16()
            ulp = float(torch.nextafter(rounded, rounded.new_full((), float("inf"))).float() - rounded.float())
            best, winner = float(best_value), int(best_token)
            for case in pending[prefix]:
                a, b = case["native"], case["other"]
                worst_gap = best - min(float(row[a]), float(row[b]))
                findings.append(
                    case | dict(prefix_tokens=len(prefix), reference_winner=winner,
                                native_rank=int((row > row[a]).sum()) + 1,
                                other_rank=int((row > row[b]).sum()) + 1,
                                signed_delta=float(row[a] - row[b]), worst_gap=worst_gap,
                                local_bf16_ulp=ulp, gap_in_local_ulp=worst_gap / ulp)
                )
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("variants", nargs="+", metavar="ARM=DIRECTORY")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("A positive replay batch size is required")
    arms = {k: Path(v) for k, v in (arg.split("=", 1) for arg in args.variants)}
    if len(arms) != len(args.variants):
        parser.error("Use unique arm names")
    torch.set_float32_matmul_precision("highest")
    pending = mismatches(args.native, arms)
    findings = inspect(pending, args.batch) if pending else []
    totals = {}
    for arm in arms:
        events = [row for row in findings if row["arm"] == arm]
        totals[arm] = dict(
            divergences=len(events),
            both_top2=sum(max(row["native_rank"], row["other_rank"]) <= 2 for row in events),
            both_within_one_local_ulp=sum(row["gap_in_local_ulp"] <= 1 for row in events),
            both_within_four_local_ulp=sum(row["gap_in_local_ulp"] <= 4 for row in events),
            over_four_local_ulp=[row["id"] for row in events if row["gap_in_local_ulp"] > 4],
        )
    out = Path(os.environ["ROM_NEXT_RUN"])
    save_json(out / "first_divergence.json", dict(
        totals=totals, distinct_prefixes=len(pending), cases=findings,
        result_sha256={arm: file_digest(path / "horizon_results.json")
                       for arm, path in {"native": args.native, **arms}.items()},
        scope="The shared prefix is replayed with the exact BF16 target in SDPA and an FP32 head "
              "on the captured state. This is a numerical attribution witness, separate from the original "
              "SGLang logits and full downstream quality measurements.",
    ))
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()

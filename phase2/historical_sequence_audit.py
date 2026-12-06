"""Quantify exact historical outputs and first token divergence after official scoring."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from benchmarks import downstream as official
from benchmarks.paired_rom import file_digest, save_json
from phase2.gsm_he_regression import ARMS, RAW, batches, read_preflight


PREFLIGHT = RAW / "P2-Q-gsm-he-preflight-001"


def scores_and_predictions(root, plan, protocol):
    if (root / "status").read_text().strip() != "passed":
        raise ValueError(f"Expected complete scored predictions at {root}")
    manifest = json.loads((root / "manifest.json").read_text())
    scored = json.loads((root / "scores.json").read_text())
    paired = json.loads((root / "quality_paired_regression.json").read_text())
    if (not scored["complete"] or paired["scoring_sha256"] != file_digest(root / "scores.json")
            or manifest["protocol"] != protocol):
        raise ValueError(f"Scoring or prompt contract changed at {root}")
    outputs = {}
    for role in ARMS:
        src = official.checked_arm(root, role, manifest["arms"][role])
        digest = file_digest(src)
        if not (digest == paired["source_generation"][role]["predictions_sha256"]
                == scored["predictions_sha256"][role]):
            raise ValueError(f"Unverified {role} predictions at {root}")
        pulled = official.read_predictions(src, plan)
        if len(pulled) != len(plan):
            raise ValueError(f"Score arm {role} did not contain the complete official test")
        outputs[role] = {(case["dataset"], row["id"]): row["predictions"][role]
                         for case in pulled for row in case["rows"]}
    return scored, paired, outputs


def position_of_difference(left, right):
    lim = min(len(left), len(right))
    for i in range(lim):
        if left[i] != right[i]:
            return i
    return None if len(left) == len(right) else lim


def quantiles(points):
    return np.quantile(points, (0.05, 0.50, 0.95, 0.99)).tolist() if points else None


def summarize(dataset, tasks, outputs, official_score):
    both = []
    counts = Counter()
    for case in tasks:
        name = case["id"]
        left = outputs["target"][(dataset, name)]
        right = outputs["rom"][(dataset, name)]
        control, rom = left["token_ids"], right["token_ids"]
        first = position_of_difference(control, rom)
        prefix_sha = None
        pair = None
        if first is not None:
            joined = case["input_ids"] + control[:first]
            prefix_sha = hashlib.sha256(json.dumps(joined, separators=(",", ":")).encode()).hexdigest()
            pair = [seq[first] if first < len(seq) else None for seq in (control, rom)]
        row = dict(id=name, first=first, prefix_sha256=prefix_sha, divergence_tokens=pair,
                   control_count=len(control), rom_count=len(rom),
                   control_stop=left["stop"], rom_stop=right["stop"])
        both.append(row)
        counts[first] += 1
    if counts[None] != official_score["token_exact_sequences"]:
        raise ValueError(f"Token sequence agreement could not be reproduced for {dataset}")
    quantile_values = [row["first"] for row in both if row["first"] is not None]
    return dict(exact_sequences=counts[None], examples=len(both),
                quantile_order=["p05", "p50", "p95", "p99"], first_divergence_quantiles=quantiles(quantile_values),
                first_divergence_counts={str(k): v for k, v in counts.items() if k is not None},
                control_length_quantiles=quantiles([row["control_count"] for row in both]),
                rom_length_quantiles=quantiles([row["rom_count"] for row in both]),
                length_delta_quantiles=quantiles([row["rom_count"] - row["control_count"] for row in both]),
                examples_detail=both)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dflash", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    check, tasks, source = read_preflight(PREFLIGHT)
    plan = batches(tasks)
    merged = {}
    candidate_scores = {}
    for label, path in (("DFlash", args.dflash), ("Native", args.native)):
        official_score, paired, outputs = scores_and_predictions(path, plan, check["protocol"])
        candidate_scores[label] = {
            (dataset, row["id"]): row["rom"] for dataset, rows in official_score["per_example"].items()
            for row in rows}
        merged[label] = dict(score=paired, output_comparison={
            dataset: summarize(dataset, rows, outputs, official_score["scores"][dataset])
            for dataset, rows in tasks.items()})
    hashes = {v["score"]["source_generation"]["rom"]["predictions_sha256"] for v in merged.values()}
    if len(hashes) != 1:
        raise ValueError("The historical controls did not both compare exactly the same frozen ROM outputs")
    first_scores, second_scores = candidate_scores["DFlash"], candidate_scores["Native"]
    if first_scores.keys() != second_scores.keys():
        raise ValueError("The two official rescoring steps did not score the same Q6 IDs")
    candidate_flips = [dict(dataset=k[0], id=k[1], dflash_scoring_status=first_scores[k],
                            native_scoring_status=second_scores[k])
                       for k in first_scores if first_scores[k] != second_scores[k]]
    out = Path(os.environ["ROM_NEXT_RUN"])
    scope = ("Full official GSM8K and HumanEval paired historic regressions, evaluated on the frozen greedy "
             "BF16 target, templates, natural EOS and 1,024-token maximum. Accuracy and token identity measure "
             "different outcomes. Divergence positions are zero-based on the generated continuation.")
    save_json(out / "historical_sequence_audit.json", dict(pairs=merged, quality_preflight_sha256=source,
              identical_candidate_prediction_sha256=next(iter(hashes)),
              candidate_rescoring_disagreements=candidate_flips, scope=scope))
    lines = ["# Full historical SGLang quality and output audit", "", scope, "",
             "| Control | Task | ROM / control passes | Paired gain / loss | ROM − control pp | Familywise one-sided 95% lower pp | Exact output | First divergence P50 | Length P50 ROM / control |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, result in merged.items():
        for quality in result["score"]["comparisons"]:
            name = quality["dataset"]
            seq = result["output_comparison"][name]
            quantile = seq["first_divergence_quantiles"]
            median_first = f"{quantile[1]:g}" if quantile is not None else "NA"
            lines.append(f"| {label} | {name} | {quality['candidate_passed']} / {quality['control_passed']} of "
                         f"{quality['examples']} | {quality['paired_gains']} / {quality['paired_losses']} | "
                         f"{100 * quality['difference']:+.2f} | "
                         f"{100 * quality['familywise_one_sided95_lower']:+.2f} | {seq['exact_sequences']} | "
                         f"{median_first} | {seq['rom_length_quantiles'][1]:g} / {seq['control_length_quantiles'][1]:g} |")
    lines.extend(["", f"The identical Q6 predictions acquired {len(candidate_flips)} different per-example status "
                  "labels between the two official scoring jobs. The JSON lists any differences.", "",
                  "The target labels are the original dataset numeric answers and sandboxed tests. Per-problem "
                  "prefix hashes, EOS/cap counters, outcome flips and ranges are retained in the generated JSON and score manifests."])
    (out / "historical_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

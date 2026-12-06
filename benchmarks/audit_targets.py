"""Audit ROM-Spec targets against paired reports and sealed downstream predictions."""

import argparse
import csv
import json
from pathlib import Path

from benchmarks.paired_rom import ROOT, file_digest, save_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_record(folder, filename, model):
    path = folder / filename
    if not path.exists():
        return []
    report = read(path)
    if not report["complete"]:
        return []
    manifest = read(folder / "manifest.json")
    for arm, digest in report["predictions_sha256"].items():
        arm_entry = manifest["arms"][arm]
        if not arm_entry["complete"] or arm_entry["predictions_sha256"] != digest:
            raise ValueError(f"Manifest does not seal {model} {arm}")
        if file_digest(folder / f"predictions.{arm}.jsonl") != digest:
            raise ValueError(f"Prediction digest differs for {model} {arm}")
    result = []
    for name, score in report["scores"].items():
        if score.get("scope") != "full":
            raise ValueError(f"Expected complete {name} for {model}")
        target = score["methods"]["target"]
        rom = score["methods"].get("rom")
        outcomes = report["per_example"][name]
        delta = None
        gained = lost = None
        if rom is not None:
            lost = sum(row["target"] == "passed" and row["rom"] != "passed" for row in outcomes)
            gained = sum(row["rom"] == "passed" and row["target"] != "passed" for row in outcomes)
            assert gained - lost == rom["passed"] - target["passed"]
            delta = (gained-lost) * 100 / score["examples"]
        result.append(dict(
            model=model, dataset=name, n=score["examples"], batch=report["protocol"]["batch_size"],
            target_passed=target["passed"], rom_passed=None if rom is None else rom["passed"],
            quality_delta_percentage_points=delta, gained=gained, lost=lost,
            aggregate_score_parity=None if delta is None else delta == 0,
            non_degradation=None if delta is None else delta >= 0,
            exact_sequences=score["token_exact_sequences"], source=str(path.relative_to(ROOT)),
        ))
    return result


def timing_rows(stage, policy):
    for item in policy["models"]:
        for batch in (1, 4):
            path = stage / f"paired-{item['key']}-b{batch}.json"
            if not path.exists():
                continue
            report = read(path)
            if not report["complete"]:
                continue
            if report["rom_settings"]["sha256"] != item["rom_sha256"]:
                raise ValueError(f"Draft checkpoint differs in {path.name}")
            for row in report["metrics"]:
                if row["dataset_or_suite"] == "gsm8k_humaneval":
                    continue
                work = row["counters"]["rom"]
                matched = work["matched_draft"] / (batch * work["verify_calls"])
                emitted = work["committed_by_verification"] / (batch * work["verify_calls"])
                draft = row["profile"]["draft_plus_head_per_rollout_ratio"]["median"]
                threshold = 1.85 if batch == 1 else 1.40
                yield dict(
                    model=Path(item["model"]).name, dataset=row["dataset_or_suite"], batch=batch,
                    median=row["speedup"]["median"], q1=row["speedup"]["q1"], q3=row["speedup"]["q3"],
                    speed_target=threshold, speed_met=row["speedup"]["median"] >= threshold,
                    matches_per_verify_per_row=matched, committed_per_verify_per_row=emitted,
                    matches_per_batched_verify=matched * batch,
                    committed_per_batched_verify=emitted * batch,
                    match_target=3.2, match_met=matched >= 3.2,
                    draft_head_fraction=draft, draft_cost_met=draft < 0.12,
                    exact_sequences=row["exact_sequences"], sequences=row["sequences"],
                    source=str(path.relative_to(ROOT)),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "runtime/predeclared/policy.json")
    args = parser.parse_args()
    policy = read(args.plan)
    stage = Path(policy["result_dir"])
    output = ROOT / "results/paper_artifacts"
    quality = []
    missing = []
    for item in policy["models"]:
        if not item["quality"]:
            continue
        name = Path(item["model"]).name
        folder = stage / f"quality-{item['key']}"
        both = score_record(folder, "scores.json", name)
        if not both:
            missing.append(name)
        quality.extend(both or score_record(folder, "scores.target.json", name))
    timing = list(timing_rows(stage, policy))
    cert = read(output / "certificate_summary.json")
    complete = len(timing) == 18 and not missing
    meets_all = complete and all(
        row["speed_met"] and row["match_met"] and row["draft_cost_met"] for row in timing
    ) and all(row["aggregate_score_parity"] for row in quality)
    save_json(output / "target_audit.json", {
        "frozen_evaluation_complete": complete,
        "frozen_evaluation_meets_numeric_targets": meets_all,
        "policy_sha256": file_digest(args.plan),
        "missing_paired_quality_models": missing,
        "quality": quality,
        "timing": timing,
        "certificate": cert,
    })
    for name, rows in (("target_audit_timing", timing), ("target_audit_quality", quality)):
        if not rows:
            continue
        path = output / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(timing)} timing conditions, {len(quality)} full-quality rows from available sealed arms")
    print(f"Full matched quality pending for {len(missing)} models. Numeric targets met: {meets_all}")


if __name__ == "__main__":
    main()

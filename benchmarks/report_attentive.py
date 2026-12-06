"""Compare like-for-like scaled closure jobs without touching the frozen study."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import save_json


FOLDER = Path("results/optional-attentive")
NAMES = ("scaled", "cosine", "attentive")
PROTOCOL = (
    "model", "dtype", "torch_version", "transformers_version", "gpu", "device", "attention_backend",
    "budget", "k", "tree", "compile_drafter", "repeats", "warmup", "batch_sizes", "sources",
    "prompt_protocol", "generation_protocol", "verifier_sha256",
)
SETTINGS = ("dtype", "k", "tree", "adaptive", "rank", "rom_source_sha256", "basis_mode", "dynamics",
            "shortlist_requested_size", "shortlist_source", "gate_kind")


def pair_id(row):
    return (
        row["suite"], row["dataset"], row["batch_size"], row["batch_index"], row["turn"],
        tuple(row["prompt_ids"]), row["repeat"], tuple(row["order"]),
    )


def read_reports(baseline, output):
    paths = {
        "scaled": baseline, "cosine": output / "paired-cosine.json", "attentive": output / "paired-attentive.json"
    }
    reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
    for name, raw in reports.items():
        if not raw["complete"] or set(raw["batch_sizes"]) != {1, 4}:
            raise ValueError(f"{name} report has no complete B1/B4 pairs")
    for tag in ("cosine", "attentive"):
        match_protocol(reports["scaled"], reports[tag], tag)
    return paths, reports


def match_protocol(reference, variant, name):
    if any(reference.get(key) != variant.get(key) for key in PROTOCOL):
        raise ValueError(f"{name} does not match the scaled benchmark execution protocol")
    left, right = reference["rom_settings"], variant["rom_settings"]
    if any(left.get(key) != right.get(key) for key in SETTINGS):
        raise ValueError(f"{name} does not match scaled ROM benchmark settings")
    reference_pairs = sorted(map(pair_id, reference["pairs"]))
    current_pairs = sorted(map(pair_id, variant["pairs"]))
    if reference_pairs != current_pairs:
        raise ValueError(f"{name} benchmark did not reuse the scaled prompts and paired repeats")


def summarize(report, arm, size, domain):
    rows = [
        row for row in report["pairs"] if row["batch_size"] == size
        and (domain == "combined" or row["dataset"] == domain)
    ]
    if not rows:
        raise ValueError(f"no raw rows for {arm}/{size}/{domain}")
    total_tokens = sum(row["generated_tokens"] for row in rows)
    seconds_target = sum(row["target"]["wall_seconds"] for row in rows)
    seconds_rom = sum(row["rom"]["wall_seconds"] for row in rows)
    target_verify = sum(row["target"]["verify_calls"] for row in rows)
    rom_verify = sum(row["rom"]["verify_calls"] for row in rows)
    matches = sum(row["rom"]["matched_draft"] for row in rows)
    phases = [
        item["profile"]["draft_plus_head_per_rollout_ratio"]["median"]
        for item in report["metrics"]
        if item["batch_size"] == size and (domain == "combined" or item["dataset_or_suite"] == domain)
        and item.get("profile") and item["profile"].get("draft_plus_head_per_rollout_ratio")
        and item["profile"]["draft_plus_head_per_rollout_ratio"].get("median") is not None
    ]
    return {
        "variant": arm, "dataset": domain, "batch_size": size, "pairs": len(rows),
        "sequences": sum(row["sequences"] for row in rows),
        "exact_sequences": sum(row["exact_sequences"] for row in rows),
        "generated_tokens": total_tokens, "exact_tokens": sum(row["exact_tokens"] for row in rows),
        "target_seconds": seconds_target, "rom_seconds": seconds_rom,
        "target_tokens_per_second": total_tokens / seconds_target,
        "rom_tokens_per_second": total_tokens / seconds_rom,
        "paired_speedup_median": median(row["target"]["wall_seconds"] / row["rom"]["wall_seconds"] for row in rows),
        "target_verify_calls": target_verify, "rom_verify_calls": rom_verify, "matched_drafts": matches,
        "matched_drafts_per_verify": matches / rom_verify if rom_verify else None,
        "draft_plus_head_median_profile_ratio": median(phases) if phases else None,
        "peak_rom_bytes": max(row["rom"]["peak_vram_bytes"] for row in rows),
    }


def diagnosis(training, rows, paths):
    lines = [
        "# Optional scaled attentive closure",
        "",
        f"The learned kernel used {training['latent_rows']:,} compressed fit rows. The frozen ROM state "
        "matched the scaled checkpoint bitwise. Training kept each 48-slot bank fixed across four "
        "teacher-forced steps and excluded future and cross-sequence transitions.",
        "",
        "| Fit-only monitor | Objective | Step 1 head top-1 | Step 4 head top-1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    monitor = training["fit_only_diagnostics"]
    for name, result in monitor.items():
        first, last = result["by_horizon"][0], result["by_horizon"][-1]
        lines.append(
            f"| {name.replace('_', ' ')} | {result['weighted_objective']:.3f} | "
            f"{first['shortlist_correct']}/{first['rows']} | {last['shortlist_correct']}/{last['rows']} |"
        )
    lines.extend((
        "",
        "The monitor uses fit sequences withheld from the kernel optimizer. Its head scores use recorded "
        "next inputs at each step. The paired benchmark below measures free draft generation with target verification.",
        "",
        "| Batch | Closure | Exact sequences | Exact tokens | Median paired speedup | ROM tok/s | Draft matches/verify |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ))
    overall = [row for row in rows if row["dataset"] == "combined"]
    for row in overall:
        lines.append(
            f"| {row['batch_size']} | {row['variant']} | {row['exact_sequences']}/{row['sequences']} | "
            f"{row['exact_tokens']}/{row['generated_tokens']} | {row['paired_speedup_median']:.3f}× | "
            f"{row['rom_tokens_per_second']:.2f} | {row['matched_drafts_per_verify']:.3f} |"
        )
    lines.append("")
    for size in (1, 4):
        plain = next(row for row in overall if row["variant"] == "scaled" and row["batch_size"] == size)
        attention = next(row for row in overall if row["variant"] == "attentive" and row["batch_size"] == size)
        cosine = next(row for row in overall if row["variant"] == "cosine" and row["batch_size"] == size)
        lines.append(
            f"At B{size}, scaled, cosine, and attentive used {plain['rom_verify_calls']}, "
            f"{cosine['rom_verify_calls']}, and {attention['rom_verify_calls']} verification calls. "
            f"The attentive arm's paired speedup changed by "
            f"{attention['paired_speedup_median'] - plain['paired_speedup_median']:+.3f}× from scaled, "
            f"with a draft-match change of {attention['matched_drafts_per_verify'] - plain['matched_drafts_per_verify']:+.3f} per verification."
        )
        if attention["exact_sequences"] < attention["sequences"]:
            lines.append(f"The B{size} attentive arm has native greedy differences in its raw report.")
    lines.extend(("", "Raw paired data", ""))
    for key in NAMES:
        lines.append(f"- {key} at `{paths[key]}`")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=FOLDER)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        paths, reports = read_reports(args.baseline, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    if args.check_only:
        return

    training = json.loads((args.output / "train.json").read_text())
    rows = [
        summarize(reports[tag], tag, size, domain)
        for size in (1, 4) for tag in NAMES for domain in ("combined", "gsm8k", "humaneval")
    ]
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.output / "comparison.json", {
        "raw_reports": {name: str(path) for name, path in paths.items()},
        "archive_frozen_state_bitwise_verified": training["frozen_state_bitwise_verified"],
        "metrics": rows, "first_mismatches": {name: report["first_mismatches"] for name, report in reports.items()},
        "fit_only_diagnostics": training["fit_only_diagnostics"],
    })
    (args.output / "DIAGNOSIS.md").write_text(diagnosis(training, rows, paths))
    print(args.output / "DIAGNOSIS.md")


if __name__ == "__main__":
    main()

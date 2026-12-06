"""Prompt-paired comparisons across the actual Phase III training seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.paired_rom import file_digest, save_json


CONTEXTUAL = ("A3", "A4", "A5", "A5-FT", "B3")
PAIRS = (
    ("A0-FT", "A0"), ("A2", "A0"), ("A3", "A2"), ("A4", "A2"),
    ("A5", "A2"), ("A5-FT", "A2-FT"), ("B3", "B3-A2"),
    ("B3", "A2-FT"), ("A5-FT", "A0"), ("B3", "A0"),
    ("B6", "A5-FT"), ("B7", "A5-FT"), ("B3", "B3-shuffle"),
    ("A5-FT", "A5-FT-shuffle"), ("B3", "B3-no-layers"), ("B3", "B3-no-history"),
    ("B3", "A0-FT"), ("A5-FT", "A0-FT"), ("A5", "A0-FT"),
)


def read_run(root):
    summary = json.loads((root / "summary.json").read_text())
    by_arm = {}
    labels = {}
    p = root / "paired_rows.jsonl"
    with p.open() as stream:
        for line in stream:
            rec = json.loads(line)
            key = (rec["prompt_id"], rec["offset"])
            tag = (rec["domain"], rec["position"], rec["target_labels"], rec["available"])
            if key in labels and labels[key] != tag:
                raise ValueError(f"Paired arms used different target rows at {key}")
            labels[key] = tag
            entries = by_arm.setdefault(rec["arm"], {})
            if key in entries:
                raise ValueError(f"Duplicate mechanism row at {key}")
            prefix = sum(rec["chain_match"])
            entries[key] = (prefix, rec["q6_accepted"], prefix >= 2, prefix >= 4, prefix >= 8)
    if any(values.keys() != labels.keys() for values in by_arm.values()):
        raise ValueError("An arm is missing a matched prompt/offset")
    return by_arm, labels, summary, dict(path=str(root), rows_sha256=file_digest(p),
                                        summary_sha256=file_digest(root / "summary.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", nargs="+", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--draws", default=4000, type=int)
    args = cli.parse_args()
    runs = [read_run(path) for path in args.runs]
    evaluations, labels, summaries, receipts = zip(*runs)
    keys = labels[0]
    if any(s != keys for s in labels[1:]) or any(a.keys() != evaluations[0].keys() for a in evaluations[1:]):
        raise ValueError("Across-seed estimates need the same true labels and selected arms")
    if len({s["fit"]["bank_sha256"] for s in summaries}) != 1:
        raise ValueError("The repeats did not use the same sealed feature archive")
    prompts = sorted({k[0] for k in keys})
    offsets = sorted({k[1] for k in keys})
    seeds = [int(s["fit"]["seed"]) for s in summaries]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seeds")
    rng = np.random.default_rng(55209)
    resample_seeds = rng.integers(0, len(seeds), (args.draws, len(seeds)))
    resample_prompts = rng.integers(0, len(prompts), (args.draws, len(prompts)))
    measures = ("prefix", "accepted", "survival_2", "survival_4", "survival_8")
    shaped = {
        arm: np.array([[[seed[arm][prompt, off] for off in offsets] for prompt in prompts]
                       for seed in evaluations], dtype=float)
        for arm in evaluations[0]
    }
    arm_report = {}
    for arm, scores in shaped.items():
        by_seed = scores.mean(axis=(1, 2))
        data = summaries[0]["models"][arm]
        arm_report[arm] = dict(
            **dict(zip(measures, scores.mean(axis=(0, 1, 2)).tolist())),
            by_seed=[dict(seed=seed, **dict(zip(measures, vals.tolist()))) for seed, vals in zip(seeds, by_seed)],
            params=data["trainable_params"], context_dim=data["context_dim"], history_rows=data["history_rows"],
            history_observation_scalars=data["history_observation_scalars"],
            history_token_ids=data["history_token_ids"], logical_fp32_bytes=data["logical_fp32_bytes"],
            median_eager_draft_ms_per_anchor=float(np.median(
                [s["models"][arm]["q6_eager_draft_ms_per_anchor"] for s in summaries])),
        )
    contrasts = {}
    for candidate, control in PAIRS:
        if candidate not in shaped or control not in shaped:
            continue
        d = shaped[candidate] - shaped[control]
        all_groups = [("all", d.mean(axis=2))]
        all_groups.extend((str(off), d[:, :, i]) for i, off in enumerate(offsets))
        points = {}
        for label, group in all_groups:
            # Sample full prompt clusters and whole fit seeds, paired for both arms.
            sampled = group[resample_seeds[:, :, None], resample_prompts[:, None, :], :].mean(axis=(1, 2))
            limits = np.quantile(sampled, (.025, .975), axis=0).T
            points[label] = {metric: dict(delta=float(group[:, :, i].mean()), interval=limits[i].tolist())
                             for i, metric in enumerate(measures)}
        contrasts[f"{candidate} - {control}"] = points
    candidates = [a for a in CONTEXTUAL if a in arm_report]
    selected = max(candidates, key=lambda a: (arm_report[a]["accepted"], arm_report[a]["prefix"])) if candidates else None
    selected_seed = None
    if selected:
        center = arm_report[selected]
        selected_seed = min(center["by_seed"],
                            key=lambda r: (abs(r["accepted"] - center["accepted"]),
                                           abs(r["prefix"] - center["prefix"]), r["seed"]))["seed"]
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "mechanism_summary.json",
              dict(arms=arm_report, paired=contrasts, candidate=selected, representative_seed=selected_seed,
                   paired_prompts=len(prompts), anchor_offsets=offsets, seeds=seeds, input_runs=receipts,
                   scope="Development screen. Continuation prefix and offline Q6 draft matches use the "
                         "same actual target winners. Intervals resample whole prompts and paired fit seeds."))
    columns = ("arm", "prefix", "accepted", "survival_2", "survival_4", "survival_8", "params",
               "context_dim", "history_rows", "history_observation_scalars", "logical_fp32_bytes",
               "median_eager_draft_ms_per_anchor")
    with (args.out / "mechanism.csv").open("w", newline="") as stream:
        export = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        export.writeheader()
        for label, details in arm_report.items():
            export.writerow(dict(arm=label, **details))
    print(json.dumps(dict(candidate=selected, representative_seed=selected_seed,
                          prompts=len(prompts), seeds=seeds, compared=len(contrasts))), flush=True)


if __name__ == "__main__":
    main()

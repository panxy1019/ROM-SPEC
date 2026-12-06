"""Pair trained students on the same sealed confirmation prefixes."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.qualify import sample_ci


COLUMNS = ["document_index", "trajectory_start", "offset", "student_A", "teacher_A"]


def read_arm(result, training, arm):
    report = json.loads(result.read_text())
    fit = json.loads(training.read_text())
    selected = fit["arms"][arm]
    recipe = fit["recipe"]
    if (report["checkpoint_sha256"] != selected["weights_sha256"]
            or report["model"] != fit["architecture"]
            or report["training_history"] != recipe["history"]
            or report["training_step"] != selected["best_step"]
            or selected["curves"][-1]["step"] != recipe["steps"]):
        raise ValueError(f"Unmatched checkpoint or unfinished training for {result}")
    return report, fit, selected


def verify_recipe(effect, left, right, candidate_arm, reference_arm):
    if left["architecture"] != right["architecture"]:
        raise ValueError("Paired arms have different architectures")
    if effect == "initialization":
        if left != right or (candidate_arm, reference_arm) != ("operator", "learned"):
            raise ValueError("Compare the operator and learned arms of the same fit")
    else:
        candidate_recipe, reference_recipe = dict(left["recipe"]), dict(right["recipe"])
        if (candidate_recipe.pop("latent_direction_weight") <= 0
                or reference_recipe.pop("latent_direction_weight") != 0
                or candidate_recipe != reference_recipe
                or candidate_arm != reference_arm
                or left["initial_weights"] != right["initial_weights"]
                or not left["initial_weights"].get(candidate_arm)
                or any(left[k] != right[k] for k in
                       ("train_prompts", "train_anchors", "eligible_training_positions"))):
            raise ValueError("Latent supervision requires identical warm weights, draws and budgets")


def teacher_first_token_gap(accepted_pairs):
    """Additive teacher-minus-student acceptance contributions per evaluated anchor."""
    outcomes = {
        (True, True): "both_first_correct",
        (False, True): "only_teacher_first_correct",
        (True, False): "only_student_first_correct",
        (False, False): "neither_first_correct",
    }
    by_outcome = {name: [0, 0] for name in outcomes.values()}
    for student, teacher in accepted_pairs:
        count_and_gap = by_outcome[outcomes[student > 0, teacher > 0]]
        count_and_gap[0] += 1
        count_and_gap[1] += teacher - student
    anchors = sum(count for count, _ in by_outcome.values())
    return {
        name: dict(anchors=count, teacher_minus_student_per_anchor=gap / anchors)
        for name, (count, gap) in by_outcome.items()
    }


def paired_scopes(candidate, reference, seed):
    for field in ("shared_trajectory_receipt", "teacher_trajectory_sha256", "parent_documents"):
        if not candidate.get(field) or candidate[field] != reference[field]:
            raise ValueError(f"Incompatible confirmation evidence: {field}")
    rows = []
    for report in (candidate, reference):
        if report["record_columns"] != COLUMNS:
            raise ValueError("Unknown confirmation record layout")
        indexed = {(parent, trajectory, offset): (student, teacher)
                   for parent, trajectory, offset, student, teacher in report["records"]}
        if len(indexed) != len(report["records"]):
            raise ValueError("Duplicate confirmation prefix")
        rows.append(indexed)
    left, right = rows
    if not left or left.keys() != right.keys() or any(left[k][1] != right[k][1] for k in left):
        raise ValueError("Both runs must contain the same prefixes and teacher acceptances")

    groups = defaultdict(list)
    for (parent, trajectory, offset), (student, teacher) in sorted(left.items()):
        comparison = (parent, trajectory, student, right[parent, trajectory, offset][0], teacher)
        groups["all"].append(comparison)
        groups["early_128" if offset < 128 else "late_128"].append(comparison)
        if offset >= 512:
            groups["late_512"].append(comparison)
        if offset in (512, 1024):
            groups[f"offset_{offset}"].append(comparison)

    summaries = {}
    for scope, records in groups.items():
        by_parent = defaultdict(lambda: [0, 0])
        for parent, _, a, b, _ in records:
            by_parent[parent][0] += a - b
            by_parent[parent][1] += 1
        n = len(records)
        summaries[scope] = dict(
            anchors=n, trajectories=len({r[1] for r in records}), source_documents=len(by_parent),
            candidate_A=sum(r[2] for r in records) / n,
            reference_A=sum(r[3] for r in records) / n,
            teacher_A=sum(r[4] for r in records) / n,
            prefix_survival={
                name: [sum(r[column] >= depth for r in records) / n for depth in range(1, 8)]
                for name, column in (("candidate", 2), ("reference", 3), ("teacher", 4))
            },
            teacher_gap_by_first_token={
                name: teacher_first_token_gap((r[column], r[4]) for r in records)
                for name, column in (("candidate", 2), ("reference", 3))
            },
            paired_mean_difference=sample_ci(by_parent, seed),
        )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effect", choices=("initialization", "latent-direction"), required=True)
    parser.add_argument("--candidate", nargs=3, required=True, metavar=("RESULT", "TRAINING", "ARM"))
    parser.add_argument("--reference", nargs=3, required=True, metavar=("RESULT", "TRAINING", "ARM"))
    parser.add_argument("--seed", type=int, default=70853)
    args = parser.parse_args()
    arms = []
    for result, training, arm in (args.candidate, args.reference):
        arms.append(read_arm(Path(result), Path(training), arm))
    (candidate, left, selected_left), (reference, right, selected_right) = arms
    verify_recipe(args.effect, left, right, args.candidate[2], args.reference[2])
    if selected_left["trainable_parameters"] != selected_right["trainable_parameters"]:
        raise ValueError("Mismatched trainable parameter count")
    scopes = paired_scopes(candidate, reference, args.seed)
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "paired_acceptance.json", dict(
        effect=args.effect, scopes=scopes, bootstrap_unit="source document",
        bootstrap_seed=args.seed, trainable_parameters=selected_left["trainable_parameters"],
        completed_training_updates=left["recipe"]["steps"],
        candidate=dict(arm=args.candidate[2], step=selected_left["best_step"],
                       receipt_sha256=file_digest(Path(args.candidate[0]))),
        reference=dict(arm=args.reference[2], step=selected_right["best_step"],
                       receipt_sha256=file_digest(Path(args.reference[0]))),
    ))
    print(scopes, flush=True)


if __name__ == "__main__":
    main()

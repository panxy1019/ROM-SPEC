"""Pair equal-budget EAGLE continuations on the frozen confirmation paths."""

from collections import defaultdict
import os
from pathlib import Path

from benchmarks.paired_rom import save_json
from phase5.compare_acceptance import paired_scopes, read_arm
from phase5.evidence_bundle import read
from phase5.scaling_evidence import ARMS, BASE, EXTENSION, INITIAL, VOLUMES, check_cohort, matched_fit


CONFIRM = "P5-R4-confirm-shared-index-001"
SEED = 70853


def confirmation(cohort):
    shared = cohort["evidence"]["dspark"]
    eagle = cohort["evidence"]["eagle"]
    eligible = {key: entry for key, entry in cohort["requests"].items()
                if entry["split"] == "confirm" and "eagle" in entry}
    if len(eligible) != 512:
        raise ValueError("Expected the sealed 512-request EAGLE confirmation cohort")
    parents = {entry["document"] for entry in eligible.values()}
    anchors = sum(entry["eagle"]["anchors"] for entry in eligible.values())
    return eligible, parents, anchors, shared["manifest_sha256"], eagle["files"]["confirm-eagle-teacher.pt"]


def check_observation(observed, expected):
    eligible, parents, anchors, shared, teacher = expected
    if (observed["shared_trajectory_receipt"] != shared or observed["teacher_trajectory_sha256"] != teacher
            or set(observed["parent_documents"]) != parents or len(observed["records"]) != anchors
            or observed["scopes"]["all"]["prompts"] != len(eligible)):
        raise ValueError("A continuation was evaluated on different confirmation prefixes")


def by_domain(candidate, reference, parent_domains):
    roster = candidate["parent_documents"]
    indexes = defaultdict(set)
    for i, name in enumerate(roster):
        indexes[parent_domains[name]].add(i)
    result = {}
    for domain, parent_ids in sorted(indexes.items()):
        left, right = (dict(report, records=[row for row in report["records"] if row[0] in parent_ids])
                       for report in (candidate, reference))
        result[domain] = paired_scopes(left, right, SEED)
    return result


def main():
    definition, confirm_receipt = read(CONFIRM, "shared_data_index.json")
    cohort, = definition["cohorts"]
    expected = confirmation(cohort)
    eligible, parents, anchors, _, _ = expected
    parent_domains = {row["document"]: row["domain"] for row in eligible.values()}
    if any(parent_domains[row["document"]] != row["domain"] for row in eligible.values()):
        raise ValueError("A confirmation document cannot belong to multiple task strata")
    initial, _ = read(INITIAL, "student_fit.json")
    fits, observations, receipts, training_requests = {}, {}, {}, {}
    for volume, index_run in zip(VOLUMES, (BASE, EXTENSION), strict=True):
        training, index_receipt = read(index_run, "shared_data_index.json")
        fit_run = f"P5-R6-eagle-fit-{volume}-001"
        fit, fit_receipt = read(fit_run, "student_fit.json")
        included = check_cohort(fit, training, index_receipt)
        training_requests[volume] = included
        train_rows = [row for part in training["cohorts"] for key, row in part["requests"].items()
                      if key in included]
        train_parents = {row["document"] for row in train_rows}
        mix = defaultdict(lambda: dict(requests=0, anchors=0))
        for row in train_rows:
            cell = mix[row["domain"]]
            cell["requests"] += 1
            cell["anchors"] += row["eagle"]["anchors"]
        if parents.intersection(train_parents):
            raise ValueError("Training and confirmation share source documents")
        fits[volume] = fit
        receipts[volume] = dict(fit=fit_receipt, eligible_training_mix_by_domain=dict(mix), arms={})
        for arm in ARMS:
            run = f"P5-R6-eagle-confirm-{volume}-{arm}-001"
            _, receipt = read(run, "confirm_acceptance.json")
            observed, _, selected = read_arm(Path(receipt["path"]), Path(fit_receipt["path"]), arm)
            check_observation(observed, expected)
            observations[volume, arm] = observed
            receipts[volume]["arms"][arm] = dict(replay=receipt, selected_step=selected["best_step"],
                                                weight_sha256=selected["weights_sha256"])
    if not training_requests["d20"] < training_requests["d50"]:
        raise ValueError("The measured D50 checkpoints need the exact D20 training subset")
    matched_fit(fits, initial)
    predeclared = {
        "more_data_operator": (("d50", "operator"), ("d20", "operator")),
        "more_data_learned": (("d50", "learned"), ("d20", "learned")),
        "pod_initialization_d20": (("d20", "operator"), ("d20", "learned")),
        "pod_initialization_d50": (("d50", "operator"), ("d50", "learned")),
    }
    contrasts = {}
    for name, (left, right) in predeclared.items():
        scopes = paired_scopes(observations[left], observations[right], SEED)
        contrasts[name] = dict(candidate=left, reference=right, scopes=scopes,
                               exploratory_by_domain=by_domain(observations[left], observations[right], parent_domains))
        late = scopes["late_512"]
        print(name, "late anchors", late["anchors"], "A", late["candidate_A"], "vs", late["reference_A"],
              "paired difference", late["paired_mean_difference"], flush=True)
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "scaling_acceptance.json",
              dict(confirmation=confirm_receipt, receipts=receipts, prompts=512, anchors=anchors,
                   source_documents=len(parents), bootstrap_unit="source document", bootstrap_seed=SEED,
                   contrasts=contrasts,
                   data_scope="The fitted extension adds sources and changes the eligible domain mix. "
                              "Sampling, warm weights and optimizer budget remain paired."))


if __name__ == "__main__":
    main()

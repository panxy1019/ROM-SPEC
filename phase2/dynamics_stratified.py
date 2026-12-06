"""Warm POD-ROM exposure test using repeated archived greedy windows at fixed offsets."""

import argparse
import json
import os
import random
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.collect import corpus
from benchmarks.next_development_split import CODE, MATH, rows, text_form
from benchmarks.scale_data import make_examples
from benchmarks.next_output_metric import PANEL
from benchmarks.paired_rom import file_digest, save_json, sha256
from benchmarks import next_full_representations as phase1

from .dynamics import build_receipt, evaluate_legacy, report, run_arm, write_log
from .dynamics_data import bank, frozen_development, frozen_fits, shared_frozen, tensor_sha
from .dynamics_eval import frozen_head, paired, write_parquet

WARM_RUN = Path("results/raw/P2-M1-joint-followup-001")
FIT_SEED = 98171
REPEAT_SEED = 810213
TARGET_REPEATS_PER_STRATUM = 8192
OFFSETS = (0, 12)


def verify_no_eval_prompts():
    # Verify the Phase I split exclusion and the original source inputs. The
    # rerun selects only from the already frozen and disjoint training bank.
    panel = json.loads(PANEL.read_text())
    selected = panel["selected"]
    if sha256(json.dumps(selected, sort_keys=True).encode()) != panel["selection_sha256"]:
        raise ValueError("The frozen selection digest changed")
    for path, digest in panel["source_sha256"].items():
        if file_digest(path) != digest:
            raise ValueError(f"The development source file changed: {path}")
    math = list(enumerate(rows(MATH)))
    random.Random(7921).shuffle(math)
    fit_ids = {f"gsm8k/train/{i}" for i, r in math[:2640]}
    fit_text = {text_form(r["question"]) for i, r in math[:2640]}
    code = [r for r in rows(CODE) if 601 <= r["task_id"] <= 974]
    fit_ids.update(f"mbpp/{r['task_id']}" for r in code)
    fit_text.update(text_form(r["text"]) for r in code)
    training_meta = phase1.BASE.with_suffix(".json")
    original_bank = json.loads(training_meta.read_text())
    original_sources = corpus()
    if len(original_bank) != len(original_sources) or any(
        record["key"] != source[0] or record["split"] != source[3]
        for record, source in zip(original_bank, original_sources, strict=True)
    ):
        raise ValueError("Original training ID metadata differs from the collector")
    expanded = make_examples()
    if len(expanded) != 4800:
        raise ValueError("The expanded collector source differs from the replay's 4,800 trajectories")
    fit_text.update(text_form(r[1]) for r in expanded)
    for path in map(Path, panel["source_sha256"]):
        if path.name == "calibration.jsonl":
            fit_text.update(text_form(r["prompt"]) for r in rows(path))
    by_id = sum(r["id"] in fit_ids for r in selected)
    by_text = sum(text_form(r["prompt"]) in fit_text for r in selected)
    if by_id or by_text:
        raise ValueError("The frozen developmental prompts overlap with the training selection")
    return dict(
        matched_development_ids=by_id, matched_normalized_prompts=by_text,
        source_panel_sha256=file_digest(PANEL), original_training_metadata_sha256=file_digest(training_meta),
    )


def trajectory_offsets(trajectory):
    seq = trajectory.cpu()
    indices = torch.arange(len(seq))
    boundary = torch.ones_like(seq, dtype=torch.bool)
    boundary[1:] = seq[1:].ne(seq[:-1])
    return indices - torch.where(boundary, indices, 0).cummax(0).values


def greedy_windows(starts, tokens, labels, offsets):
    rows = starts[:, None] + torch.arange(1, 5)
    on_path = tokens[rows].eq(labels[rows - 1]).all(dim=1)
    return tuple(on_path & offsets[starts].eq(a) for a in OFFSETS)


def replay_at_offsets(draw_data, ledger, per_stratum):
    selected = draw_data["selected"].cpu()
    uniform = draw_data["draws"].cpu().flatten()
    n_unique = len(selected)
    initial, tail = uniform.split((n_unique, len(uniform) - n_unique))
    if not torch.equal(initial, selected) or len(selected.unique()) != n_unique:
        raise ValueError("The first pass must contain all selected starts exactly once")
    if not torch.isin(tail, selected).all() or len(tail) < 2 * per_stratum:
        raise ValueError("The matched repeat budget is invalid")
    seq, tokens, labels = (ledger[k].cpu() for k in ("seq", "token", "greedy"))
    offsets = trajectory_offsets(seq)
    strata = [selected[in_stratum] for in_stratum in greedy_windows(selected, tokens, labels, offsets)]
    if any(not len(v) for v in strata):
        raise ValueError("Each targeted offset needs some genuine greedy windows")
    rng = torch.Generator().manual_seed(REPEAT_SEED)
    replace = torch.randperm(len(tail), generator=rng)[:2 * per_stratum].reshape(2, per_stratum)
    stratified = uniform.clone()
    changed = []
    for slots, pool in zip(replace, strata, strict=True):
        targets = pool[torch.randint(len(pool), (len(slots),), generator=rng)]
        stratified[n_unique + slots] = targets
        changed.append(int(targets.ne(tail[slots]).sum()))
    metrics = {}
    for name, start in (("selected", selected), ("uniform", uniform), ("stratified", stratified)):
        strata_hits = greedy_windows(start, tokens, labels, offsets)
        metrics[name] = dict(
            exposures=len(start), total_unique=int(start.unique().numel()),
            exact_trajectory_offset={str(a): int(offsets[start].eq(a).sum()) for a in OFFSETS},
            actual_greedy_offset={str(a): int(v.sum()) for a, v in zip(OFFSETS, strata_hits, strict=True)},
            sha256=tensor_sha(start.reshape(draw_data["draws"].shape) if name != "selected" else start),
        )
    if metrics["stratified"]["total_unique"] != n_unique:
        raise ValueError("Targeted repeats altered the unique sample cohort")
    return stratified.reshape(draw_data["draws"].shape), dict(
        count_each=per_stratum, fixed_common_repeat_positions=len(tail) - 2 * per_stratum,
        replaced_repeat_positions=2 * per_stratum, meaningfully_changed_repeat_positions=sum(changed), counts=metrics,
    )


def verified_inputs(device):
    receipt = json.loads((WARM_RUN / "summary.json").read_text())
    if (WARM_RUN / "status").read_text().strip() != "passed":
        raise ValueError("The registered warm run is incomplete")
    s, ledger, legal, aud = bank(device, frozen_fits())
    pinned = receipt["sampling"][0]
    draw_path = WARM_RUN / f"sampled_starts-{FIT_SEED}.pt"
    if file_digest(draw_path) != pinned["sampled_starts_file_sha256"]:
        raise ValueError("The frozen warm draw file changed")
    draws = torch.load(draw_path, map_location="cpu", weights_only=True)
    if tensor_sha(draws["draws"]) != pinned["ordered_start_draws_sha256"]:
        raise ValueError("The frozen warm draw order changed")
    if draws["draws"].shape != (2048, 128) or len(draws["selected"]) != 131072:
        raise ValueError("The existing warm source must have the registered 2,048×128 draw budget")
    if not torch.isin(draws["selected"], legal.cpu()).all():
        raise ValueError("Source draws include illegal windows")
    targeted, counts = replay_at_offsets(draws, ledger, TARGET_REPEATS_PER_STRATUM)
    return s, ledger, aud, receipt, draws, targeted, counts


def fit_models(args, out, device, states, ledger, reference, selection, targeted, receipt):
    source = frozen_fits()
    anchors, stops, _ = frozen_development(device)
    embedding, ids = shared_frozen(device)
    head = frozen_head(ids)
    counts = ledger["greedy"].bincount(minlength=len(head.weight))
    labels = head.local[ledger["greedy"]]
    records, rows = evaluate_legacy(source, (FIT_SEED,), device, embedding, ids, head, anchors, stops, True, counts)
    external_controls = [
        r for r in reference["records"] if r["arm"] in ("M2L", "M2P", "H0P") and r["seed"] == FIT_SEED
    ]
    receipt["external_matched_controls"] = [
        dict(arm=r["arm"], seed=r["seed"], checkpoint_sha256=r["checkpoint_sha256"])
        for r in external_controls
    ]
    for label, draws in (("uniform", selection["draws"]), ("stratified", targeted)):
        stage = out / label
        stage.mkdir()
        fitted, positions = run_arm(
            args, stage, source, FIT_SEED, "M3P", states, ledger, selection["selected"].to(device), draws.to(device), labels,
            embedding, head, anchors, stops, counts,
        )
        name = "M3P_uniform" if label == "uniform" else "M3P_stratified"
        records.append({**fitted, "arm": name, "draw_order_sha256": tensor_sha(draws)})
        rows.extend({**p, "arm": name} for p in positions)
        write_log(out / "progress.jsonl", dict(event="result", arm=name, checkpoint_sha256=fitted["checkpoint_sha256"]))
    original = next(r for r in reference["records"] if r["arm"] == "M3P" and r["seed"] == FIT_SEED)
    actual_uniform = records[-2]
    receipt["uniform_reproduced_source_cutoff"] = all(
        actual_uniform["anchors"][str(at)]["O4"]["prefix_counts"] == original["anchors"][str(at)]["O4"]["prefix_counts"]
        for at in OFFSETS
    )
    comparisons = [(candidate, control) for candidate in ("M3P_stratified", "M3P_uniform")
                   for control in ("M0", "M2L", "M2P", "M3P_uniform") if candidate != control]
    results = paired(records + external_controls, anchors, comparisons, "O4")
    expected = ("M0", "M2L", "M2P")
    gate_rows = [r for r in results if r["arm"] == "M3P_stratified" and r["control"] in expected and r["anchor"] in OFFSETS]
    receipt["experimental_status"] = "interpretable" if receipt["uniform_reproduced_source_cutoff"] else "uniform_replay_difference"
    receipt["meets_offline_point_threshold"] = (
        receipt["uniform_reproduced_source_cutoff"] and len(gate_rows) == len(OFFSETS) * len(expected)
        and all(r["relative"] is not None and r["relative"] >= 0.10 for r in gate_rows)
    )
    parquet = out / "oracle_error_decomposition.parquet"
    write_parquet(parquet, rows)
    receipt["per_position_rows"] = len(rows)
    receipt["per_position_parquet_sha256"] = file_digest(parquet)
    report(out, receipt, records, results, "matched exposure test")
    save_json(out / "receipt.json", receipt)
    if not receipt["uniform_reproduced_source_cutoff"]:
        raise ValueError("The uniform warm control did not reproduce the matched source prefix vectors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.device = "cpu" if args.audit_only else "cuda:0"
    args.full_vocab = True
    env_out = os.environ.get("ROM_NEXT_RUN")
    if args.audit_only:
        if args.out is None:
            parser.error("The CPU audit requires --out")
        out = args.out.resolve()
    else:
        if args.out is not None or not env_out:
            parser.error("The registered GPU run uses reproduce/run.sh")
        out = Path(env_out).resolve()
    args.out = out
    raw = Path.cwd().resolve() / "results" / "raw"
    if not out.is_relative_to(raw) or out == raw:
        raise ValueError("The result directory must be in the Phase II raw results")
    if args.audit_only:
        out.mkdir(parents=True)
        (out / "status").write_text("running\n")
    elif (out / "status").read_text().strip() != "running":
        raise ValueError("The scheduler must supply a fresh running directory")
    begin = perf_counter()
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    s, ledger, audited, reference, selection, targeted, counts = verified_inputs(device)
    check = verify_no_eval_prompts()
    receipt = build_receipt(args, device)
    receipt.update(
        warm_source_summary_sha256=file_digest(WARM_RUN / "summary.json"),
        source_initialization_sha256=next(r["checkpoint_sha256"] for r in reference["records"] if r["arm"] == "M0"),
        bank=audited, no_eval_prompt_overlap=check, paired_sampling=counts,
        training_objective="Same M3P rollout-weighted objective in both arms",
        fit_budget=dict(updates=2048, batch=128, distinct_starts=131072, exposures_per_arm=262144),
        targeted_replay_seconds=perf_counter() - begin,
    )
    if args.audit_only:
        save_json(out / "summary.json", receipt)
        (out / "status").write_text("passed\n")
    else:
        draw_file = out / "ordered_replay_starts.pt"
        torch.save(dict(selected=selection["selected"], uniform=selection["draws"], stratified=targeted), draw_file)
        receipt["paired_draws_file_sha256"] = file_digest(draw_file)
        save_json(out / "receipt.json", receipt)
        fit_models(args, out, device, s, ledger, reference, selection, targeted, receipt)
    print(counts, flush=True)


if __name__ == "__main__":
    main()

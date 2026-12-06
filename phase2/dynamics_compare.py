"""Compare cold and continued fits on the same archived prompts and compute the screen verdict."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.next_output_metric import PANEL, resampling
from benchmarks.paired_rom import file_digest, save_json

HISTORICAL = ("M0", "M0_no_ridge", "M0_output_metric", "M1")
CONTINUED = ("M2L", "M2W", "M2P", "H0P")
PRIMARY = (0, 12)
HISTORY = (1, 13)
STRANDS = (
    ("followup", "M3", "cold", "M3", "larger cold training budget"),
    ("followup", "M3W", "followup", "M3", "warm initialization with the same balanced objective"),
    ("followup", "M2W", "followup", "M2L", "balanced objective on fixed coordinates"),
    ("followup", "M3W", "followup", "M2W", "joint coordinates warm-started with balanced objective"),
    ("followup", "M3P", "followup", "M3W", "rollout-weighted objective for joint coordinates"),
    ("followup", "M2P", "followup", "M2W", "rollout-weighted objective on frozen coordinates"),
    ("followup", "M3P", "followup", "M2P", "joint versus fixed coordinates with rollout weighting"),
    ("followup", "M6P", "followup", "M3P", "matched folded free-head control versus joint coordinates"),
    ("followup", "H1P", "followup", "H0P", "previous versus current coordinates with the same mask"),
)


def read_run(path):
    if (path / "status").read_text().strip() != "passed":
        raise ValueError(f"The screening run is incomplete: {path}")
    summary = path / "summary.json"
    record = json.loads(summary.read_text())
    if file_digest(path / "oracle_error_decomposition.parquet") != record["per_position_parquet_sha256"]:
        raise ValueError(f"Per-position source hash mismatch: {path}")
    return record, file_digest(summary)


def fit_by_arm(source):
    fits = {}
    for r in source["records"]:
        if r["status"] != "passed":
            raise ValueError("This comparison requires a complete fitted matrix")
        if (r["arm"], r["seed"]) in fits:
            raise ValueError("Duplicate arm/seed in the screening matrix")
        fits[(r["arm"], r["seed"])] = r["anchors"]
    return fits


def prefix(fits, arm, anchor, seeds):
    return np.array([fits[(arm, s)][str(anchor)]["O4"]["prefix_counts"] for s in seeds], dtype=float)


def contrast(left, right, prompt_resampling):
    delta = left - right
    paired_samples = delta.mean(axis=0)[prompt_resampling].mean(axis=1)
    low, high = np.quantile(paired_samples, [0.025, 0.975])
    return dict(
        candidate=float(left.mean()), comparison=float(right.mean()), delta=float(delta.mean()),
        relative=float(delta.mean() / right.mean()) if right.mean() else None,
        ci95=[float(low), float(high)], fit_seed_delta=delta.mean(axis=1).tolist(),
    )


def measured(cold, followup, prompt_draws):
    both = {"cold": fit_by_arm(cold), "followup": fit_by_arm(followup)}
    traces = []
    for lr, lm, rr, rm, hypothesis in STRANDS:
        lseed = {s for a, s in both[lr] if a == lm}
        rseed = {s for a, s in both[rr] if a == rm}
        seeds = sorted(lseed & rseed)
        if not seeds:
            raise ValueError(f"No seeds available for {lm}/{rm}")
        for at in (0, 1, 12, 13):
            traces.append(dict(
                hypothesis=hypothesis, anchor=at, arm=f"{lr}:{lm}", control=f"{rr}:{rm}",
                seeds=seeds, **contrast(prefix(both[lr], lm, at, seeds), prefix(both[rr], rm, at, seeds), prompt_draws[at]),
            ))
    return traces, both


def gate(followup, prompt_draws):
    verdict = {}
    reference_names = HISTORICAL + CONTINUED
    arms = tuple(a for a in dict.fromkeys(a for a, seed in followup) if a not in reference_names)
    for arm in arms:
        scopes = {}
        seeds = sorted(s for a, s in followup if a == arm)
        for at in PRIMARY:
            refs = {name: prefix(followup, name, at, seeds) for name in reference_names}
            strongest = max(refs, key=lambda name: refs[name].mean())
            ours = prefix(followup, arm, at, seeds)
            scopes[str(at)] = dict(
                control=strongest, comparisons={
                    name: contrast(ours, values, prompt_draws[at]) for name, values in refs.items()
                },
            )
        hits = [item["comparisons"][item["control"]]["relative"] for item in scopes.values()]
        verdict[arm] = dict(
            seeds=seeds, anchors=scopes, meets_offline_point_threshold=all(v is not None and v >= .10 for v in hits),
        )
    return verdict


def cell(values):
    lo, hi = values["ci95"]
    relative = "NA" if values["relative"] is None else f"{values['relative']:+.1%}"
    return (f"{values['candidate']:.3f} | {values['comparison']:.3f} | {values['delta']:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}] | {relative}")


def document(traces, verdict, output):
    lines = [
        "# Joint representation and dynamics screening",
        "",
        "One-seed A40 development comparisons on the same 64 archived prompts. O4 means actual token feedback "
        "against the BF16 target trajectory through the first mismatch or EOS. The intervals resample complete prompts "
        "within task domain and condition on the shared fit seed.",
        "",
        "| Candidate | Anchor | Strongest comparison | Candidate prefix | Comparison prefix | Δ [95% CI] | Relative |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for arm, details in verdict.items():
        for at, scope in details["anchors"].items():
            control = scope["control"]
            lines.append(f"| {arm} | +{at} | {control} | {cell(scope['comparisons'][control])} |")
    qualified = [name for name, r in verdict.items() if r["meets_offline_point_threshold"]]
    verdict_text = (
        f"{', '.join(qualified)} reached the 10% offline point threshold at both +0 and +12."
        if qualified else "No candidate reached the 10% offline point threshold at both +0 and +12."
    )
    lines += [
        "", verdict_text,
        "Serving qualification also requires a matched target-verified acceptance comparison.",
        "",
        "| Contrast | Anchor | Candidate | Comparison | Candidate prefix | Comparison prefix | Δ [95% CI] | Relative |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in traces:
        if row["anchor"] in HISTORY and not row["arm"].endswith("H1P"):
            continue
        lines.append(f"| {row['hypothesis']} | +{row['anchor']} | {row['arm']} | {row['control']} | {cell(row)} |")
    output.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cold", type=Path)
    parser.add_argument("followup", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    raw = Path.cwd().resolve() / "results" / "raw"
    if not out.is_relative_to(raw) or out == raw:
        raise ValueError("Write fresh analysis output under Phase II results/raw")
    panel = json.loads(PANEL.read_text())["selected"]
    tracks = [r["domain"] for r in panel]
    prompt_draws = {at: resampling(tracks, 88433 + at) for at in PRIMARY + HISTORY}
    cold, chash = read_run(args.cold)
    followup, fhash = read_run(args.followup)
    if cold["device"] != followup["device"] or "A40" not in cold["device"]:
        raise ValueError("Compare completed cold and continued runs from the same A40 configuration")
    if (cold["bank"]["window_ids_sha256"] != followup["bank"]["window_ids_sha256"]
            or cold["frozen_inputs_sha256"] != followup["frozen_inputs_sha256"]
            or cold["frozen_inputs_sha256"]["development_panel"] != file_digest(PANEL)):
        raise ValueError("The cold and continued grids use different data, target or development inputs")
    traces, measured_fits = measured(cold, followup, prompt_draws)
    result = gate(measured_fits["followup"], prompt_draws)
    out.mkdir(parents=True)
    document(traces, result, out / "representation_rollout_gap.md")
    save_json(out / "comparison.json", dict(
        cold_source_sha256=chash, followup_source_sha256=fhash, source_code_sha256=file_digest(__file__),
        development_panel_sha256=file_digest(PANEL), verdict=result, contrasts=traces,
    ))
    (out / "status").write_text("passed\n")
    print(f"Computed {len(traces)} paired development contrasts across {len(result)} candidate arms", flush=True)


if __name__ == "__main__":
    main()

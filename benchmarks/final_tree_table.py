"""Audit and render the paired A40 tree-policy measurements."""

from collections import Counter
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks import paired_rom as p


RAW = Path("results/final-tree")
ARTIFACTS = Path("results/paper_artifacts")
SOURCES = ("gsm8k", "humaneval")
BOOTSTRAPS = 10000
SEED = 20261203
PROMPTS = 64
ARMS = ("dynamic", "fixed", "heuristic", "replay_dynamic", "matched")
NAMES = {
    "dynamic": "Certified dynamic 16/28",
    "fixed": "Certified fixed 28",
    "heuristic": "Uncertified anchor hash",
    "replay_dynamic": "Certified dynamic 16/28",
    "matched": "Uncertified width replay",
}


def graph_counts(stats):
    return Counter({
        int(key.split("_")[-2]): count for key, count in stats.items()
        if key.startswith("target_graph_width_") and key.endswith("_calls")
    })


def checked_records(data, b, arm):
    budget = data["budget"]
    source = data["source"]["gsm8k_humaneval"]
    assert source["dataset_counts"] == {dataset: 32 for dataset in SOURCES}
    records = sorted((r for r in data["rows"] if r["b"] == b and r["arm"] == arm), key=lambda r: r["i"])
    assert len(records) == PROMPTS // b
    assert [r["i"] for r in records] == list(range(PROMPTS // b))
    ids = [id_ for r in records for id_ in r["ids"]]
    assert len(set(ids)) == PROMPTS and ids == source["example_ids"]
    assert [r["dataset"] for r in records] == [d for d in SOURCES for _ in range(32 // b)]
    for record in records:
        stats = record["stats"]
        assert len(record["ids"]) == len(record["tokens"]) == b
        assert all(len(sequence) == budget for sequence in record["tokens"])
        p.check_token_counts(stats, b, b * budget)
        widths = graph_counts(stats)
        assert sum(widths.values()) == stats["verify_calls"] > 0
        assert b * sum(width * count for width, count in widths.items()) == stats["verify_scheduled_row_tokens"]
        assert stats["wall_seconds"] > 0
        if arm in {"heuristic", "matched"}:
            assert stats.get("certificate_checks", 0) == 0
            assert stats.get("ratio_pruned_tails", 0) == 0
    return records


def counter_rows(records):
    columns = (
        "verify_calls", "verify_scheduled_row_tokens", "verify_active_row_tokens",
        "matched_draft", "committed_by_verification", "wall_seconds",
    )
    return np.asarray([[r["stats"][column] for column in columns] for r in records], dtype=float)


def summarize(values, b, tokens):
    passes, scheduled, active, matches, committed, wall = values.sum(axis=0)
    row_passes = b * passes
    return {
        "slots": scheduled / row_passes,
        "active": active / row_passes,
        "scheduled_per_token": scheduled / tokens,
        "acceptance": matches / row_passes,
        "tau": 1 + matches / row_passes,
        "committed": committed / row_passes,
        "tps": tokens / wall,
    }


def bootstrap_indices(records, b):
    rng = np.random.default_rng(SEED + b)
    per_source = [np.asarray([i for i, r in enumerate(records) if r["dataset"] == d]) for d in SOURCES]
    return np.column_stack([rng.choice(group, (BOOTSTRAPS, len(group))) for group in per_source])


def paired_comparison(dynamic, control, indices, b, tokens):
    logs = np.log(control[:, -1] / dynamic[:, -1])
    speed = np.exp(logs.mean())
    lo, hi = np.exp(np.quantile(logs[indices].mean(axis=1), [0.025, 0.975]))
    # Keep the two arms paired while summing each arm's distinct pass exposures.
    left, right = dynamic[indices].sum(axis=1), control[indices].sum(axis=1)
    slot_samples = (left[:, 1] / left[:, 0] - right[:, 1] / right[:, 0]) / b
    accepted_samples = (left[:, 3] / left[:, 0] - right[:, 3] / right[:, 0]) / b
    dx = summarize(dynamic, b, tokens)
    ct = summarize(control, b, tokens)
    return {
        "speed": speed, "speed_ci": (lo, hi),
        "slot_delta": dx["slots"] - ct["slots"], "slot_ci": np.quantile(slot_samples, [0.025, 0.975]),
        "accepted_delta": dx["acceptance"] - ct["acceptance"],
        "accepted_ci": np.quantile(accepted_samples, [0.025, 0.975]),
    }


def exact_matches(left, right):
    assert [r["ids"] for r in left] == [r["ids"] for r in right]
    return sum(x == y for l, r in zip(left, right) for x, y in zip(l["tokens"], r["tokens"]))


def donor_audit(matched, records):
    assert set(matched["schedules"]) == {f"{b}/{dataset}/{fold}" for b in (1, 4) for dataset in SOURCES for fold in (0, 1)}
    for key, spec in matched["schedules"].items():
        batch, dataset, _ = key.split("/")
        batch = int(batch)
        reference = [r for r in records[batch]["dynamic"] if r["dataset"] == dataset]
        population = {id_ for r in reference for id_ in r["ids"]}
        eval_ids, donor_ids = set(spec["eval_ids"]), set(spec["donor_ids"])
        assert len(eval_ids) == len(donor_ids) == 16
        assert not eval_ids & donor_ids and (eval_ids | donor_ids) == population
        donor_counts = Counter()
        for r in reference:
            if set(r["ids"]) <= donor_ids:
                donor_counts.update(graph_counts(r["stats"]))
        sequence = spec["sequence"]
        assert donor_counts == Counter(sequence) == Counter({int(w): c for w, c in spec["width_counts"].items()})
        actual = [r for r in records[batch]["matched"] if r["donor_schedule"] == key]
        assert [id_ for r in actual for id_ in r["ids"]] == spec["eval_ids"]
        offset = 0
        for r in actual:
            passes = r["stats"]["verify_calls"]
            expected = Counter(sequence[i % len(sequence)] for i in range(offset, offset + passes))
            assert graph_counts(r["stats"]) == expected
            offset += passes


def make_figure(metrics, contrasts):
    figure, axes = plt.subplots(2, 2, figsize=(10.3, 6.1), constrained_layout=True)
    group_labels = ("Dynamic", "Fixed 28", "Anchor hash", "Dynamic\n(replay block)", "Width replay")
    color = {1: "#225E81", 4: "#B44C27"}
    offset = {1: -0.095, 4: 0.095}
    panels = (
        ("slots", "Physical graph slots per row-pass"),
        ("acceptance", "Accepted drafts per row-pass"),
        ("tps", "Throughput (tokens/s)"),
    )
    for ax, (metric, label) in zip(axes.flat, panels):
        for b, marker in ((1, "o"), (4, "s")):
            ax.scatter(
                np.arange(len(ARMS)) + offset[b],
                [metrics[b][arm][metric] for arm in ARMS],
                label=f"B={b}", color=color[b], marker=marker, zorder=3,
            )
        ax.axvline(2.5, color="#B4B9BE", linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(ARMS)), group_labels, fontsize=8)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.20)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="upper left", frameon=False)
    ax = axes[1, 1]
    comparison_names = ("Fixed 28", "Anchor hash", "Width replay")
    for b, marker in ((1, "o"), (4, "s")):
        for i, arm in enumerate(("fixed", "heuristic", "matched")):
            summary = contrasts[b][arm]
            estimate = summary["speed"]
            lo, hi = summary["speed_ci"]
            y = i + offset[b]
            ax.hlines(y, lo, hi, color=color[b], linewidth=1.3)
            ax.scatter(estimate, y, color=color[b], marker=marker, zorder=3)
    ax.axvline(1.0, color="#B4B9BE", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Dynamic speedup (geometric mean, 95% CI)")
    ax.set_yticks(range(len(comparison_names)), comparison_names, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    for extension in ("svg", "png"):
        figure.savefig(ARTIFACTS / f"final_tree_ablation.{extension}", dpi=180)
    plt.close(figure)


def main():
    paired_file = RAW / "paired.json"
    paired = json.loads(paired_file.read_text())
    matched = json.loads((RAW / "matched.json").read_text())
    assert paired["complete"] and matched["complete"]
    assert matched["donor_reference_sha256"] == p.file_digest(paired_file)
    assert all(paired[key] == matched[key] for key in ("settings", "source", "verifier", "budget"))
    budget = paired["budget"]
    token_count = PROMPTS * budget

    records = {}
    metrics = {}
    contrasts = {}
    count_rows = []
    comparison_rows = []
    agreement_rows = []
    for b in (1, 4):
        series = {arm: checked_records(paired, b, arm) for arm in ("dynamic", "fixed", "heuristic")}
        series["replay_dynamic"] = checked_records(matched, b, "dynamic")
        series["matched"] = checked_records(matched, b, "matched")
        records[b] = series
        arrays = {arm: counter_rows(rows) for arm, rows in series.items()}
        metrics[b] = {arm: summarize(rows, b, token_count) for arm, rows in arrays.items()}
        indices = bootstrap_indices(series["dynamic"], b)
        for arm in ARMS:
            block = "Three-way" if arm in {"dynamic", "fixed", "heuristic"} else "Width replay"
            m = metrics[b][arm]
            count_rows.append(
                f"| {b} | {block} | {NAMES[arm]} | {PROMPTS} | {m['slots']:.3f} | {m['active']:.3f} | "
                f"{m['acceptance']:.3f} | {m['tau']:.3f} | {m['committed']:.3f} | "
                f"{m['scheduled_per_token']:.2f} | {m['tps']:.2f} |"
            )
        agreement = {
            arm: exact_matches(series["replay_dynamic" if arm == "matched" else "dynamic"], series[arm])
            for arm in ("fixed", "heuristic", "replay_dynamic", "matched")
        }
        agreement_rows.append(
            f"| {b} | {agreement['fixed']}/{PROMPTS} | {agreement['heuristic']}/{PROMPTS} | "
            f"{agreement['matched']}/{PROMPTS} | {agreement['replay_dynamic']}/{PROMPTS} |"
        )
        contrasts[b] = {}
        for control in ("fixed", "heuristic", "matched"):
            dynamic = "replay_dynamic" if control == "matched" else "dynamic"
            c = paired_comparison(arrays[dynamic], arrays[control], indices, b, token_count)
            contrasts[b][control] = c
            slo, shi = c["slot_ci"]
            alo, ahi = c["accepted_ci"]
            tlo, thi = c["speed_ci"]
            comparison_rows.append(
                f"| {b} | {NAMES[control]} | {c['slot_delta']:+.3f} [{slo:+.3f}, {shi:+.3f}] | "
                f"{c['accepted_delta']:+.3f} [{alo:+.3f}, {ahi:+.3f}] | {c['speed']:.4f}× [{tlo:.4f}, {thi:.4f}] |"
            )
    donor_audit(matched, records)

    fit = [
        f"B={b} {metrics[b]['replay_dynamic']['slots']:.3f} vs {metrics[b]['matched']['slots']:.3f}"
        f" ({abs(contrasts[b]['matched']['slot_delta']) / metrics[b]['replay_dynamic']['slots']:.2%} absolute gap)"
        for b in (1, 4)
    ]
    lines = [
        "## Ablation A. Certificate-guided tree allocation",
        "",
        "Qwen3-8B in BF16 with SDPA on one NVIDIA A40. All policies decode the same 64 unique raw prompts "
        "(32 GSM8K and 32 HumanEval, pinned positions 68–99 per source) at B=1 and B=4. "
        "Each prompt produces 32 tokens. The three-way timing block rotates six arm orders after warm-up. "
        "The two-way replay block alternates arm order and measures dynamic anew. Each policy shares "
        "the target, rank-128 ROM, learned rank router, fixed shortlist of 8,192 tokens, and captured target graphs. "
        "Wall time spans prefill and generation after graph capture.",
        "",
        "| B | Timing block | Policy | Prompts | Graph slots / row-pass | Live queries / row-pass | "
        "Accepted drafts / row-pass | τ | Committed / row-pass | Graph slots / generated token | Tokens/s |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *count_rows,
        "",
        "The fixed arm applies the same error-based winner suppression and tail pruning as the dynamic arm "
        "with a static cap of 28. Both uncertified arms disable those two operations. "
        "The anchor-hash arm uses the leading anchor token to choose caps of 16 or 28 per batch, with a nominal "
        "wide share of 38.5%. The hash arm probes the historical B=1 operating point near 20.35 slots. "
        "The cap, availability of live nodes, and captured widths together determine scheduled work.",
        "",
        "The width-replay control exchanges the two 16-prompt folds within each dataset and batch size. "
        "Each fold takes a balanced periodic schedule from the other fold's measured dynamic graph-width histogram. "
        "The control caps its candidates and pads its target graph to the same scheduled width on every pass, "
        "including the last pass. The graph-width schedule uses only the donor counts, and each arm can take "
        "as many passes as its own generation requires. The measured fit in physical slots per row-pass is "
        f"{fit[0]} and {fit[1]}. The control matches the scheduled backbone width per pass. "
        "The number of passes, live queries, LM-head work and end-to-end time remain measured outcomes.",
        "",
        "A row-pass is one of the original batch slots in a target verification call after prefill, including "
        "finished rows. Counts are pooled before division. Accepted drafts count matched speculative edges. "
        "Nominal τ is one plus accepted drafts per row-pass. Measured commitments count tokens actually emitted "
        "by those calls, and the throughput column divides all generated tokens by summed wall time.",
        "",
        "| B | Comparator | Dynamic minus comparator graph slots / row-pass | "
        "Dynamic minus comparator accepted drafts / row-pass | Dynamic speedup |",
        "|---:|---|---:|---:|---:|",
        *comparison_rows,
        "",
        "Brackets give paired 95% percentile intervals from 10,000 bootstrap replicates stratified by dataset. "
        "Each draw resamples matched batches with replacement and pools exposure counts within each arm. "
        "Speedup is the geometric mean of the paired comparator-to-dynamic wall-time ratios. "
        "There are 64 paired batches at B=1 and 16 at B=4 per comparison. "
        "The intervals describe variation over prompts at one timed repetition per batch and policy.",
        "",
        "| B | Fixed vs dynamic | Hash vs dynamic | Width replay vs dynamic | Dynamic across blocks |",
        "|---:|---:|---:|---:|---:|",
        *agreement_rows,
        "",
        "The last table counts prompts with exactly equal generated token IDs for all 32 positions.",
        "",
        "[Three-way counters and tokens](../final-tree/paired.json) · "
        "[Width-replay counters, tokens and donor manifest](../final-tree/matched.json) · "
        "[Vector figure](final_tree_ablation.svg) · [Raster figure](final_tree_ablation.png)",
        "",
    ]
    (ARTIFACTS / "final_tree_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    make_figure(metrics, contrasts)
    print("Verified 64 distinct prompt IDs per arm and batch size. " + " | ".join(fit))


if __name__ == "__main__":
    main()

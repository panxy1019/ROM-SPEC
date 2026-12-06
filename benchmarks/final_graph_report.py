"""Validate paired greedy control timings and publish the speed and acceptance matrix."""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median

from benchmarks import paired_rom as bench

MODELS = (
    ("q8", "Qwen3-8B", "Qwen3-8B"),
    ("l8", "Llama-3.1-8B", "Meta-Llama-3.1-8B-Instruct"),
    ("q14", "Qwen3-14B", "Qwen3-14B"),
)
CONTROLS = ("eager", "graph")
DATASETS = ("gsm8k", "humaneval")
SUITE = "gsm8k_humaneval"
OUTPUT = Path("results/paper_artifacts")


@cache
def digest(path):
    return bench.file_digest(path)


@cache
def cohort(batch, expanded, key):
    limit = 4
    if expanded:
        limit = 8 if key == "q8" else 32
        if batch == 1:
            limit //= 2
    offset = 8 if expanded else 0
    suites, metadata = bench.load_suites(DATASETS, limit, [batch], offset)
    selected = suites[SUITE]
    groups = [
        (selected[i]["dataset"], [row["id"] for row in selected[i:i + batch]])
        for i in range(0, len(selected), batch)
    ]
    return groups, metadata[SUITE]


def bootstrap_interval(pairs):
    clusters = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        ratio = pair["target"]["wall_seconds"] / pair["rom"]["wall_seconds"]
        clusters[pair["dataset"]][tuple(pair["prompt_ids"])].append(ratio)
    strata = [list(clusters[dataset].values()) for dataset in DATASETS]
    rng = random.Random(271828)
    draws = sorted(
        median(
            ratio
            for stratum in strata
            for cluster in rng.choices(stratum, k=len(stratum))
            for ratio in cluster
        )
        for _ in range(10_000)
    )
    return draws[249], draws[9749]


def replay_counts(stats):
    return Counter({
        int(key.split("_")[3]): value
        for key, value in stats.items()
        if key.startswith("target_graph_width_") and key.endswith("_calls")
    })


def read_cell(path, batch, mode, spec, expanded):
    key, model, model_dir = spec
    report = json.loads(path.read_text(encoding="utf-8"))
    settings = report["rom_settings"]
    policy = settings["adaptive_tree_budget"]
    certificate = settings["tree_certificate"]
    captures = report["target_graph_capture"]
    rom_capture = f"rom/B{batch}"
    target_capture = f"target/B{batch}"
    graph_keys = {rom_capture, target_capture} if mode == "graph" else {rom_capture}
    budget, offset, repeats = (32, 8, 1) if expanded else (64, 0, 2)
    assert report["complete"] and report["batch_sizes"] == [batch], path
    assert Path(report["model"]).name == model_dir, path
    assert (report["gpu"], report["dtype"], report["attention_backend"]) == ("NVIDIA A40", "bfloat16", "sdpa"), path
    assert (report["budget"], report["dataset_offset"], report["repeats"], report["warmup"]) == (budget, offset, repeats, 1), path
    assert not report["profile_pairs"] and not report["merged_target_mlp"], path
    assert set(captures) == graph_keys and report["target_graph_capacity"] == 512, path
    assert {16, 28}.issubset(captures[rom_capture]["widths"]), path
    if mode == "graph":
        assert captures[target_capture]["widths"] == [1], path

    for source, recorded in (
        ("src/verify.py", report["verifier_sha256"]),
        ("src/rom.py", settings["rom_source_sha256"]),
        ("src/budgeted_beam.py", settings["budgeted_tree_source_sha256"]),
        ("src/dynamic_budget.py", policy["source_sha256"]),
        ("src/target_graph.py", captures[rom_capture]["source_sha256"]),
        (settings["path"], settings["sha256"]),
        (policy["path"], policy["sha256"]),
        (certificate["path"], certificate["sha256"]),
    ):
        assert digest(source) == recorded, (path, source)
    policy_config = json.loads(Path(policy["path"]).read_text(encoding="utf-8"))
    assert (
        policy_config["compact_cap"], policy_config["wide_cap"], policy_config["tail_fraction"],
        policy_config["incremental_cost"], policy_config["expected_gain_check"],
    ) == (16, 28, .15, .006, True), path
    assert policy_config["rom_sha256"] == settings["sha256"], path
    assert policy_config["certificate_sha256"] == certificate["sha256"], path

    groups, source_metadata = cohort(batch, expanded, key)
    expected = [
        (index, dataset, prompt_ids, repeat, list(bench.ARMS if (index + repeat) % 2 == 0 else bench.ARMS[::-1]))
        for index, (dataset, prompt_ids) in enumerate(groups)
        for repeat in range(repeats)
    ]
    assert report["sources"][SUITE] == source_metadata, path
    pairs = report["pairs"]
    pair_ids = [(r["batch_index"], r["dataset"], r["prompt_ids"], r["repeat"], r["order"]) for r in pairs]
    assert pair_ids == expected, path
    assert len(source_metadata["example_ids"]) == len(groups) * batch, path

    replays = {arm: Counter() for arm in bench.ARMS}
    for r in pairs:
        assert (r["suite"], r["batch_size"], r["sequences"], r["turn"]) == (SUITE, batch, batch, 1), path
        assert r["generated_tokens"] == batch * budget, path
        assert 0 <= r["exact_sequences"] <= batch and 0 <= r["exact_tokens"] <= batch * budget, path
        assert r["target"]["verify_calls"] == budget - 1, path
        for arm in bench.ARMS:
            stats = r[arm]
            assert math.isfinite(stats["wall_seconds"]) and stats["wall_seconds"] > 0, (path, arm)
            assert 0 < stats["verify_calls"] <= budget - 1, (path, arm)
            bench.check_token_counts(stats, batch, r["generated_tokens"])
            active = stats["committed_by_verification"] - stats["matched_draft"]
            assert stats["verify_calls"] <= active <= batch * stats["verify_calls"], (path, arm)
            counts = replay_counts(stats)
            capture = captures.get(f"{arm}/B{batch}")
            assert set(counts).issubset(capture["widths"] if capture else ()), (path, arm, counts)
            assert sum(counts.values()) == (stats["verify_calls"] if capture else 0), (path, arm, counts)
            assert all(value > 0 and width <= 28 for width, value in counts.items()), (path, arm, counts)
            if capture:
                queries = batch * sum(width * count for width, count in counts.items())
                assert queries == stats["verify_scheduled_row_tokens"], (path, arm, counts)
            replays[arm].update(counts)

    m = bench.pair_statistics(pairs, report["rom_residency_bytes"])
    recorded = next(x for x in report["metrics"] if x["dataset_or_suite"] == SUITE)
    assert all(recorded[key] == value for key, value in m.items()), path
    rom_counters = m["counters"]["rom"]
    matched = rom_counters["matched_draft"]
    calls = rom_counters["verify_calls"]
    committed = rom_counters["committed_by_verification"]
    active = committed - matched
    scheduled = batch * calls
    assert 0 < active <= scheduled, path

    lo, hi = bootstrap_interval(pairs)
    tps = {arm: m["tokens_per_second_per_pair"][arm]["median"] for arm in bench.ARMS}
    manifest = Path(report["model"]) / ".source-manifest.json"
    row = dict(
        model=model, B=batch, baseline=mode, n_pairs=len(pairs), n_groups=len(groups),
        n_prompts=len(source_metadata["example_ids"]), n_sequence_observations=m["sequences"],
        generated_per_sequence=budget,
        target_tok_s=tps["target"], rom_tok_s=tps["rom"],
        target_tok_s_per_sequence=tps["target"] / batch, rom_tok_s_per_sequence=tps["rom"] / batch,
        speedup=m["speedup"]["median"], q1=m["speedup"]["q1"], q3=m["speedup"]["q3"], ci_lo=lo, ci_hi=hi,
        exact_sequences=m["exact_sequences"], exact_tokens=m["exact_tokens"], generated_tokens=m["generated_tokens"],
        matched_draft=matched, rom_verify_calls=calls, rom_committed_tokens=committed,
        rom_scheduled_slots=scheduled, rom_active_slots=active,
        draft_per_slot=matched / scheduled, tau=1 + matched / scheduled, realized_commits_per_slot=committed / scheduled,
        draft_per_active_slot=matched / active, tau_active=committed / active,
        target_verify_calls=m["counters"]["target"]["verify_calls"],
        target_replays=sum(replays["target"].values()), rom_replays=sum(replays["rom"].values()),
        rom_replays_by_width=json.dumps(dict(replays["rom"]), sort_keys=True),
        raw=str(path), raw_sha256=digest(str(path)), dataset_sha256=source_metadata["sha256"],
        cohort_sha256=bench.sha256(json.dumps(source_metadata["example_ids"], separators=(",", ":")).encode()),
        model_path=report["model"], model_source_manifest_sha256=digest(str(manifest)),
        rom_sha256=settings["sha256"], certificate_sha256=certificate["sha256"], policy_sha256=policy["sha256"],
        certificate_prune_ratio=certificate["prune_ratio"], certificate_protected_depth=certificate["protected_depth"],
        verifier_sha256=report["verifier_sha256"], rom_source_sha256=settings["rom_source_sha256"],
        tree_source_sha256=settings["budgeted_tree_source_sha256"], policy_source_sha256=policy["source_sha256"],
        target_graph_source_sha256=captures[rom_capture]["source_sha256"],
        torch_version=report["torch_version"], transformers_version=report["transformers_version"],
    )
    invariant = {key: report[key] for key in ("model", "dtype", "attention_backend", "rom_settings", "compile_drafter", "torch_version", "transformers_version")}
    rom_work = [
        {k: v for k, v in r["rom"].items() if k not in {"wall_seconds", "peak_vram_bytes"}}
        for r in pairs
    ]
    return row, invariant, rom_work


def collect(raw, models, expanded):
    rows = []
    for spec in models:
        reference = None
        for batch in (1, 4):
            paired_rows = []
            traces = []
            for mode in CONTROLS:
                path = raw / f"{spec[0]}-b{batch}-{mode}.json"
                row, invariant, rom_work = read_cell(path, batch, mode, spec, expanded)
                if reference is None:
                    reference = invariant
                assert invariant == reference, path
                paired_rows.append(row)
                traces.append(rom_work)
            same_work = sum(a == b for a, b in zip(*traces))
            for row in paired_rows:
                row["same_rom_counter_pairs_across_controls"] = same_work
            rows.extend(paired_rows)
    return rows


def write_tables(rows, output, name, expanded):
    with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    runtime = rows[0]
    lines = [
        "## Paired single-token baselines on A40", "",
        f"All runs use BF16 models with SDPA on one NVIDIA A40, PyTorch {runtime['torch_version']} "
        f"and Transformers {runtime['transformers_version']}. The project’s shared greedy verifier runs "
        "the Hugging Face target either eagerly or with a width-one CUDA graph. The graph captures the "
        "transformer body. Vocabulary projection and greedy token selection execute outside it. Graph "
        "arms reserve 512 static KV positions. Eager sizes its static cache to the input and generation "
        "budget. Both pairings use the same captured ROM with the dynamic 16/28 policy. The transferred "
        "policy keeps the Qwen gate constants (tail fraction 0.15 and incremental cost 0.006) and uses "
        "the model-specific fixed-28 certificate. The pruning ratio is 24 for the two Qwen models and 160 "
        "for Llama. A smaller candidate tree can use a narrower replay. Each timed pair includes prefill and "
        "synchronized wall time. Graph capture and the warm-up pair per control take place before timing. "
        "Both controls run with the model and graph arenas resident.", "",
    ]
    if expanded:
        lines.extend([
            "The frozen cohorts begin at offset 8 in GSM8K and HumanEval. Llama and Qwen3-14B use "
            "32 unique prompts at B=1 and 64 at B=4. Qwen3-8B uses a smaller subset of the same "
            "pool with 8 unique prompts at B=1 and 16 at B=4. Each prompt "
            "generates 32 tokens. Each group runs once per control with alternating arm order within "
            "each domain. The control order is graph followed by eager at B=1 and eager followed by graph "
            "at B=4. The 95% interval resamples whole groups within each domain across 10,000 "
            "draws with seed 271828. It describes prompt-group variation within this cohort.", "",
        ])
    else:
        lines.extend([
            "This Qwen3-8B pilot uses the first four prompts per domain, 64 output tokens per prompt "
            "and two counterbalanced observations per group. The eight B=1 groups and two B=4 groups "
            "are resampled as clusters with both observations kept together. B=4 has one group in each "
            "domain, so resampling produces a zero-width interval.", "",
        ])
    lines.extend([
        "Throughputs are medians of batch tokens per second. Speedup is the median within-pair wall "
        "time ratio. Each control has its own ROM timing.", "",
        "| Model | B | Control | Prompts | Groups | Target tok/s (per seq) | ROM tok/s (per seq) | Speedup [Q1, Q3] | 95% interval |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            "| {model} | {B} | {baseline} | {n_prompts} | {n_groups} | {target_tok_s:.2f} ({target_tok_s_per_sequence:.2f}) | "
            "{rom_tok_s:.2f} ({rom_tok_s_per_sequence:.2f}) | "
            "{speedup:.3f} [{q1:.3f}, {q3:.3f}] | [{ci_lo:.3f}, {ci_hi:.3f}] |".format(**row)
        )
    lines.extend([
        "", "### Per-sequence acceptance", "",
        "Each row pools raw verification counters. Accepted draft tokens per scheduled sequence-pass "
        "equal M/(B·V), where M is the number of matched speculative tokens and V is the number of "
        "post-prefill verifier calls. The scheduled denominator includes rows that have finished. "
        "Nominal τ adds one target token per scheduled sequence-pass. "
        "Realized commits use the count of tokens emitted during verification, including matches, "
        "corrections, bonuses and target-only tokens. The active-sequence denominator counts one pass "
        "for each correction, bonus or target-only token. Exact sequences compare full greedy token "
        "IDs against the indicated single-token control.", "",
        "| Model | B | Control | Exact sequences | Accepted/seq/pass | Nominal τ | Realized/seq/pass | Accepted/active seq | Active τ |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            "| {model} | {B} | {baseline} | {exact_sequences}/{n_sequence_observations} | "
            "{draft_per_slot:.3f} | {tau:.3f} | {realized_commits_per_slot:.3f} | "
            "{draft_per_active_slot:.3f} | {tau_active:.3f} |".format(**row)
        )
    target_replays = sum(row["target_replays"] for row in rows)
    rom_replays = sum(row["rom_replays"] for row in rows)
    eager_calls = sum(row["target_verify_calls"] for row in rows if row["baseline"] == "eager")
    lines.extend([
        "",
        "The audit checks frozen prompt IDs and order against the source manifest, the recorded "
        "verifier and ROM hashes, and the token accounting in every timed pair. CUDA graphs replayed for "
        f"all {rom_replays:,} ROM verification calls and all {target_replays:,} width-one graph control "
        f"calls. Eager performed {eager_calls:,} verification calls with zero replays. The CSV includes "
        "counts by replay width, identical-ROM-counter "
        "pair counts, per-sequence throughput, and SHA-256 fingerprints of the raw files, cohort, "
        "model source manifest, archives and runtime sources.",
        f"[Complete timings, counts and provenance]({name}.csv) · [Speedup figure]({name}.svg)", "",
    ])
    (output / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")


def write_figure(rows, output, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    for index, (mode, color, marker, label) in enumerate((
        ("eager", "#225e9d", "o", "Eager target"),
        ("graph", "#b15317", "s", "Width-one graph target"),
    )):
        members = [r for r in rows if r["baseline"] == mode]
        x = [j + (index - .5) * .23 for j in range(len(members))]
        ax.vlines(x, [r["ci_lo"] for r in members], [r["ci_hi"] for r in members], color=color, lw=1.3)
        ax.plot(x, [r["speedup"] for r in members], ls="", marker=marker, color=color, label=label)
    ax.axhline(1, color=".5", lw=1, ls="--")
    labels = [f"{r['model']}\nB={r['B']} · {r['n_groups']} groups" for r in rows[::2]]
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylabel("Paired speedup (median and 95% interval)")
    ax.legend()
    for extension in ("svg", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    raw = Path("results/final-graph-expanded" if args.expanded else "results/final-graph")
    name = "final_graph_matrix" if args.expanded else "final_graph_matrix_pilot"
    rows = collect(raw, MODELS if args.expanded else MODELS[:1], args.expanded)
    write_tables(rows, OUTPUT, name, args.expanded)
    write_figure(rows, OUTPUT, name)
    print(f"Validated {len(rows)} timing cells and saved {OUTPUT / name} (MD, CSV, SVG, PNG)")


if __name__ == "__main__":
    main()

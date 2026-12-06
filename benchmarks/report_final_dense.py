"""Validate and report the matched-parameter Qwen representation ablation."""

import hashlib
import json
import statistics
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np

from benchmarks.paired_rom import load_suites

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/final-dense")
PAPER = Path("results/paper_artifacts")
ARMS = ("pod", "dense")
BATCHES = (1, 4)
MODEL = Path("models/Qwen3-8B")
SOURCES = ("gsm8k", "humaneval")
HEAD_DTYPES = ("float32", "bfloat16")
N = 64
SHORTLIST = 8192


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(left, right):
    differences = []
    assert left.keys() == right.keys() and len(left) == N
    for prompt_id, a in left.items():
        b = right[prompt_id]
        if a != b:
            end = min(len(a), len(b))
            pos = next((i for i in range(end) if a[i] != b[i]), end)
            differences.append({
                "prompt_id": prompt_id,
                "first_different_new_token_1_based": pos + 1,
                "left_token_id": a[pos] if pos < len(a) else None,
                "right_token_id": b[pos] if pos < len(b) else None,
                "left_length": len(a),
                "right_length": len(b),
            })
    return {"exact": N - len(differences), "comparisons": N, "differences": differences}


def summarize(rows):
    rounds = sum(row["target_rounds"] for row in rows)
    active = sum(sum(row["active_passes"]) for row in rows)
    drafts = sum(sum(row["accepted"]) for row in rows)
    tokens = sum(len(seq) for row in rows for seq in row["generated"])
    allocated = sum(row["batch_size"] * row["target_rounds"] for row in rows)
    for row in rows:
        assert max(row["active_passes"]) == row["target_rounds"]
        for a, d, g in zip(row["active_passes"], row["accepted"], row["generated"], strict=True):
            assert 1 <= a and 0 <= d <= 4 * a and a + d == len(g) <= 32
    return {
        "verification_calls": rounds,
        "active_sequence_passes": active,
        "allocated_sequence_passes": allocated,
        "matched_drafts": drafts,
        "emitted_tokens": tokens,
        "drafts_per_active_pass": drafts / active,
        "tokens_per_active_pass": tokens / active,
        "drafts_per_allocated_pass": drafts / allocated,
        "nominal_tau_per_allocated_pass": 1 + drafts / allocated,
        "tokens_per_allocated_pass": tokens / allocated,
    }


def selected_rates(rows, selected):
    rates = {}
    for arm, batches in rows.items():
        matched = active = 0
        for batch in batches:
            for prompt_id, drafts, passes in zip(
                batch["ids"], batch["accepted"], batch["active_passes"], strict=True
            ):
                if prompt_id in selected:
                    matched += drafts
                    active += passes
        if active:
            rates[arm] = matched / active
    return rates


def paired_interval(rows, prompt_sources, b):
    rng = np.random.default_rng(16219)
    groups = rows["pod"]
    by_source = {source: [] for source in SOURCES}
    for i, group in enumerate(groups):
        source, *other_sources = [prompt_sources[p] for p in group["ids"]]
        assert all(other == source for other in other_sources)
        by_source[source].append(i)
    assert all(len(indices) == 32 // b for indices in by_source.values())
    draws = np.concatenate([
        rng.choice(indices, (10000, len(indices)), replace=True) for indices in by_source.values()
    ], axis=1)

    def rates(arm):
        matched = np.array([sum(row["accepted"]) for row in rows[arm]])
        active = np.array([sum(row["active_passes"]) for row in rows[arm]])
        return matched[draws].sum(1) / active[draws].sum(1)

    return np.quantile(rates("pod") - rates("dense"), [0.025, 0.975]).tolist()


def eos_ids():
    configured = read(MODEL / "generation_config.json")["eos_token_id"]
    tokenizer = read(MODEL / "tokenizer_config.json")
    tokenizer_eos = [
        int(token_id) for token_id, token in tokenizer["added_tokens_decoder"].items()
        if token["content"] == tokenizer["eos_token"]
    ]
    return sorted({*configured, *tokenizer_eos})


def stop_counts(paths, stops, cap):
    reached_cap = stopped_on_eos = 0
    for seq in paths.values():
        assert seq and len(seq) <= cap and not any(t in stops for t in seq[:-1])
        assert len(seq) == cap or seq[-1] in stops
        reached_cap += len(seq) == cap
        stopped_on_eos += seq[-1] in stops
    return {"reached_length_cap": reached_cap, "ended_in_eos": stopped_on_eos}


def online_summary(run):
    suites, meta = load_suites(SOURCES, 32, BATCHES, 68)
    assert run["datasets"] == meta and run["max_new_tokens"] == 32
    prompts = suites["gsm8k_humaneval"]
    ids = [r["id"] for r in prompts]
    sources = {r["id"]: r["dataset"] for r in prompts}
    assert len(ids) == len(sources) == N and all(not r.get("task_chat") for r in prompts)
    stops = eos_ids()
    assert len(run["rows"]) == 2 * (N + N // 4)
    assert len(run["native"]) == N + N // 4
    refs_by_batch = {}
    info = {}
    for b in BATCHES:
        at = {
            arm: sorted(
                (row for row in run["rows"] if row["batch_size"] == b and row["arm"] == arm),
                key=lambda row: row["offset"],
            )
            for arm in ARMS
        }
        hf = sorted(
            (row for row in run["native"] if row["batch_size"] == b),
            key=lambda row: row["offset"],
        )
        for rows in [*at.values(), hf]:
            assert [r["offset"] for r in rows] == list(range(0, N, b))
            assert all(len(row["generated"]) == b for row in rows)
        paths = {
            arm: {
                prompt_id: tokens for row in rows
                for prompt_id, tokens in zip(row["ids"], row["generated"], strict=True)
            }
            for arm, rows in at.items()
        }
        for rows in at.values():
            assert [row["ids"] for row in rows] == [ids[i:i+b] for i in range(0, N, b)]
        native = dict(zip(ids, [out for row in hf for out in row["generated"]], strict=True))
        refs_by_batch[b] = native
        both = {pid for pid in ids if paths["pod"][pid] == paths["dense"][pid] == native[pid]}
        stats = {arm: summarize(rows) for arm, rows in at.items()}
        info[str(b)] = {
            "arms": stats,
            "pod_minus_dense": stats["pod"]["drafts_per_active_pass"] - stats["dense"]["drafts_per_active_pass"],
            "paired_source_stratified_bootstrap_95": paired_interval(at, sources, b),
            "domains": {
                source: selected_rates(at, {pid for pid in ids if sources[pid] == source})
                for source in SOURCES
            },
            "exact_agreement": {
                "pod_vs_hf": compare(paths["pod"], native),
                "dense_vs_hf": compare(paths["dense"], native),
                "pod_vs_dense": compare(paths["pod"], paths["dense"]),
            },
            "native_concordant_subset_descriptive": {"n": len(both), **selected_rates(at, both)},
            "stop_counts": {
                arm: stop_counts(seq, stops, run["max_new_tokens"])
                for arm, seq in {**paths, "hf": native}.items()
            },
        }
    return {
        "offset": 68,
        "limit_per_source": 32,
        "sample": meta,
        "ordered_prompt_ids_sha256": hashlib.sha256(
            json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "eos_token_ids": stops,
        "length_cap": run["max_new_tokens"],
        "batches": info,
        "native_b1_vs_b4": compare(refs_by_batch[1], refs_by_batch[4]),
    }


def fit_summary(pair):
    archive = read(Path("artifacts/qwen-states.json"))
    fit = [row for row in archive if row["split"] == 0]
    assert len(fit) == pair["fit_prompts"] == 384
    assert all(row["key"].startswith(("gsm8k-train-", "mbpp-")) for row in archive)
    held = set(pair["evaluation_prompt_ids"])
    assert len(held) == N and all(row["split"] > 0 for row in archive if row["seq"] in held)
    sensitivity = {}
    for steps in (350, 1400):
        for seed in (90147, 90148, 90149):
            item = pair if (seed, steps) == (90147, 350) else read(
                OUT / "sensitivity" / f"{seed}-{steps}" / "paired.json"
            )
            assert item["seeds"]["global"] == seed
            assert item["evaluation_prompt_ids"] == pair["evaluation_prompt_ids"]
            assert all(item["arms"][arm]["updates"] == steps for arm in ARMS)
            sensitivity[f"{seed}-{steps}"] = {
                arm: {str(b): item["arms"][arm]["replay"][str(b)]["mean"] for b in BATCHES}
                for arm in ARMS
            }
    return sensitivity


def main():
    primary_paths = [OUT / f"{stem}.json" for stem in ("paired", "calibration", "online")]
    pair, cal, run = [read(path) for path in primary_paths]
    online = online_summary(run)
    dat = online["batches"]
    sensitivity = fit_summary(pair)
    provenance = {
        "gpu": "NVIDIA A40",
        "torch": version("torch"),
        "transformers": version("transformers"),
        "files_sha256": {
            str(path): digest(path)
            for path in [
                *primary_paths,
                *sorted((OUT / "sensitivity").glob("*/paired.json")),
                *(OUT / file for file in ("transform.pt", "pod.pt", "dense.pt")),
                OUT / "online-68.log",
                Path("artifacts/qwen-states.json"),
                Path("artifacts/qwen-states.pt"),
                Path("data/prior/manifest.json"),
                Path("data/prior/gsm8k_humaneval.jsonl"),
                *(MODEL / file for file in (
                    "model.safetensors.index.json", "config.json",
                    "generation_config.json", "tokenizer_config.json",
                )),
                *(Path("benchmarks") / f"final_dense_{name}.py" for name in ("control", "calibrate", "online")),
                Path(__file__),
            ]
        },
    }
    heads = {}
    for b in BATCHES:
        for dtype in HEAD_DTYPES:
            row = run["head_microseconds"][f"{b}/torch.{dtype}"]
            assert all(len(row[arm]) == 24 for arm in ARMS)
            heads[f"{b}/{dtype}"] = {arm: statistics.median(row[arm]) for arm in ARMS}
    storage = {}
    for arm in ARMS:
        fit = pair["arms"][arm]
        width = fit["calibration_input_dimension"]
        coeff = SHORTLIST * width
        storage[arm] = {
            "trainable_parameters": fit["params"],
            "hidden_units": fit["width"],
            "state_width": width,
            "frozen_shortlist_matrix_coefficients": coeff,
            "shortlist_matrix_mib_fp32": coeff * 4 / 2**20,
            "shortlist_matrix_mib_bf16": coeff * 2 / 2**20,
        }
    shared_width = storage["pod"]["hidden_units"]
    equal_width = {
        arm: (2 * state["state_width"] + 129) * shared_width + state["state_width"]
        for arm, state in storage.items()
    }
    assert equal_width["pod"] == storage["pod"]["trainable_parameters"]
    summary = {
        "equal_hidden_width_parameter_arithmetic": {
            "hidden_units": shared_width,
            "trainable_parameters": equal_width,
        },
        "provenance": provenance,
        "online": online,
        "arm_storage": storage,
        "head_median_microseconds": heads,
        "archived_first_anchor_sensitivity": sensitivity,
        "calibration": cal,
    }

    source_hash = online["sample"]["gsm8k_humaneval"]["sha256"]
    assert provenance["files_sha256"]["data/prior/gsm8k_humaneval.jsonl"] == source_hash
    eos_ended = sum(c["ended_in_eos"] for v in dat.values() for c in v["stop_counts"].values())
    capped = sum(c["reached_length_cap"] for v in dat.values() for c in v["stop_counts"].values())

    out = [
        "## Matched-parameter state-space ablation on Qwen3-8B",
        "",
        "We fitted token-conditioned residual MLPs on the same 31,461 exact one-step transitions "
        "from 384 GSM8K-train and MBPP archive sequences. The POD arm updates the rank-128 state "
        "after centering, feature standardization and PCA. The dense arm updates all 4,096 "
        "standardized features directly. Each arm shares the frozen 128-channel token embedding "
        "input, fit-frequency shortlist of 8,192 token IDs, transition draws, sampled negatives, "
        "AdamW configuration and loss form. The primary pair uses 350 updates of 48 transitions "
        "with 256 negative draws per update. The objective combines sampled cross-entropy and "
        "normalized state MSE.",
        "",
        table(
            ["State space", "State width", "MLP hidden units", "Trainable parameters",
             "Frozen head coefficients", "Head FP32 MiB", "Head BF16 MiB"],
            [[arm.upper(), v["state_width"], v["hidden_units"], f'{v["trainable_parameters"]:,}',
              f'{v["frozen_shortlist_matrix_coefficients"]:,}', f'{v["shortlist_matrix_mib_fp32"]:g}',
              f'{v["shortlist_matrix_mib_bf16"]:g}'] for arm, v in storage.items()],
        ),
        "",
        "The trainable counts differ by 30 (0.011%). Head storage is the materialized matrix "
        "alone. Both arms use a shared 8,192-element bias, token embedding input, and feature "
        "standardization. POD uses an additional 4,096 × 128 frozen basis (2 MiB in FP32). "
        "Equal trainable size holds the fitting budget in parameters fixed while changing the "
        "MLP bottleneck width. The comparison concerns this architecture and these fits.",
        "",
        "For this two-layer residual MLP with a 128-channel token input, the parameter "
        "count is P(d,w) = (2d + 129)w + d for state width d and hidden width w. "
        f'At a common hidden width of {shared_width}, the formula gives '
        f'{equal_width["dense"]:,} dense and {equal_width["pod"]:,} POD trainable parameters '
        f'({equal_width["dense"]/equal_width["pod"]:.2f}× as many for dense). This is an '
        "architectural parameter calculation. The online comparisons use the fitted widths "
        "in the table.",
        "",
        "### Online matched drafts",
        "",
        "The online cohort uses the pinned suite's zero-based offsets 68–99 in each source, "
        "32 GSM8K test questions and 32 HumanEval tasks from different source splits or "
        "benchmarks than the fit archive. All 64 unique IDs were evaluated in both arms at B=1 "
        "and B=4. We used the suite's raw prompt format, EOS stops, and a 32-new-token cap. "
        "The BF16 target supplies one greedy anchor per active row. An FP32 surrogate proposes "
        "four successive tokens, and one five-position target call checks the anchor and draft "
        "chain. The matching prefix is committed. Subsequent calls mask rejected KV slots and "
        "assign logical position IDs to the new tokens. Arm execution alternates by group.",
        "",
        f'Across the six arm-by-batch comparisons, {capped}/{N*6} continuations reached '
        f'the cap and {eos_ended} ended in EOS. EOS IDs were '
        f'{", ".join(str(t) for t in online["eos_token_ids"])}. The full source file SHA-256 is '
        f'`{source_hash}`. The SHA-256 of the ordered 64-ID JSON array is '
        f'`{online["ordered_prompt_ids_sha256"]}`.',
        "",
    ]
    out += [
        table(
            ["B", "State space", "Verify calls", "Active passes", "Allocated passes", "Matched drafts",
             "Emitted tokens", "Drafts / active pass", "τ / active pass",
             "Drafts / allocated pass", "Nominal τ", "Observed tokens / allocated pass"],
            [[b, arm.upper(), s["verification_calls"], s["active_sequence_passes"],
              s["allocated_sequence_passes"], s["matched_drafts"], s["emitted_tokens"],
              f'{s["drafts_per_active_pass"]:.4f}', f'{s["tokens_per_active_pass"]:.4f}',
              f'{s["drafts_per_allocated_pass"]:.4f}', f'{s["nominal_tau_per_allocated_pass"]:.4f}',
              f'{s["tokens_per_allocated_pass"]:.4f}']
             for b in BATCHES for arm, s in dat[str(b)]["arms"].items()],
        ),
        "",
        "Verify calls exclude prefill. Active passes count each unfinished row once per call. "
        "Allocated passes include all B lanes for every call, including completed rows held in "
        "the batch. Every active pass commits exactly one anchor plus its matched drafts, so "
        "τ equals one plus matched drafts per active pass under this denominator. The "
        "nominal B-normalized τ is 1 + M/(B×V), where M counts matched drafts and V counts "
        "verify calls. Observed committed tokens per allocated pass are U/(B×V), with U "
        "counting all emitted tokens after prefill.",
        "",
        table(
            ["B", "POD − dense drafts / active pass", "Paired 95% bootstrap interval",
             "GSM8K POD / dense", "HumanEval POD / dense"],
            [[b, f'{row["pod_minus_dense"]:+.4f}',
              "[" + ", ".join(f"{x:+.4f}" for x in row["paired_source_stratified_bootstrap_95"]) + "]",
              " / ".join(f"{row['domains']['gsm8k'][arm]:.4f}" for arm in ARMS),
              " / ".join(f"{row['domains']['humaneval'][arm]:.4f}" for arm in ARMS)]
             for b, row in dat.items()],
        ),
        "",
        "The interval resamples paired prompts at B=1 and intact paired groups at B=4 "
        "within each source (10,000 draws).",
        "",
        "### Native greedy agreement",
        "",
        table(
            ["B", "POD = HF", "Dense = HF", "POD = dense", "Both equal HF",
             "POD / dense drafts on both-equal subset"],
            [[b, *(f'{row["exact_agreement"][key]["exact"]}/64'
                   for key in ("pod_vs_hf", "dense_vs_hf", "pod_vs_dense")),
              f'{row["native_concordant_subset_descriptive"]["n"]}/64',
              " / ".join(f"{row['native_concordant_subset_descriptive'][arm]:.4f}" for arm in ARMS)]
             for b, row in dat.items()],
        ),
        "",
        f'Native BF16 Hugging Face outputs agreed between B=1 and B=4 on '
        f'{online["native_b1_vs_b4"]["exact"]}/64 prompts. The online rates measure commits '
        "under the packed verifier. The outputs quantify this implementation’s limit for native "
        "greedy parity. The native comparison changes query shape, cache layout and masking. "
        "The aggregate traces leave the source of its divergences unresolved. Full token IDs "
        "are in the raw run. The summary JSON records each first divergent position. The "
        "both-equal subset is a post hoc descriptive check.",
        "",
        "### A40 shortlist readout latency",
        "",
        table(
            ["B", "Head precision", "POD median µs", "Dense median µs", "Dense / POD"],
            [[b, dtype, f'{row["pod"]:.2f}', f'{row["dense"]:.2f}',
              f'{row["dense"]/row["pod"]:.2f}×'] for key, row in heads.items()
             for b, dtype in [key.split("/")]],
        ),
        "",
        "A CUDA event times 100 bias-inclusive linear applications per block on the actual "
        "8,192-row head weights and synthetic resident inputs. Each median uses 24 blocks "
        "per arm with alternating order after 100 untimed calls. FP32 is the online readout "
        "precision. BF16 is a separate readout timing. The timer excludes proposal dynamics, "
        "argmax, full target projection and KV updates. End-to-end decoding latency would "
        "require timing the whole path.",
        "",
        "### CPU fitting and margin calibration",
        "",
        table(
            ["State space", "Optimizer s", "Calibration median ms", "Margin threshold",
             "Held-out problem coverage"],
            [[arm.upper(), f'{pair["arms"][arm]["optimizer_seconds"]:.3f}',
              f'{1000*cal["arms"][arm]["median_s"]:.3f}', f'{cal["arms"][arm]["threshold"]:.3f}',
              f'{cal["arms"][arm]["test_covered"]}/{cal["test_problems"]}'] for arm in ARMS],
        ),
        "",
        f'The six-thread CPU preparation measured {pair["pod_preprocessing_seconds"]:.3f} s, '
        "including shared feature standardization, PCA, encoding, serialization and head "
        "materialization. The optimizer timer starts after preparation. The shared frozen "
        f'full-head reference for 96 archive problems took '
        f'{cal["shared_reference_96x4_full_head_seconds"]:.3f} s, including loading/promoting '
        "the weights, scoring four states per problem, and taking the top two. Each arm's "
        "post-fit time is the median of 12 warmed, interleaved CPU evaluations. It covers "
        "teacher-forced rollout on 48 calibration problems, shortlist scoring and the 47th "
        "order statistic of the maximum positive margin erosion divided by two per problem. "
        "The signed reference margin compares the proposed winner with its strongest rival "
        "over the full vocabulary. Coverage uses 48 further archive problems. This scalar "
        "calibration is auxiliary to the production certificate and the online chain run.",
        "",
        "### Archived first-anchor fit sensitivity",
        "",
        table(
            ["Updates", "Fit seed", "POD drafts / anchor", "Dense drafts / anchor"],
            [[key.split("-")[1], key.split("-")[0], *(f'{values[arm]["1"]:.4f}' for arm in ARMS)]
             for key, values in sensitivity.items()],
        ),
        "",
        "Each row replays the first four-step chain on the same 64 archive sequences "
        "excluded from fitting (48 calibration-split and 16 test-split). Results agree across "
        "B=1 and B=4 in this replay. These are first-anchor counts from a separate archive "
        "and the six fits share the same replay sample.",
        "",
        "The 533,765-transition production fit used extra shards that retain only reduced "
        "coordinates. Equal access to exact states limits the matched comparison to the "
        "shared archive. The short-chain test measures representation in this controlled "
        "architecture. Full-scale retraining and the production adaptive tree require their "
        "own comparison.",
        "",
        "The run and first-divergence receipts are in the [raw paired result](../final-dense/online.json) "
        "and [verification summary](../final-dense/summary.json). The [fit](../final-dense/paired.json), "
        "[calibration](../final-dense/calibration.json), and "
        "[sensitivity fits](../final-dense/sensitivity/) contain per-prompt and timing data.",
        "",
        "![Qwen3-8B matched representation comparison](final_dense_ablation.png)",
        "",
    ]

    fig, panels = plt.subplots(1, 2, figsize=(8.8, 3.7))
    for i, arm in enumerate(ARMS):
        shift = (i - .5) * .36
        style = {"color": ("#256a99", "#d88133")[i], "width": .36, "label": arm.upper()}
        panels[0].bar(
            np.arange(2) + shift,
            [dat[str(b)]["arms"][arm]["drafts_per_active_pass"] for b in BATCHES],
            **style,
        )
        panels[1].bar(np.arange(4) + shift, [row[arm] for row in heads.values()], **style)
    panels[0].set_xticks([0, 1], ["B=1", "B=4"])
    panels[0].set_ylabel("Matched drafts per\nactive sequence-pass")
    panels[1].set_xticks([0, 1, 2, 3], ["B=1\nFP32", "B=1\nBF16", "B=4\nFP32", "B=4\nBF16"])
    panels[1].set_ylabel("Shortlist readout median latency (µs)")
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    for panel in panels:
        panel.spines[["right", "top"]].set_visible(False)
        panel.grid(axis="y", color="#e5e7eb", linewidth=.6)
        panel.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, .9))

    PAPER.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (PAPER / "final_dense_ablation.md").write_text("\n".join(out))
    for ext in ("png", "svg"):
        fig.savefig(PAPER / f"final_dense_ablation.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()


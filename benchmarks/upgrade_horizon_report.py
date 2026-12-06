"""Validate, aggregate, and render Stage 1 fixed-horizon timing receipts."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

FOLDER = Path("results/icml-upgrade/timing")
LATEX = Path("results/paper_artifacts/icml_latex")
LABELS = {"q8": "Qwen3-8B", "l8": "Llama-3.1-8B", "q14": "Qwen3-14B"}
ARMS = ("hf_eager", "hf_graph", "rom_graph")
BASELINES = ARMS[:2]
TASKS = ("gsm8k", "humaneval")
AGREEMENT = (("hf_eager", "hf_graph"), ("hf_eager", "rom_graph"), ("hf_graph", "rom_graph"))
DRAWS, SEED = 20000, 191151


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def agreement(pairs, first, second):
    comparable = [(u, v) for pair in pairs
                  for u, v in zip(pair["arms"][first]["tokens"], pair["arms"][second]["tokens"], strict=True)]
    matches = sum(x == y for u, v in comparable for x, y in zip(u, v, strict=True))
    prefixes = [next((i for i, (x, y) in enumerate(zip(u, v, strict=True)) if x != y), len(u))
                for u, v in comparable]
    return dict(exact=sum(u == v for u, v in comparable), sequences=len(comparable),
                matches=matches, token_positions=sum(len(u) for u, _ in comparable),
                first_token_matches=sum(n > 0 for n in prefixes), median_common_prefix=float(np.median(prefixes)))


def describe(values):
    a, m, b = np.quantile(values, [.25, .5, .75])
    return dict(q1=float(a), median=float(m), q3=float(b))


def summarize(key, cohort):
    path = FOLDER / f"{key}.json"
    raw = json.loads(path.read_text())
    assert raw["complete"] and raw["key"] == key and raw["cohort"] == cohort
    budget, capacity = raw["budget"], raw["capacity"]
    assert budget == cohort["max_new_tokens"] == 128 and capacity == cohort["graph_capacity"]
    assert not cohort["eos_stopping"] and len(raw["pairs"]) == 80
    assert raw["dtype"] == "bfloat16" and raw["attention_backend"] == "sdpa"
    assert digest(raw["reference"]) == raw["reference_sha256"]
    assert digest("src/verify.py") == raw["verifier_sha256"]
    assert digest("benchmarks/upgrade_horizon.py") == raw["harness_sha256"]
    for path_name, recorded in raw["source_sha256"].items():
        assert digest(path_name) == recorded, path_name
    for name, recorded in raw["model_config_sha256"].items():
        assert digest(Path(raw["model"]) / name) == recorded, name
    rom = raw["rom"]
    assert rom["rank"] == 128 and rom["compiled_draft"] and rom["tree_query_budget"] == 28
    for artifact in (rom, rom["tree_certificate"], rom["adaptive_tree_budget"]):
        assert digest(artifact["path"]) == artifact["sha256"]
    policy = json.loads(Path(rom["adaptive_tree_budget"]["path"]).read_text())
    assert policy["compact_cap"] == 16 and policy["wide_cap"] == 28
    assert policy["rom_sha256"] == rom["sha256"]
    assert policy["certificate_sha256"] == rom["tree_certificate"]["sha256"]
    assert len(raw["prompts"]) == 64
    assert [v["id"] for v in raw["prompts"]] == [g[0] for g in cohort["groups"]["1"]]
    prompts = {v["id"]: v for v in raw["prompts"]}
    receipt = digest(path)

    cells = []
    for b in (1, 4):
        pairs = [x for x in raw["pairs"] if x["batch"] == b]
        assert [x["ids"] for x in pairs] == cohort["groups"][str(b)]
        assert [x["group"] for x in pairs] == list(range(64 // b))
        strata = {}
        for task in TASKS:
            ids = [i for i, p in enumerate(pairs) if p["task"] == task]
            assert len(ids) == 32 // b
            strata[task] = ids
            orders = [pairs[i]["order"] for i in ids]
            for i in range(0, len(ids) - 5, 6):
                assert len(set(map(tuple, orders[i:i+6]))) == 6
            for position in zip(*orders, strict=True):
                counts = Counter(position)
                assert set(counts) == set(ARMS) and max(counts.values()) - min(counts.values()) <= 1
        for position in zip(*(x["order"] for x in pairs), strict=True):
            counts = Counter(position)
            assert max(counts.values()) - min(counts.values()) <= 1

        for x in pairs:
            assert set(x["order"]) == set(x["arms"]) == set(ARMS)
            assert all(prompts[p]["task"] == x["task"] for p in x["ids"])
            assert x["input_lengths"] == [prompts[p]["length"] for p in x["ids"]]
            assert all(math.isfinite(a["seconds"]) and a["seconds"] > 0 for a in x["arms"].values())
            assert all(len(a["tokens"]) == b and all(len(t) == budget for t in a["tokens"]) for a in x["arms"].values())
            for name in BASELINES:
                h = x["arms"][name]
                assert h["prefill"] == 1 and h["decode"] == budget - 1
            s = x["arms"]["rom_graph"]
            assert s["prefill_calls"] == 1 and s["committed_by_verification"] == b * (budget - 1)
            assert s["verify_calls"] == sum(v for k, v in s.items() if k.startswith("target_graph_width_"))
            assert s["committed_by_verification"] == sum(s[k] for k in
                       ("matched_draft", "bonus_tokens", "correction_tokens", "target_only_tokens"))
        rng = np.random.default_rng(SEED)
        boot = np.concatenate([rng.choice(g, (DRAWS, len(g)), replace=True) for g in strata.values()], axis=1)
        seconds = {a: np.asarray([x["arms"][a]["seconds"] for x in pairs]) for a in ARMS}
        ratios = {}
        for a in BASELINES:
            speed = seconds[a] / seconds["rom_graph"]
            lo, hi = np.quantile(np.median(speed[boot], axis=1), [.025, .975])
            ratios[a] = {**describe(speed), "ci95_lo": float(lo), "ci95_hi": float(hi)}
        counter_keys = ("matched_draft", "verify_calls", "committed_by_verification", "verify_scheduled_row_tokens",
                        "verify_active_row_tokens", "bonus_tokens", "correction_tokens", "target_only_tokens")
        c = {k: sum(x["arms"]["rom_graph"][k] for x in pairs) for k in counter_keys}
        scheduled = b * c["verify_calls"]
        m = c["matched_draft"] / scheduled
        u = c["committed_by_verification"] / scheduled
        assert 0 < u <= 1 + m
        capture = raw["capture"][str(b)]
        assert len(raw["warmup"][str(b)]) == 2 and capture["rom_widths"] == [4, 8, 16, 25, 28, 33, 49]
        cells.append(dict(model=LABELS[key], model_key=key, batch=b, groups=len(pairs), prompts=64, budget=budget,
                          throughput={a: describe(b * budget / seconds[a]) for a in ARMS}, speedup=ratios,
                          agreement={f"{a}_vs_{r}": agreement(pairs, a, r) for a, r in AGREEMENT},
                          m=m, tau_nominal=1+m, commits_realized=u, slot_passes=scheduled, counts=c,
                          physical_queries_per_slot=c["verify_scheduled_row_tokens"] / scheduled,
                          input_tokens=describe([g["length"] for g in raw["prompts"]]),
                          input_min=min(g["length"] for g in raw["prompts"]),
                          input_max=max(g["length"] for g in raw["prompts"]),
                          environment=raw["environment"], raw=str(path), sha256=receipt))
    return cells


def fmt_range(s, digits=3):
    return f"{s['median']:.{digits}f} [{s['q1']:.{digits}f}, {s['q3']:.{digits}f}]"


def fmt_ci(s):
    return f"[{s['ci95_lo']:.3f}, {s['ci95_hi']:.3f}]"


def fmt_exact(s):
    return f"{s['exact']}/{s['sequences']}"


def flatten(cells):
    for c in cells:
        shared = {k: c[k] for k in ("model", "model_key", "batch", "groups", "prompts", "budget", "m",
                                   "tau_nominal", "commits_realized", "slot_passes", "physical_queries_per_slot",
                                   "input_min", "input_max", "raw", "sha256")}
        shared.update(c["counts"])
        for a in BASELINES:
            match = c["agreement"][f"{a}_vs_rom_graph"]
            yield dict(**shared, control=a, **{f"speedup_{k}": v for k, v in c["speedup"][a].items()},
                       **{f"control_tok_s_{k}": v for k, v in c["throughput"][a].items()},
                       **{f"rom_tok_s_{k}": v for k, v in c["throughput"]["rom_graph"].items()},
                       **{f"agreement_{k}": v for k, v in match.items()})


def tables(cells):
    tail = " \\\\"  # TeX row delimiter
    timing = [r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Fixed-horizon native and ROM inference on the NVIDIA A40. All arms generate 128 tokens for each of the same 64 held-out prompts. Throughput is the median per-group rate, and speedups are paired medians (IQR). \(a\) counts accepted draft edges per scheduled row-pass, \(\tau=1+a\), and \(u\) counts actual post-prefill commits per scheduled row-pass. Exact compares complete ROM and native graph sequences.}",
        r"\label{tab:longhorizon}", r"\setlength{\tabcolsep}{4pt}", r"\scriptsize",
        r"\begin{tabular}{@{}lr rr r cc c r@{}}", r"\toprule",
        r" & & \multicolumn{3}{c}{Median tokens/s} & \multicolumn{2}{c}{ROM speedup (IQR)} & & \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r"Target & \(B\) & HF eager & HF graph & ROM & vs.\ eager & vs.\ graph & \(a/\tau/u\) & Exact \\",
        r"\midrule"]
    for c in cells:
        a, t, u = c["m"], c["tau_nominal"], c["commits_realized"]
        tps = [f"{c['throughput'][k]['median']:.1f}" for k in ARMS]
        ratios = [fmt_range(c["speedup"][k], 2) for k in BASELINES]
        exact = fmt_exact(c["agreement"]["hf_graph_vs_rom_graph"])
        timing.append(" & ".join([c["model"], str(c["batch"]), *tps, *ratios,
                                  f"{a:.2f}/{t:.2f}/{u:.2f}", exact]) + tail)
    timing += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

    details = [r"\paragraph{Fixed-horizon timing protocol.}",
        r"The fixed-horizon run uses 32 raw GSM8K test questions and 32 raw HumanEval prompts. Inputs come from checksum-pinned official source files. To avoid reusing the earlier timing cohort, we rule out all its IDs and exact stripped prompt texts, as well as GSM8K calibration prompt texts. Within each task we sort the remaining IDs by the SHA-256 of a fixed seed concatenated with the ID, then select the first 32. All models and both batch sizes use those same prompts. The timing split is separate from the full task quality scoring protocol.",
        r"Each same-task group receives each arm once, with all six arm permutations in each complete six-group block and counterbalanced rotations for the remainder. Group sizes are one and four, giving 64 and 16 groups per cell. All arms run BF16 SDPA target inference on a single A40 with 128 new tokens, no EOS stopping, and the same left-padded prompt tokens within a group. The native controls use Hugging Face \texttt{generate()}. Eager uses the default dynamic cache. The graph control replays the decoder body at width one on a 640-position static cache. The output head and token selection remain in the HF loop. ROM uses a frozen compiled 16/28 tree allocation with the same physical static cache capacity. Synchronized wall timing includes prefill, cache resets, decoding and the generation loops. Loading, graph capture, tokenization, device transfers of inputs and outputs, and two full warm-up groups per shape are excluded.",
        r"Speedup is the per-group control wall time divided by ROM wall time at the same emitted length. We use the across-group median and empirical interquartile range. The two-sided 95\% percentile bootstrap intervals use 20,000 draws and independently resample whole paired groups with replacement within each task, retaining both arms in each draw. At \(B=4\), the resampling unit is a four-prompt group and there are eight groups per task. Intervals are pointwise. Output agreement is descriptive and compares emitted IDs rather than task scores.",
        r"\begin{table}[!hb]", r"\centering", r"\small",
        r"\caption{Long-horizon paired bootstrap intervals and emitted-sequence agreement. E, G and R denote native eager, native graph and ROM, respectively. Each exact-match denominator is 64. Position counts and effective verifier counters are released with the timing receipts.}",
        r"\label{tab:longhorizon-detail}", r"\setlength{\tabcolsep}{4pt}", r"\scriptsize",
        r"\begin{tabular}{@{}lr cr cr rrr@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{ROM vs.\ eager} & \multicolumn{2}{c}{ROM vs.\ graph} & \multicolumn{3}{c}{Exact sequences} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}",
        r"Target & \(B\) & Median & 95\% CI & Median & 95\% CI & E--G & E--R & G--R \\",
        r"\midrule"]
    for c in cells:
        speed = [v for a in BASELINES for v in (f"{c['speedup'][a]['median']:.3f}", fmt_ci(c["speedup"][a]))]
        exact = [fmt_exact(c["agreement"][f"{a}_vs_{z}"]) for a, z in AGREEMENT]
        details.append(" & ".join([c["model"], str(c["batch"]), *speed, *exact]) + tail)
    details += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(timing), "\n".join(details)


def markdown(cells):
    lines = ["# Fixed 128-token paired inference", "",
         "A single NVIDIA A40 runs BF16 SDPA targets. The same 32 GSM8K and 32 HumanEval prompts are chosen by fixed ID hash from checksum-pinned official sources, excluding the previous 100-per-task timing panel by ID/text and the GSM8K calibration texts. This is a holdout for timing and configuration selection, not an unexposed subset of the historical full-task quality scoring.",
         "The two native arms call public Hugging Face generation. Eager uses the default dynamic cache. Graph replays the same backbone on a preallocated 640-position cache with the HF positions and masks, leaving the output head and generation loop in HF. ROM uses the frozen rank-128 compiled 16/28 tree with the same capacity. Each paired group generates 128 tokens per row with EOS stopping disabled. The synchronized wall time includes cache reset, prefill, decode, and Python generation control, and excludes model load, graph capture, tokenization, host-device input and output transfers, and two full warm-up groups per shape.",
         "Each same-task group receives three arms once. A complete six-group block uses all permutations. Both tasks jointly balance arm position to within one group. There are 64 paired groups at B=1 and 16 at B=4. We report median group throughput and median paired speedup with empirical IQR. Two-sided pointwise 95% percentile intervals use 20,000 resamples of paired groups, stratified by task, NumPy seed 191151. No resampling of individual token positions or batched rows. Comparisons across cells are descriptive.",
         "", "| Target | B | Control | Control tok/s [IQR] | ROM tok/s [IQR] | Speedup [IQR] | 95% CI |",
         "|---|---:|---|---:|---:|---:|---:|"]
    for c in cells:
        for a in BASELINES:
            s = c["speedup"][a]
            lines.append(f"| {c['model']} | {c['batch']} | {a} | {fmt_range(c['throughput'][a], 2)} | {fmt_range(c['throughput']['rom_graph'], 2)} | {fmt_range(s)} | {fmt_ci(s)} |")
    lines.extend(["", "Accepted drafts per scheduled row-pass a=M/(B*V), nominal tau=1+a, and realized commits u=U/(B*V) pool raw counters before division. V excludes the prefill call, M excludes known anchors, and U excludes the first prefill token while including target-produced corrections and bonuses. Row-pass slots include finished rows while other rows still need verification.",
                  "", "| Target | B | Matched M | Verify V | Realized U | a | nominal tau | realized u |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for c in cells:
        k = c["counts"]
        lines.append(f"| {c['model']} | {c['batch']} | {k['matched_draft']} | {k['verify_calls']} | {k['committed_by_verification']} | {c['m']:.3f} | {c['tau_nominal']:.3f} | {c['commits_realized']:.3f} |")
    lines.extend(["", "Token agreement compares literal output IDs across the entire fixed horizon. It is not a task-quality score or a claim of bitwise equality between different target execution shapes.",
                  "", "| Target | B | Pair | Identical sequences | Identical token positions | Median common prefix |",
                  "|---|---:|---|---:|---:|---:|"])
    for c in cells:
        for a, r in AGREEMENT:
            x = c["agreement"][f"{a}_vs_{r}"]
            lines.append(f"| {c['model']} | {c['batch']} | {a} / {r} | {fmt_exact(x)} | {x['matches']}/{x['token_positions']} | {x['median_common_prefix']:g} |")
    lines.append("")
    return "\n".join(lines)


def main():
    cohort = json.loads((FOLDER / "cohort.json").read_text())
    assert len(set(sum((d["ids"] for d in cohort["inputs"].values()), []))) == 64
    cells = [cell for key in LABELS for cell in summarize(key, cohort)]
    assert len({json.dumps(cell["environment"], sort_keys=True) for cell in cells}) == 1
    doc = dict(cohort=cohort, bootstrap=dict(draws=DRAWS, seed=SEED, level=.95,
        statistic="paired median control_seconds/rom_seconds",
        resampling_unit="prompt group", stratified_by="dataset"), cells=cells)
    (FOLDER / "summary.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    rows = list(flatten(cells))
    with (FOLDER / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (FOLDER / "report.md").write_text(markdown(cells))
    main_tex, detail_tex = tables(cells)
    (LATEX / "upgrade_timing.tex").write_text(main_tex)
    (LATEX / "upgrade_timing_details.tex").write_text(detail_tex)
    print(f"Verified {len(cells)} cells and wrote {len(rows)} paired comparisons")


if __name__ == "__main__":
    main()

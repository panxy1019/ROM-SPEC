"""Rebuild sequence-normalized accounting and paired quality tables from archived runs."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results/paper_artifacts"

def write_csv(name, data):
    with (PAPER / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def audit_acceptance():
    data = []
    for row in csv.DictReader((PAPER / "refined_timing.csv").open()):
        if row["suite"] != "gsm8k_humaneval":
            continue
        path = ROOT / row["source"]
        source = path.read_bytes()
        assert hashlib.sha256(source).hexdigest() == row["source_sha256"]
        raw = json.loads(source)
        batch = int(row["batch"])
        pairs = [p for p in raw["pairs"] if p["suite"] == row["suite"] and p["batch_size"] == batch]
        totals = {k: sum(p["rom"][k] for p in pairs) for k in (
            "matched_draft", "verify_calls", "committed_by_verification", "correction_tokens",
            "bonus_tokens", "target_only_tokens")}
        matches, calls, commits = (totals[k] for k in ("matched_draft", "verify_calls", "committed_by_verification"))
        exposures = batch * calls
        active = commits - matches
        assert 0 < active <= exposures and (batch != 1 or active == exposures)
        assert commits == matches + sum(totals[k] for k in ("correction_tokens", "bonus_tokens", "target_only_tokens"))
        assert len(pairs) == int(row["pairs"]) and abs(matches / exposures - float(row["matched_per_row_call"])) < 1e-9
        data.append(dict(model=row["model"], batch=batch, policy=path.stem, distinct_prompts=len({
            key for p in pairs for key in p["prompt_ids"]}), pairs=len(pairs), matched_drafts=matches,
            target_passes=calls, scheduled_sequence_passes=exposures, batch_matches_per_pass=matches/calls,
            accepted_per_sequence=matches/exposures, nominal_tau=1+matches/exposures,
            active_sequence_passes=active,accepted_per_active_sequence_pass=matches/active,
            tau_active=commits/active,active_fraction_of_nominal_slots=active/exposures,
            realized_commits=commits, realized_commits_per_sequence_pass=commits/exposures,
            offset=raw["dataset_offset"], generation_budget=raw["budget"], source=row["source"],
            sha256=row["source_sha256"]))
    write_csv("final_acceptance.csv", data)
    selected = [
        ("Qwen3-8B", "Dynamic 16/28, graph", "tree-budgeted-dynamic16-28-graph-original-b1"),
        ("Qwen3-8B", "Fixed 28", "tree-budgeted-wide-b4"),
        ("Llama-3.1-8B", "On-policy drafter, graph", "tree-llama-graph-onpolicy-packed-independent-b1"),
        ("Llama-3.1-8B", "Fixed 12", "tree-llama-confirmation-offset48-b4"),
        ("Qwen3-14B", "Fixed wide", "tree-q14-budgeted-wide-b1"),
        ("Qwen3-14B", "Fixed compact", "tree-q14-budgeted-compact-b4")]
    items = [(label, policy, next(r for r in data if r["policy"] == key)) for label, policy, key in selected]
    lines = ["## Acceptance per sequence", "",
        "These historical records identify the source of the previously quoted acceptance numbers. "
        "The direct three-way timing comparison below uses its own policy and cohort. The CSV covers every pooled timing record in the previous audit.", "",
        "| Target | B | Policy | Draft matches / target calls | Batch matches/pass | Accepted/seq/pass | τ = 1 + accepted | Realized commits/seq/pass | Accepted/active seq | τ active |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, policy, r in items:
        lines.append(f"| {label} | {r['batch']} | [{policy}](../{r['source'].split('/',1)[1]}) | "
                     f"{r['matched_drafts']:,} / {r['target_passes']:,} | {r['batch_matches_per_pass']:.3f} | "
                     f"{r['accepted_per_sequence']:.3f} | {r['nominal_tau']:.3f} | {r['realized_commits_per_sequence_pass']:.3f} | {r['accepted_per_active_sequence_pass']:.3f} | {r['tau_active']:.3f} |")
    lines.extend(["", "Let M count newly matched speculative edges, V count verification calls after prefill, and U count tokens actually emitted by those calls. We pool counts before division. For a batch of size B, the exposure is B·V original batch slots over all target passes, including slots whose sequence has already finished. The per-sequence acceptance is M/(B·V). The requested nominal τ adds one target token per scheduled sequence-pass. Measured throughput in tokens per pass is U/(B·V). For these fixed-length runs EOS stopping is disabled and the proposal depth leaves one output position for a target token. Every active sequence-pass therefore contributes exactly one correction, bonus or target-only token. The exact active denominator is U−M. Completed rows emit zero but still count in the B·V denominator. This distinction explains the gap between nominal τ and realized throughput. In the supplementary row-retirement variants B·V still refers to original batch slots and physical active batch sizes may shrink. Prefill supplies the initial token and is excluded from all three counts. The decomposition U = M + corrections + bonuses + target-only tokens holds exactly for every source row.", "",
        "[Complete counters, denominators and source hashes](final_acceptance.csv) · [Figure 1, vector](final_sequence_acceptance.svg)", ""])
    (PAPER / "final_acceptance.md").write_text("\n".join(lines))
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.6),layout="constrained")
    for ax, key, title in zip(axes, ("accepted_per_sequence","realized_commits_per_sequence_pass"), ("Accepted draft tokens","Emitted tokens after prefill")):
        for i, (_, _, r) in enumerate(items):
            y = 2-i//2 + (0.10 if i%2==0 else -0.10)
            val = r[key]
            ax.plot(val,y,marker="o" if i%2==0 else "s",color="#1b657b" if i%2==0 else "#a8582c",
                    label=f"B={r['batch']}" if i<2 else None)
            ax.text(val+0.04,y,f"{val:.3f}",va="center",fontsize=8)
        ax.set(yticks=[2,1,0],yticklabels=["Qwen3-8B","Llama-3.1-8B","Qwen3-14B"],xlim=(0,2.25),ylim=(-0.35,2.45),title=title,xlabel="Tokens / scheduled sequence-pass")
        ax.grid(axis="x",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].legend(loc="upper right",fontsize=8)
    for ext in ("svg","png"):
        fig.savefig(PAPER/f"final_sequence_acceptance.{ext}",dpi=250)
    plt.close(fig)

def event_limits(k,n):
    # Simultaneous 95% coverage for the two marginal event probabilities by union bound.
    return (0.0 if k==0 else beta.ppf(.0125,k,n-k+1),
            1.0 if k==n else beta.ppf(.9875,k+1,n-k))

def quality():
    data = []
    lines = ["## Downstream quality of the frozen Qwen3-8B target", "",
        "| Policy | Dataset | Native | ROM-Spec | Δ pp [conservative 95% interval] | Gains / losses | Token-identical |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for row in csv.DictReader((PAPER/"refined_quality.csv").open()):
        n,a,b,g,l,e = [int(row[k]) for k in ("n","target_passed","rom_passed","gained","lost","exact_sequences")]
        raw=json.loads((ROOT / row["source"]).read_text())
        q=raw["scores"][row["dataset"]]
        assert q["examples"]==q["official_examples"]==n and q["methods"]["target"]["passed"]==a and q["methods"]["rom"]["passed"]==b
        assert g-l==b-a and e==q["token_exact_sequences"]
        g_min,g_max=event_limits(g,n)
        l_min,l_max=event_limits(l,n)
        low,high=100*(g_min-l_max),100*(g_max-l_min)
        data.append(dict(**row,delta_low_pp=low,delta_high_pp=high))
        lines.append(f"| {row['policy']} | {row['dataset']} | {a}/{n} ({100*a/n:.2f}%) | {b}/{n} ({100*b/n:.2f}%) | "
                     f"{100*(b-a)/n:+.2f} [{low:+.2f}, {high:+.2f}] | {g} / {l} | {e}/{n} |")
    lines.extend(["", "Each pass/fail pair belongs to one official problem. Under independent problem sampling, each discordance direction has a binomial marginal. We combine two exact 97.5% Clopper–Pearson intervals for the gain and loss probabilities with a union bound and subtract their endpoints. These conservative intervals quantify generalization uncertainty even with zero observed discordances. Scores on the finite benchmarks are exact under the stated evaluator. No prospective noninferiority margin was specified.", "", "[Quality counts and interval endpoints](final_quality.csv) · [Full scoring protocol and prediction hashes](../refined-quality/qwen8b-dynamic-graph/scores.json)", ""])
    fig, ax = plt.subplots(figsize=(7.6,3.1),layout="constrained")
    for j, row in enumerate(data):
        y = 3-j
        delta = float(row["quality_delta_percentage_points"])
        lo,hi = row["delta_low_pp"],row["delta_high_pp"]
        ax.errorbar(delta,y,xerr=[[delta-lo],[hi-delta]],fmt="o",capsize=3,
                    color="#25677c" if j>=2 else "#9b522d")
        ax.annotate(f"{delta:+.2f}",(delta,y),xytext=(6,5),textcoords="offset points",fontsize=8)
    ax.axvline(0,ls="--",color=".55",lw=.9)
    ax.set(yticks=[3,2,1,0],yticklabels=["Fixed 28 · GSM8K","Fixed 28 · HumanEval",
           "Dynamic 16/28 · GSM8K","Dynamic 16/28 · HumanEval"],
           xlabel="ROM minus native score (percentage points)",ylim=(-.6,3.65),xlim=(-4.5,4.5))
    ax.spines[["right","top"]].set_visible(False)
    ax.set_title("Full Qwen3-8B benchmark scores with paired 95% intervals",fontsize=11)
    for ext in ("png","svg"):
        fig.savefig(PAPER/f"final_quality_change.{ext}",dpi=250)
    plt.close(fig)
    write_csv("final_quality.csv",data)
    (PAPER/"final_quality.md").write_text("\n".join(lines))

if __name__=="__main__":
    audit_acceptance()
    quality()

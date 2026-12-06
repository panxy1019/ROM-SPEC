"""Generate final Phase II representation and dynamics reports from audited experiment files."""

from collections import defaultdict
from pathlib import Path
from statistics import mean
import argparse
import hashlib
import json
import subprocess

import numpy as np
import pyarrow.parquet as pq
import torch

from benchmarks import next_full_representations as prior
from benchmarks.next_output_metric import PANEL
from benchmarks.paired_rom import file_digest, save_json
from .dynamics_data import tensor_sha

RAW = Path("results/raw")
OUT = Path("reports/phase2")
NAMES = {
    "history": "P2-M1-phase1-reproduction-001",
    "cold": "P2-M1-joint-screen-001",
    "warm": "P2-M1-joint-followup-001",
    "comparison": "P2-M1-joint-comparison-001",
    "neighbor": "P2-M1-history-dispersion-001",
}
LEGACY = RAW / "E4-E5-Q8-full-bank-001"
BALANCED_96 = RAW / "P2-M1-joint-cpu-smoke-002"
TARGET_AUDIT = RAW / "P2-M1-targeted-replay-audit-002"
TARGET_RUN = RAW / "P2-M1-targeted-replay-001"
MAIN_ANCHORS = (0, 12)
SECONDARY_ANCHORS = (1, 13)
CODE_KEYS = (
    "phase2/dynamics.py", "phase2/dynamics_core.py", "phase2/dynamics_data.py", "phase2/dynamics_eval.py",
)


class Inputs:
    def __init__(self):
        self.hashes = {}

    def hash(self, path, expected=None):
        path = Path(path)
        key = str(path)
        if key not in self.hashes:
            self.hashes[key] = file_digest(path)
        observed = self.hashes[key]
        if expected is not None and observed != expected:
            raise ValueError(f"Input digest mismatch for {path}")
        return observed

    def json(self, path):
        self.hash(path)
        return json.loads(path.read_text())

    def passed(self, path):
        self.hash(path / "status")
        if (path / "status").read_text().strip() != "passed":
            raise ValueError(f"Expected a complete run at {path}")


def text_atomic(path, content):
    staged = path.with_suffix(".md.part")
    staged.write_text(content + "\n", encoding="utf-8")
    staged.replace(path)


def source_record(inputs, path):
    inputs.passed(path)
    return inputs.json(path / "summary.json")


def source_bytes(source, commit, path):
    data = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    if hashlib.sha256(data).hexdigest() != source["source_code_sha256"][path]:
        raise ValueError(f"Run source differs from {commit}:{path}")


def validate_draws(inputs, cold, warm):
    draws = []
    for key, summary in (("cold", cold), ("warm", warm)):
        path = RAW / NAMES[key]
        fit = summary["sampling"][0]
        artifact = path / "sampled_starts-98171.pt"
        inputs.hash(artifact, fit["sampled_starts_file_sha256"])
        data = torch.load(artifact, map_location="cpu", weights_only=True)
        selected, ordered = data["selected"], data["draws"]
        if len(selected.unique()) != fit["distinct_windows"] or ordered.numel() != fit["exposures"]:
            raise ValueError("The draw file does not match its declared exposure")
        if not torch.equal(ordered.flatten()[:len(selected)], selected) or not torch.isin(ordered, selected).all():
            raise ValueError("Chronological draws differ from the declared selected pass")
        if tensor_sha(selected) != fit["selected_starts_sha256"] or tensor_sha(ordered) != fit["ordered_start_draws_sha256"]:
            raise ValueError("Ordered and selected draw hashes differ from the receipt")
        for name in ("code_commit.txt", "command.txt", "wall_seconds", "gpu_before.csv", "gpu_after.csv"):
            inputs.hash(path / name)
        wrapper_commit = (path / "code_commit.txt").read_text().strip()
        for name in CODE_KEYS:
            for commit in {wrapper_commit, summary["code_commit"]}:
                source_bytes(summary, commit, name)
        for arm in summary["records"]:
            if "fit_seconds" in arm:
                inputs.hash(path / f"{arm['arm']}-{arm['seed']}.pt", arm["checkpoint_sha256"])
        draws.append(data)
    if not torch.equal(draws[0]["selected"], draws[1]["selected"][:len(draws[0]["selected"])]):
        raise ValueError("The short training pool does not match the first starts of the large pool")
    return draws


def exposure(inputs, draws, frozen):
    receipt_path = prior.ARCHIVE / "replay_plan_receipt.json"
    receipt = inputs.json(receipt_path)
    inputs.hash(prior.ARCHIVE / "replay_plan.json", receipt["plan_sha256"])
    for path in (prior.BASE, prior.ROM, *prior.SHARDS):
        inputs.hash(path, receipt["source_sha256"][str(path)])
    ledger, legal = prior.archive_identity(prior.read(prior.BASE), [prior.read(path) for path in prior.SHARDS])
    if tensor_sha(torch.stack((ledger["seq"][legal], legal), 1)) != frozen["window_ids_sha256"]:
        raise ValueError("Archived legal starts differ from the frozen fit")
    rows = torch.arange(len(ledger["seq"]))
    boundary = torch.ones_like(rows, dtype=torch.bool)
    boundary[1:] = ledger["seq"][1:].ne(ledger["seq"][:-1])
    offset = rows - torch.where(boundary, rows, 0).cummax(0).values
    steps = torch.arange(1, 5)
    evidence = []
    pools = [
        ("All legal starts", legal),
        ("Cold distinct starts", draws[0]["selected"]),
        ("Warm distinct starts", draws[1]["selected"]),
        ("Warm draw exposures", draws[1]["draws"].flatten()),
    ]
    for name, start in pools:
        idx = start[:, None] + steps
        greedy = ledger["token"][idx].eq(ledger["greedy"][idx - 1]).all(-1)
        n0, n12 = offset[start].eq(0), offset[start].eq(12)
        evidence.append(dict(
            pool=name, total=start.numel(), at_0=int(n0.sum()), at_0_greedy=int((n0 & greedy).sum()),
            at_12=int(n12.sum()), at_12_greedy=int((n12 & greedy).sum()),
        ))
    return evidence


def audit_positions(inputs, path, receipt, problem_ids):
    parquet = path / "oracle_error_decomposition.parquet"
    inputs.hash(parquet, receipt["per_position_parquet_sha256"])
    tab = pq.read_table(parquet)
    if tab.num_rows != receipt["per_position_rows"]:
        raise ValueError(f"Unexpected number of position rows in {parquet}")
    position_rows = tab.to_pylist()
    groups = defaultdict(list)
    for row in position_rows:
        if row["attempted"]:
            adjustment = row.get("output_adaptation_margin_error", 0)
            parts = row["projection_margin_error"] + row["dynamics_margin_error"] + adjustment
            if abs(parts - row["total_margin_error"]) >= 1e-4:
                raise ValueError(f"Margin decomposition does not close in {parquet}")
        if row["mode"] in ("O4", "O4_FP32_prefix"):
            groups[(row["arm"], row["seed"], row["anchor"], row["mode"], row["prompt_id"])].append(row)
    for fit in receipt["records"]:
        for offset, values in fit["anchors"].items():
            for mode in ("O4", "O4_FP32_prefix"):
                observed = []
                for prompt in problem_ids:
                    rows = sorted(groups[(fit["arm"], fit["seed"], int(offset), mode, prompt)], key=lambda x: x["depth"])
                    prefix, active = 0, True
                    for row in rows:
                        if bool(row["attempted"]) != active:
                            raise ValueError(f"The free path continued off its archived prefix in {parquet}")
                        if not active:
                            if row["hit"] is not None or row["guessed_token"] is not None:
                                raise ValueError(f"Inactive free position has an unearned label in {parquet}")
                            continue
                        hit = row["reference_token"] == row["guessed_token"]
                        if hit != row["hit"]:
                            raise ValueError(f"Recorded token result disagrees with its hit flag in {parquet}")
                        prefix += hit
                        active = hit and not row["eos_stop"] and not row["censored"]
                    observed.append(prefix)
                if observed != values[mode]["prefix_counts"]:
                    raise ValueError(f"The reported prefix differs from the raw path in {parquet}")
    return position_rows


def all_rows(source_rows, anchor, name, mode):
    return [x for x in source_rows if (x["anchor"], x["arm"], x["mode"]) == (anchor, name, mode)]


def anchor_records(run, arm, at):
    return [r["anchors"][str(at)] for r in run["records"] if r["arm"] == arm]


def relative(delta, baseline):
    return f"{delta / baseline:+.1%}" if baseline else "NA"


def value_interval(delta, ci):
    return f"{delta:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def small_hash_table(inputs, paths):
    return ["| Input | SHA-256 |", "|---|---|"] + [f"| {chr(96)}{path}{chr(96)} | {chr(96)}{inputs.hash(Path(path))}{chr(96)} |" for path in paths]


def risk_table(run, arms, offsets):
    lines = [
        "| Arm | Anchor | Initial prompt-fits | Still at risk by depth | Surviving by depth | Mean prefix |",
        "|---|---:|---:|---|---|---:|",
    ]
    for at in offsets:
        for name in arms:
            o4 = [r["O4"] for r in anchor_records(run, name, at)]
            risk = np.sum([r["per_depth_attempts"] for r in o4], axis=0)
            hits = np.sum([r["per_depth_hits"] for r in o4], axis=0)
            n_base = int(risk[0])
            rtext = "/".join(str(i) for i in risk)
            htext = "/".join(str(i) for i in hits)
            lines.append(f"| {name} | +{at} | {n_base} | {rtext} | {htext} | {mean(r['mean_prefix'] for r in o4):.3f} |")
    return lines


def detailed_historical(run, rows, neighbor):
    out = [
        "# Representation and rollout gap",
        "",
        "The archived rank-128 learned map raised exact-coordinate top-1 at +0 from 29.95% to 67.45%. "
        "Only 2.26 percentage points of advantage remained after one teacher-forced step, and aligned multistep "
        "top-1 fell from 36.81% to 35.24%. Its correct rollout prefix shortened by 0.411 tokens "
        "(paired 95% CI −0.703 to −0.156). The effect concentrates in the GSM8K prompts.",
        "",
        "The sample is the frozen 64-prompt development panel, 32 GSM8K and 32 MBPP. At +0 and +12, each "
        "prompt contributes six prediction positions. At +1 and +13, each supplies five positions and a "
        "verified immediate predecessor. Twelve archived checkpoints across three seeds reproduced the exact "
        "Phase I O1 scores and every O3 prompt prefix. The 95% intervals resample prompts within domain, "
        "conditional on the fit seeds.",
        "",
        "| Anchor | Model | O1 shortlist / full | O2 top-1 | O3 top-1 | O3 normalized latent RMSE | O3 absolute target-margin error | Opposite projection/dynamic signs in O3 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for at in MAIN_ANCHORS:
        for name in ("M0", "M1"):
            fit = anchor_records(run, name, at)
            b = all_rows(rows, at, name, "O3")
            cancellation = mean(r["projection_margin_error"] * r["dynamics_margin_error"] < 0 for r in b)
            vals = [mean(r[mode][key] for r in fit) for mode, key in (
                ("O1", "top1"), ("O1", "full_vocab_top1"), ("O2", "top1"), ("O3", "top1"),
                ("O3", "normalized_latent_rmse"), ("O3", "mean_abs_total_margin_error"),
            )]
            out.append(f"| +{at} | {name} | {vals[0]:.2%} / {vals[1]:.2%} | {vals[2]:.2%} | {vals[3]:.2%} | "
                       f"{vals[4]:.3f} | {vals[5]:.3f} | {cancellation:.1%} |")
    out.extend([
        "",
        "The O3 error in the fixed target-winner versus target-runner margin equals the signed projection error "
        "plus the signed dynamics error. At +0, those terms more often oppose in POD, and POD has lower total "
        "margin error despite larger normalized latent error. This supports partial compensation by its learned "
        "closure on the archived trajectories. A smaller latent error can still misorder the winner.",
        "",
        "| Mode | Anchor | M1 prefix | M0 prefix | Paired tokens [95% CI] | Relative | GSM8K / MBPP tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for b in run["paired"]:
        if (b["arm"], b["control"]) == ("M1", "M0") and b["anchor"] in MAIN_ANCHORS:
            out.append(f"| {b['mode']} | +{b['anchor']} | {b['candidate']:.3f} | {b['baseline']:.3f} | "
                       f"{value_interval(b['delta'], b['ci95_conditional_on_training_seeds'])} | "
                       f"{relative(b['delta'], b['baseline'])} | {b['per_domain_delta']['math']:+.3f} / "
                       f"{b['per_domain_delta']['code']:+.3f} |")
    out.extend([
        "",
        "## Depth and label accounting",
        "",
        "O0 uses the full FP32 readout on the frozen BF16 target states. O1 scores exact coordinates. "
        "O2 resets to each actual state before one step. O3 advances predicted state through the archived tokens. "
        "Those three modes use the same-prefix O0 winner. O4 supplies the first already-verified anchor token "
        "and then feeds back real draft decisions until the first mismatch or EOS on the BF16 trajectory. "
        "The FP32-feedback probe censors continuation if a correct prediction would leave the BF16 archive. "
        "The archive contains two interior FP32/BF16 route differences at +0 and one at +12.",
        "",
        "O4 survival at depth k divides the surviving count by the initial prompt-fit count. "
        "The at-risk count includes only prompts with a valid earlier prefix and no preceding EOS. "
        "Multiple seeds share the same 64 prompts.",
        "",
        *risk_table(run, ("M0", "M1"), MAIN_ANCHORS),
        "",
        "| Anchor | Model | Target shortlist recall | O3 top-1 by target margin quartile low to high |",
        "|---|---|---:|---|",
    ])
    for at in MAIN_ANCHORS:
        for name in ("M0", "M1"):
            values = all_rows(rows, at, name, "O3")
            quartile = [mean(x["hit"] for x in values if x["fp32_margin_quartile"] == q) for q in range(4)]
            out.append(f"| +{at} | {name} | {mean(x['shortlisted'] for x in values):.2%} | "
                       f"{' / '.join(f'{x:.1%}' for x in quartile)} |")
    out += [
        "",
        "The raw Parquet records CE when the target is shortlisted, KL after renormalizing both distributions "
        "to the shortlist, top-5, context length, task domain, margin, chosen tokens, EOS and the active-prefix mask. "
        "An out-of-shortlist winner still counts in the correctness denominator. Base-bank training winner frequencies "
        "are present in the Phase II screen Parquet files.",
        "",
        "## History diagnostic",
        "",
        "The archived training bank has 554,501 BF16 states with width 4,096 and 533,765 legal four-step starts. "
        "An immediate predecessor is present for 528,581 starts. The training ledger includes 549,317 within-trajectory "
        "edges and 451,269 consume the preceding archived greedy winner.",
        "",
        "The distance probe sampled 2,048 query starts and 16,384 reference starts from disjoint trajectories. "
        "It found 1,352 queries across 741 trajectories with at least eight neighbors sharing the next consumed token. "
        "Adding 32 previous coordinates to rerank those neighbors gives the paired successor logit RMSE differences below.",
        "",
        "| Basis | Current-only RMSE | With previous state | Change [trajectory bootstrap 95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for r in neighbor["records"]:
        v = r["logit"]
        out.append(f"| {r['basis']} | {v['current_rmse']:.3f} | {v['with_history_rmse']:.3f} | "
                   f"{value_interval(v['paired_delta'], v['cluster_by_trajectory_ci95'])} |")
    out += [
        "",
        "The nearest-neighbor result concerns this fixed distance on the training archive. The trained history "
        "comparison uses a matched additional capacity control and is reported with the larger-budget fits.",
        "",
        "The historical archive supports six depths at +0/+12 and five at +1/+13. Depths seven and eight and offsets "
        "+4, +32 and +128 require additional archived target states. The initial Phase I 25.5%/41.9% and "
        "42.4%/33.6% observations came from a separate anchor protocol.",
    ]
    return out


def joint_report(cold, warm, comparison, exposure_table, target_audit, targeted_gpu):
    lines = [
        "# Joint dynamics results",
        "",
        "The six-arm cold screen and the nine-arm larger-budget screen completed on one A40. "
        "In those two screens, the strongest new +0 O4 prefix was 1.141 tokens (M3P and H1P), versus 1.375 from Phase I POD-ROM M0. "
        "At +12, H1P reached 0.906, equal to the continued fixed-basis control. No new arm reached the "
        "preregistered 10% relative gain at both anchors even at the point-estimate level. G1 remains unmet.",
        "",
        "Both screens reused the frozen 64-prompt panel, seed 98171 for initialization, and data seed 338202. "
        "The cold matrix sampled 16,384 distinct starts over 500 updates × 128. The second matrix sampled "
        "131,072 starts over 2,048 updates × 128. Its first 16,384 selected starts exactly match the cold "
        "subset and each arm used the same ordered 262,144 exposures. Phase I fitted across 533,765 legal "
        "starts, 2,600 updates × 224 per dynamics seed, and three independent seeds. On the same fit seed, "
        "the frozen M0 benchmark scores 1.375 / 0.859 at +0 / +12. Its three-seed mean is 1.177 / 0.813.",
        "",
        "| Run | Updates × batch per new arm | Distinct / exposures | A40 lock seconds | Fit seconds summed across new arms |",
        "|---|---:|---:|---:|---:|",
    ]
    if targeted_gpu is not None:
        estimates = {
            row["anchor"]: row for row in targeted_gpu["paired"]
            if row["arm"] == "M3P_stratified" and row["control"] == "M3P_uniform" and row["anchor"] in MAIN_ANCHORS
        }
        a, b = (estimates[at] for at in MAIN_ANCHORS)
        lines[3:3] = [
            "",
            f"Targeted replay later raised the prefix over the matched uniform fit by {a['relative']:+.1%} at +0 "
            f"and {b['relative']:+.1%} at +12. Both conditional intervals included zero. The strongest-control "
            "comparisons still fell short of the two-anchor criterion.",
        ]
    for key, run in (("cold", cold), ("warm", warm)):
        path = RAW / NAMES[key]
        lock = int((path / "wall_seconds").read_text().strip())
        fits = [r for r in run["records"] if "fit_seconds" in r]
        sample = run["sampling"][0]
        lines.append(f"| {key} | {run['updates']:,} × {run['batch']} | {sample['distinct_windows']:,} / "
                     f"{sample['exposures']:,} | {lock} | {sum(r['fit_seconds'] for r in fits):.2f} |")
    lines += [
        "",
        "| Arm | Rank | Closure trainable | Basis / head trainable | Total trainable | Online state scalars | +0 / +12 O1 | +0 / +12 O4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for matrix, summary in (("cold", cold), ("warm", warm)):
        for r in summary["records"]:
            if "fit_seconds" not in r:
                continue
            s = r["anchors"]
            r1 = [s[str(k)]["O1"]["top1"] for k in MAIN_ANCHORS]
            r4 = [s[str(k)]["O4"]["mean_prefix"] for k in MAIN_ANCHORS]
            lines.append(f"| {matrix} {r['arm']} | {r['latent_rank']} | {r['closure_parameters']:,} | "
                         f"{r['basis_trainable_parameters']:,} / {r.get('head_trainable_parameters', 0):,} | "
                         f"{r['total_trainable_parameters']:,} | {r['total_online_state_scalars']} | "
                         f"{r1[0]:.2%} / {r1[1]:.2%} | {r4[0]:.3f} / {r4[1]:.3f} |")
    lines += [
        "",
        "The closure counts exclude the 24,704 frozen ridge scalars, the common frozen 9,723,904-value token lookup "
        "and frozen head storage. Rank 128 heads contain 1,048,576 coefficients plus 8,192 offsets. "
        "H0P and H1P have the same extra arithmetic and a shared availability bit. Their 128 versus 160 reported "
        "state scalars exclude that bit. Runtime overhead was not measured for these models.",
        "",
        "## Matched comparisons",
        "",
        "| Matrix | Candidate / control | Anchor | Prefix | Control prefix | Paired tokens [95% CI] | Relative |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    cold_select = {
        ("M3", "M2"), ("M5", "M2"), ("M5J", "M3"), ("M7", "M3"), ("M3", "M0"), ("M5J", "M0"),
    }
    for lhs, rhs in sorted(cold_select):
        for at in MAIN_ANCHORS:
            direct = [r for r in cold["paired"] if (r["mode"], r["arm"], r["control"], r["anchor"]) == ("O4", lhs, rhs, at)]
            reversed_pair = not direct
            candidate = direct or [r for r in cold["paired"] if (
                r["mode"], r["arm"], r["control"], r["anchor"]
            ) == ("O4", rhs, lhs, at)]
            b, = candidate
            actual, base, delta, ci = b["candidate"], b["baseline"], b["delta"], b["ci95_conditional_on_training_seeds"]
            if reversed_pair:
                actual, base, delta, ci = base, actual, -delta, [-ci[1], -ci[0]]
            lines.append(f"| cold | {lhs} / {rhs} | +{at} | {actual:.3f} | {base:.3f} | "
                         f"{value_interval(delta, ci)} | {relative(delta, base)} |")
    for b in comparison["contrasts"]:
        if b["anchor"] in SECONDARY_ANCHORS and b["arm"] != "followup:H1P":
            continue
        lhs = b["arm"].split(":")[1]
        rhs = b["control"].split(":")[1] if not b["control"].startswith("cold:") else "cold M3"
        lines.append(f"| larger | {lhs} / {rhs} | +{b['anchor']} | {b['candidate']:.3f} | {b['comparison']:.3f} | "
                     f"{value_interval(b['delta'], b['ci95'])} | {relative(b['delta'], b['comparison'])} |")
    lines += [
        "",
        "| Candidate | Anchor | Strongest control | Candidate prefix | Control prefix | Paired tokens [95% CI] | Relative |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for name, details in comparison["verdict"].items():
        for at, result in details["anchors"].items():
            best = result["control"]
            b = result["comparisons"][best]
            lines.append(f"| {name} | +{at} | {best} | {b['candidate']:.3f} | {b['comparison']:.3f} | "
                         f"{value_interval(b['delta'], b['ci95'])} | {relative(b['delta'], b['comparison'])} |")
    lines += [
        "",
        "The larger cold M3 run recovered +0.703 and +0.203 tokens over the first M3 at the two anchors. "
        "More distinct windows and more updates changed together. With the same larger pool, warm M3W added "
        "+0.094 and 0.000 tokens over cold M3. M3W beat the balanced frozen-POD continuation at +0, where "
        "the balanced objective had already weakened that control. With rollout weighting, joint M3P added "
        "+0.062 tokens at +0 and lost 0.031 at +12 against the identically initialized fixed-basis M2P.",
        "",
        "M5 and M2 hold the frozen encoder, head, token lookup, trainable closure architecture and update budget fixed. "
        "Dropping ridge removes the frozen affine cost and changes the initial transition. M5J and M3 additionally "
        "match the trainable tied-coordinate count. Their heads may differ after end-to-end training. "
        "M6P allocates almost the same trainable count as M3P (128 fewer parameters) to a rank-63 free shortlist "
        "head update. It folds into the same online head shape and changes the readout rather than the encoder.",
        "",
        "Cold M7 matches rank and the frozen head contract against cold M3, with 428 fewer trainable closure "
        "parameters and 32 extra stored history scalars. H1P versus H0P holds trainable count, warm checkpoint, "
        "available input mask, scoring head, update budget and residual arithmetic fixed. It isolates using the "
        "actual previous 32 coordinates in place of the current 32 coordinates, with extra persisted state for H1P. "
        "Availability is 0/64 at the initial +0/+12 state and 64/64 at +1/+13. After an accepted draft step "
        "the candidate carries its own preceding state along the active prefix. The +12 history contrast "
        "is exactly zero on every paired prompt.",
        "",
        "The equal-state rank-96 plus 32 history route passed a four-update, 16-window CPU integrity smoke. "
        "It has no meaningful fitted comparison to the 128-state POD model. The multi-rank, longer-history, "
        "compact GRU, intermediate-layer and online commit/rollback comparisons remain open. Neither the cold "
        "nor warm rank-128 screen qualifies a reduced-rank or serving claim.",
        "",
        "## At-risk sample sizes",
        "",
        *risk_table(warm, ("M0", "M2L", "M3P", "M6P", "H0P", "H1P"), MAIN_ANCHORS),
        "",
        *risk_table(warm, ("H0P", "H1P"), SECONDARY_ANCHORS),
        "",
        "The discovery-cohort paired intervals condition on one fit seed and 64 distinct prompts. At several "
        "depths there are only a handful of surviving prompts. The mean prefix includes all initial prompts. "
        "No new three-seed full-bank arm or target-verified O5 serving comparison was run.",
        "",
        "## Bounded alternative",
        "",
        "The generic four-step objective allocates similar weight to all archived starts, yet +0 is where the "
        "gap persists and the hardest decisions carry most of the acceptance difference. Nearby archived sequence "
        "offsets are only proxies for the deployment anchor because the training pool includes teacher-forced "
        "continuations. Count a greedy window only when all four consumed tokens match the corresponding "
        "preceding BF16 target winners.",
        "",
        "| Pool | Starts or draws | Offset 0 | Offset 0 four-step greedy | Offset 12 | Offset 12 four-step greedy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e in exposure_table:
        lines.append(f"| {e['pool']} | {e['total']:,} | {e['at_0']:,} | {e['at_0_greedy']:,} | "
                     f"{e['at_12']:,} | {e['at_12_greedy']:,} |")
    repeat = target_audit["paired_sampling"]
    a, b = [repeat["counts"][name]["actual_greedy_offset"] for name in ("uniform", "stratified")]
    lines += [
        "",
        f"The CPU-validated targeted replay keeps the full first pass and {repeat['fixed_common_repeat_positions']:,} "
        "uniform repeat positions in both arms. It substitutes 8,192 repeat positions per offset, resulting in "
        f"{b['0']:,} and {b['12']:,} target-confirmed exposures against {a['0']:,} and {a['12']:,} under uniform replay. "
        "The arms keep all 131,072 distinct windows, 262,144 exposures, 2,048 updates, rank 128, the M3P objective "
        "and the same warm M0 checkpoint. No development prompt occurs in the fit sources by ID or normalized text.",
        "",
        "The GPU experiment compares O4 against the identical uniform warm M3P arm and the exact M0 and "
        "equal-update M2L/P controls. It adds no online inference work. The two warm M3P fits are estimated at "
        "36 s combined. The measured setup and diagnostics imply a 1.5–3 minute A40 lock budget. A useful "
        "+0 and +12 result requires at least 1.513 and 0.997 tokens against the observed strongest controls. "
        "Those targets exceed the best larger-screen fits by 0.372 and 0.091 tokens, respectively.",
        "",
        "A history winner would need one previously committed target row per request and independent temporary "
        "candidate-branch state. After verification, update from the penultimate accepted target row when at least "
        "two were accepted, or from the earlier verified state when only one was accepted. Qualification must use "
        "target verification and exercise reordering, preemption, cache reuse and rollback.",
    ]
    return lines + targeted_report(targeted_gpu)


def verify_targeted(inputs, warm, audit, problem_ids):
    status = TARGET_RUN / "status"
    if not status.exists() or status.read_text().strip() != "passed":
        return None
    run = source_record(inputs, TARGET_RUN)
    if run["paired_sampling"] != audit["paired_sampling"] or run["no_eval_prompt_overlap"] != audit["no_eval_prompt_overlap"]:
        raise ValueError("The measured targeted replay differs from its preregistered CPU audit")
    inputs.hash(RAW / NAMES["warm"] / "summary.json", run["warm_source_summary_sha256"])
    inputs.hash(TARGET_RUN / "ordered_replay_starts.pt", run["paired_draws_file_sha256"])
    audit_positions(inputs, TARGET_RUN, run, problem_ids)
    draws = torch.load(TARGET_RUN / "ordered_replay_starts.pt", weights_only=True, map_location="cpu")
    for label, value in draws.items():
        if tensor_sha(value) != run["paired_sampling"]["counts"][label]["sha256"]:
            raise ValueError(f"Saved {label} order differs from the targeted replay receipt")
    old = next(r for r in warm["records"] if r["arm"] == "M3P")
    arms = {r["arm"]: r for r in run["records"]}
    for key in ("M3P_uniform", "M3P_stratified"):
        r = arms[key]
        fields = ("basis_source_checkpoint_sha256", "verified_warm_start_matches_phase1_prefix_vectors",
                  "closure_parameters", "total_trainable_parameters")
        if any(r[f] != old[f] for f in fields) or r["end_loss"]["update"] != old["end_loss"]["update"]:
            raise ValueError(f"Exposure test changed initialization, parameters or updates for {key}")
        tag = "uniform" if key.endswith("_uniform") else "stratified"
        inputs.hash(TARGET_RUN / tag / "M3P-98171.pt", r["checkpoint_sha256"])
        if tag == "uniform":
            for at in MAIN_ANCHORS:
                if r["anchors"][str(at)]["O4"]["prefix_counts"] != old["anchors"][str(at)]["O4"]["prefix_counts"]:
                    raise ValueError("Uniform O4 re-run did not reproduce the existing primary prefix vectors")
    for name in ("receipt.json", "code_commit.txt", "command.txt", "wall_seconds", "gpu_before.csv", "gpu_after.csv"):
        inputs.hash(TARGET_RUN / name)
    run["measured_wall_seconds"] = int((TARGET_RUN / "wall_seconds").read_text().strip())
    return run


def targeted_report(run):
    if run is None:
        return ["", "The targeted exposure test has a complete CPU protocol audit. The A40 outcome is pending."]
    rows = [
        v for v in run["paired"] if v["arm"] == "M3P_stratified" and v["anchor"] in MAIN_ANCHORS
    ]
    lines = [
        "",
        f"The paired A40 replay completed in {run['measured_wall_seconds']} s. The uniform replay reproduced every "
        "prior M3P O4 prefix at the two primary anchors, on the same seed.",
        "",
        "| Candidate | Control | Anchor | Candidate prefix | Control prefix | Paired tokens [95% CI] | Relative |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| M3P stratified | {r['control']} | +{r['anchor']} | {r['candidate']:.3f} | "
                     f"{r['baseline']:.3f} | {value_interval(r['delta'], r['ci95_conditional_on_training_seeds'])} | "
                     f"{relative(r['delta'], r['baseline'])} |")
    verified = run["meets_offline_point_threshold"]
    criterion = (
        "The targeted replay met the offline point threshold. G1 still requires a matched online acceptance test."
        if verified else "The added exposure fell short of the two-anchor offline point threshold."
    )
    by_anchor = {r["anchor"]: r for r in rows if r["control"] == "M3P_uniform"}
    first, late = (by_anchor[at]["per_domain_delta"] for at in MAIN_ANCHORS)
    lines += [
        "", criterion,
        f"The gains over uniform replay were concentrated in GSM8K. The +0 paired task means were "
        f"{first['math']:+.3f} GSM8K and {first['code']:+.3f} MBPP tokens. The +12 means were "
        f"{late['math']:+.3f} and {late['code']:+.3f}, respectively.",
        "This one-seed development contrast keeps the same serving architecture.", "",
        *risk_table(run, ("M3P_uniform", "M3P_stratified"), MAIN_ANCHORS),
    ]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=OUT)
    args = parser.parse_args()
    reports = args.report_dir
    reports.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    inputs.hash(__file__)
    panel = inputs.json(PANEL)
    selected = panel["selected"]
    if len(selected) != 64 or len({r["id"] for r in selected}) != 64:
        raise ValueError("The primary reports require the frozen 64-prompt panel")
    ids = [r["id"] for r in selected]
    runs = {name: source_record(inputs, RAW / folder) for name, folder in NAMES.items() if name != "comparison"}
    comparison_path = RAW / NAMES["comparison"]
    inputs.passed(comparison_path)
    comparison = inputs.json(comparison_path / "comparison.json")
    for label in ("cold", "warm"):
        digest_key = "followup" if label == "warm" else label
        inputs.hash(RAW / NAMES[label] / "summary.json", comparison[digest_key + "_source_sha256"])
    inputs.hash(PANEL, comparison["development_panel_sha256"])
    inputs.passed(BALANCED_96)
    cpu_r96 = inputs.json(BALANCED_96 / "summary.json")
    cpu = [r for r in cpu_r96["records"] if r["arm"] == "M7R96"]
    if len(cpu) != 1 or cpu[0]["total_online_state_scalars"] != 128 or cpu_r96["updates"] != 4:
        raise ValueError("Equal-state CPU evidence is missing")
    historical, cold, warm = (runs[k] for k in ("history", "cold", "warm"))
    if any(run["frozen_inputs_sha256"] != historical["frozen_inputs_sha256"] for run in (cold, warm)):
        raise ValueError("Historical and screening inputs changed")
    for offset in MAIN_ANCHORS:
        for named, key in (("states_anchor", "states.pt"), ("fp32_labels_anchor", "summary.json")):
            path = prior.BANKS[offset] if key == "states.pt" else prior.EVALS[offset]
            inputs.hash(path, historical["frozen_inputs_sha256"][f"{named}_{offset}"])
    inputs.hash(PANEL, historical["frozen_inputs_sha256"]["development_panel"])
    basis = inputs.json(LEGACY / "summary.json")
    for r in historical["records"]:
        archive = next(t for t in basis["results"] if t["seed"] == r["seed"] and t["sha256"] == r["checkpoint_sha256"])
        inputs.hash(LEGACY / f"{archive['basis']}-{archive['dynamics']}-{archive['seed']}.pt", r["checkpoint_sha256"])
    inputs.hash(LEGACY / "shared.pt", historical["frozen_inputs_sha256"]["phase1_sharing"])
    historical_rows = audit_positions(inputs, RAW / NAMES["history"], historical, ids)
    audit_positions(inputs, RAW / NAMES["cold"], cold, ids)
    audit_positions(inputs, RAW / NAMES["warm"], warm, ids)
    draws = validate_draws(inputs, cold, warm)
    exposures = exposure(inputs, draws, basis)
    neighbor = runs["neighbor"]
    inputs.hash(RAW / NAMES["neighbor"] / "candidate_neighbors.parquet", neighbor["parquet_sha256"])
    a = detailed_historical(historical, historical_rows, neighbor)
    target_audit = source_record(inputs, TARGET_AUDIT)
    if any(target_audit["no_eval_prompt_overlap"][key] for key in (
        "matched_development_ids", "matched_normalized_prompts",
    )):
        raise ValueError("Audit found development prompt leakage")
    targeted_gpu = verify_targeted(inputs, warm, target_audit, ids)
    b = joint_report(cold, warm, comparison, exposures, target_audit, targeted_gpu)
    for lines, labels in ((a, ("history", "neighbor")), (b, ("cold", "warm", "comparison"))):
        anchors = [PANEL, LEGACY / "summary.json"]
        if "warm" in labels:
            anchors.append(TARGET_AUDIT / "summary.json")
            if targeted_gpu is not None:
                anchors.extend(TARGET_RUN / name for name in (
                    "summary.json", "oracle_error_decomposition.parquet", "ordered_replay_starts.pt",
                ))
        for label in labels:
            d = RAW / NAMES[label]
            record = "comparison.json" if label == "comparison" else "summary.json"
            anchors.append(d / record)
            for artifact in ("oracle_error_decomposition.parquet", "candidate_neighbors.parquet", "sampled_starts-98171.pt"):
                if (d / artifact).exists():
                    anchors.append(d / artifact)
        lines += ["", "## Source files", "", *small_hash_table(inputs, anchors),
                  "", "Additional inputs and exact output hashes are in " + chr(96) + "dynamics_evidence.json" + chr(96) + " beside these reports."]
    paths = [
        (reports / "representation_rollout_gap.md", "\n".join(a)),
        (reports / "joint_dynamics_results.md", "\n".join(b)),
    ]
    for path, source in paths:
        text_atomic(path, source)
    save_json(reports / "dynamics_evidence.json", dict(
        input_sha256=inputs.hashes, target_tensor_sha256=historical["frozen_inputs_sha256"],
        outputs_sha256={str(path): file_digest(path) for path, _ in paths},
        window_ids_sha256=basis["window_ids_sha256"], development_prompts=len(ids),
        archive_window_offset_exposure=exposures,
    ))
    print("Generated representation, joint dynamics and exact hash reports", flush=True)


if __name__ == "__main__":
    main()

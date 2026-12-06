"""Reproduce Phase I and screen rank-matched joint representation and dynamics."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter
import traceback

import torch
from torch.nn import functional as F

from benchmarks.next_dynamics import HIDDEN
from benchmarks.paired_rom import file_digest, save_json
from .dynamics_core import (
    ARMS, BASELINE_BUDGET, PROFILES, Coordinates, HeadAdjustment, Transition,
    closure_width, matched_ridge, prepare_coordinates, train,
)
from .dynamics_data import (
    FIT, FULL_WINDOWS, HORIZON, RANK, SEEDS, bank, checkpoint, draw_windows, frozen_development,
    frozen_fits, shared_frozen, tensor_sha,
)
from .dynamics_eval import evaluate, frozen_head, paired, write_parquet

LEGACY = {
    ("POD", "RidgeClosure"): "M0",
    ("LearnedLinear", "RidgeClosure"): "M1",
    ("POD", "PureClosure"): "M0_no_ridge",
    ("OutputMetric", "RidgeClosure"): "M0_output_metric",
}
CONTRACT = dict(
    O0="Frozen FP32 full-head winner and top-two margin on same-prefix archived BF16 normalized final hidden",
    O1="Exact projected coordinates and shortlist head versus O0. Full vocabulary is separately recorded when enabled",
    O2="One-step reset to exact observed state and, where available, the corresponding observed previous state",
    O3="Aligned rollout using observed continuation tokens and FP32 labels at each archived same prefix",
    O4="Free predicted-token feedback with the first input supplied by the archived BF16 target. Stop at the first miss or EOS",
    O4_FP32_prefix="Same-prefix FP32 comparison with censoring when a correct prediction leaves the archived BF16 path",
    loss_labels="Archived target winners at the actual teacher-conditioned states. Outside shortlist contributes no CE and stays in state losses",
    uncertainty="Task-stratified bootstrap over complete prompts, conditional on matched fit seeds",
    margin="Fixed FP32 target winner and FP32 second runner-up. Projected target margin and optional shortlist head adaptation are recorded as additive terms",
    exact_scale="Evaluation latent RMSE standardized by each coordinate RMS on the exact coordinates in that anchor",
    promotion="On each primary anchor both absolute and relative paired O4 prefix gains are reported. >=10% relative on both is necessary",
)


def write_log(path, item):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(item, allow_nan=False) + "\n")


def record_rows(rows, arm, seed):
    return [dict(arm=arm, seed=seed, **row) for row in rows]


@torch.inference_mode()
def evaluate_legacy(fit, seeds, device, embedding, ids, head, anchors, stops, full_vocab, winner_counts):
    records, rows = [], []
    for old in fit["results"]:
        if old["seed"] not in seeds:
            continue
        method = LEGACY[old["basis"], old["dynamics"]]
        frozen = checkpoint(old, device)
        encoder, decoder, origin = (frozen[key] for key in ("encoder", "decoder", "mean"))
        transition = Transition(RANK, embedding.shape[1], HIDDEN, frozen["affine"]).to(device)
        transition.net.load_state_dict(frozen["net"])
        torch.testing.assert_close(head.shortlist @ decoder, frozen["head_weight"], atol=4e-5, rtol=2e-4)
        scores, readouts = evaluate(
            transition, encoder, decoder, origin, embedding, frozen["head_weight"], frozen["head_bias"],
            head, anchors, stops, full_vocab, winner_counts,
        )
        for at in ("0", "12"):
            if scores[at]["O3"]["prefix_counts"] != old["anchors"][at]["prefix_counts"]:
                raise ValueError(f"Legacy prefixes changed for {method} seed {old['seed']} anchor {at}")
            if abs(scores[at]["O1"]["top1"] - old["anchors"][at]["oracle_top1"]) > 1e-6:
                raise ValueError(f"Legacy observation score changed for {method} seed {old['seed']} anchor {at}")
        records.append(dict(
            arm=method, status="passed", seed=old["seed"], rank=RANK,
            total_trainable_parameters=old["closure_parameters"] + old["basis_info"]["gradient_parameters"],
            closure_parameters=old["closure_parameters"], basis_trainable_parameters=old["basis_info"]["gradient_parameters"],
            phase1_fit_seconds=old["fit_seconds"], checkpoint_sha256=old["sha256"], anchors=scores,
        ))
        rows.extend(record_rows(readouts, method, old["seed"]))
        print(f"Reproduced {method} seed {old['seed']}", flush=True)
    if len(records) != len(LEGACY) * len(seeds):
        raise ValueError("The frozen fitted checkpoint grid is incomplete")
    return records, rows


def config_digest(args):
    options = dict(vars(args))
    options["out"] = str(options["out"])
    return hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()


def build_receipt(args, device):
    return dict(
        config_sha256=config_digest(args),
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_code_sha256={
            str(path): file_digest(path) for path in sorted(Path("phase2").glob("dynamics*.py"))
        },
        command=sys.argv,
        torch=torch.__version__,
        cuda_version=torch.version.cuda if device.type == "cuda" else None,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        comparison_head_dtype="float32",
        training_dtype="float32",
        state_archive_dtype="bfloat16",
        contract=CONTRACT,
    )


def prepare(seed, name, fit, states, ledger, selected, embedding, device):
    definition = ARMS[name]
    source = next(r for r in fit["results"] if (
        r["seed"] == seed and r["basis"] == definition.basis and r["dynamics"] == "RidgeClosure"
    ))
    frozen = checkpoint(source, device)
    calibration = selected[:4096]
    basis, scale = prepare_coordinates(frozen, definition, states, calibration)
    coords = Coordinates(basis, scale, frozen["mean"], definition.joint)
    variance = ((states[calibration].float() - coords.mean).square().mean()).clamp_min(1e-6)
    if definition.warm:
        coef, edges = frozen["affine"], None
    elif definition.ridge:
        coef, edges = matched_ridge(states, ledger, selected, coords.matrices()[0].detach(), coords.mean, embedding)
    else:
        coef, edges = None, None
    torch.manual_seed(seed)
    concatenated = 0 if definition.adapter_source else definition.history
    width = closure_width(definition.rank, embedding.shape[1], concatenated)
    transition = Transition(definition.rank, embedding.shape[1], width, coef, definition.history,
                            definition.adapter_source).to(device)
    if definition.warm:
        transition.net.load_state_dict(frozen["net"])
    adjustment = HeadAdjustment(8192, definition.rank, definition.head_rank).to(device) if definition.head_rank else None
    setup = dict(
        basis_init=definition.basis, basis_source_checkpoint_sha256=source["sha256"],
        transition_init="Phase I checkpoint" if definition.warm else "fresh",
        pretrained_transition_updates=fit["updates"] if definition.warm else 0,
        pretrained_transition_checkpoint_sha256=source["sha256"] if definition.warm else None,
        closure_hidden_width=width, closure_parameters=sum(p.numel() for p in transition.parameters()),
        history_adapter_parameters=0 if transition.adapter is None else sum(p.numel() for p in transition.adapter.parameters()),
        head_trainable_parameters=0 if adjustment is None else sum(p.numel() for p in adjustment.parameters()),
        objective_profile=definition.profile,
        basis_trainable_parameters=sum(p.numel() for p in coords.parameters()), matched_ridge_edges=edges,
        frozen_ridge_scope="Phase I complete archive" if definition.warm else ("selected starts" if coef else None),
        ridge_frozen_parameters=0 if coef is None else sum(t.numel() for t in coef),
        embedding_frozen_parameters=embedding.numel(), frozen_shortlist_size=8192,
        coordinate_scale_fixed_min=float(scale.min()), coordinate_scale_fixed_max=float(scale.max()),
        calibration_coordinate_rms_mean=float(((states[calibration].float() - coords.mean) @
                                               coords.matrices()[0].detach()).square().mean().sqrt()),
        normalized_reconstruction_denominator=float(variance), architecture=asdict(definition),
        latent_rank=definition.rank,
        total_online_state_scalars=definition.rank + (0 if definition.adapter_source == "current" else definition.history),
        enables_history_presence_bit=bool(definition.history), online_head_weight_elements=8192 * definition.rank,
    )
    setup["total_trainable_parameters"] = (
        setup["closure_parameters"] + setup["basis_trainable_parameters"] + setup["head_trainable_parameters"]
    )
    if setup["closure_parameters"] - setup["history_adapter_parameters"] > BASELINE_BUDGET:
        raise ValueError("Base closure capacity exceeds the shared budget")
    return coords, transition, adjustment, variance, setup, source


def run_arm(args, out, fit, seed, name, states, ledger, selected, draws, labels, embedding, head,
            anchors, stops, winner_counts):
    if states.is_cuda:
        torch.cuda.reset_peak_memory_stats(states.device)
    t0 = perf_counter()
    coords, transition, adjustment, variance, setup, source = prepare(
        seed, name, fit, states, ledger, selected, embedding, states.device,
    )
    definition = ARMS[name]
    setup["setup_seconds"] = perf_counter() - t0
    centered_bias = F.linear(coords.mean, head.shortlist, head.short_bias)
    with torch.inference_mode():
        encoder, decoder = coords.matrices()
        projected_init = head.shortlist @ decoder
        setup["initial_shortlist_O1"] = {
            str(at): float(head.ids[F.linear((a.later - coords.mean) @ encoder, projected_init, centered_bias)
                                    .argmax(-1)].eq(a.target).float().mean())
            for at, a in anchors.items() if not a.supplemental
        }
        if definition.warm:
            for at, a in anchors.items():
                if a.supplemental:
                    continue
                initial = (a.initial - coords.mean) @ encoder
                previous = (a.previous - coords.mean) @ encoder
                predicted = transition.rollout(initial, embedding[a.consumed], previous, a.known_previous)
                ids = head.ids[F.linear(predicted, projected_init, centered_bias).argmax(-1)]
                prefix = ids.eq(a.target).long().cumprod(1).sum(1).tolist()
                if prefix != source["anchors"][str(at)]["prefix_counts"]:
                    raise ValueError(f"The warm {name} transition changed its Phase I initialization at +{at}")
            setup["verified_warm_start_matches_phase1_prefix_vectors"] = True
    if states.is_cuda:
        setup["cuda_allocated_before_fit_bytes"] = torch.cuda.memory_allocated(states.device)
    write_log(out / "progress.jsonl", dict(arm=name, seed=seed, **setup, event="setup"))
    local_log = []

    def write_progress(row):
        entry = {**row, "event": "update", "arm": name, "seed": seed}
        for key in ("objective", "gradient_norm"):
            if not torch.isfinite(torch.tensor(entry[key])):
                entry[key] = None
        entry["components"] = {k: v if torch.isfinite(torch.tensor(v)) else None for k, v in entry["components"].items()}
        write_log(out / "progress.jsonl", entry)
        local_log.append(entry)

    fit_time = train(
        coords, transition, states, ledger, draws, labels, embedding, head.shortlist,
        centered_bias, variance, write_progress, adjustment=adjustment, profile=definition.profile,
    )
    if states.is_cuda:
        setup["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(states.device)
        setup["fit_gpu_hours"] = fit_time / 3600
    with torch.inference_mode():
        encoder, decoder = coords.matrices()
        gram = coords.basis.T @ coords.basis
        max_gram_error = float((gram - torch.eye(len(gram), device=gram.device)).abs().max())
        if max_gram_error > 3e-4:
            raise ValueError(f"Tied basis lost orthogonality: Gram maximum error {max_gram_error}")
        delta = None if adjustment is None else adjustment()
        fixed_readout = head.shortlist @ decoder
        if delta is not None:
            fixed_readout = fixed_readout + delta
        artifact = out / f"{name}-{seed}.pt"
        temporary = artifact.with_suffix(".pt.part")
        torch.save(dict(
            encoder=encoder.cpu(), decoder=decoder.cpu(), mean=coords.mean.cpu(),
            head_weight=fixed_readout.cpu(), head_bias=centered_bias.cpu(), scale=coords.scale.cpu(),
            net={k: v.cpu() for k, v in transition.net.state_dict().items()},
            history_adapter=None if transition.adapter is None else {
                k: v.cpu() for k, v in transition.adapter.state_dict().items()
            },
            head_adjustment=None if delta is None else delta.cpu(),
            affine=None if transition.coef is None else [transition.coef.cpu(), transition.intercept.cpu()],
            arm=asdict(definition),
            closure_hidden_width=transition.width,
        ), temporary)
        temporary.replace(artifact)
        scores, rows = evaluate(
            transition, encoder, decoder, coords.mean, embedding, fixed_readout, centered_bias,
            head, anchors, stops, args.full_vocab, winner_counts, adjustment=delta,
        )
        singular = torch.linalg.svdvals(encoder)
        calibration = (states[selected[:4096]].float() - coords.mean) @ encoder
        cal_rms = calibration.square().mean(dim=0).sqrt()
    record = dict(
        arm=name, seed=seed, status="passed", **setup, fit_seconds=fit_time,
        coordinate_encoder_condition=float(singular.max() / singular.min()),
        calibration_coordinate_rms_min=float(cal_rms.min()), calibration_coordinate_rms_max=float(cal_rms.max()),
        gram_max_absolute_error=max_gram_error, start_loss=local_log[0], end_loss=local_log[-1],
        checkpoint_sha256=file_digest(artifact), anchors=scores,
    )
    print(f"{name} seed {seed} {fit_time:.1f}s O4 " +
          " ".join(f"+{at}={score['O4']['mean_prefix']:.3f}" for at, score in scores.items()), flush=True)
    return record, record_rows(rows, name, seed)


def report(out, receipt, records, pairs, stage):
    notes = [
        "# Representation and rollout gap",
        "",
        f"Qwen3-8B on the frozen 64-prompt development panel, {stage} stage. The primary offsets are +0 and +12.",
        "The +1 and +13 probes have an observed immediate predecessor and five available prediction positions.",
        "O3 uses archived consumed tokens with same-prefix FP32 labels. O4 feeds back draft predictions against the BF16 target trajectory and stops on the first mismatch or EOS.",
        "",
        "| Arm | Anchor | O1 shortlist top-1 | O1 full vocab top-1 | O2 top-1 | O3 prefix | O4 prefix | Fit seeds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in dict.fromkeys(r["arm"] for r in records):
        fits = [r for r in records if r["arm"] == name and r["status"] == "passed"]
        if not fits:
            continue
        for at in fits[0]["anchors"]:
            scores = [f["anchors"][at] for f in fits]
            full = [s["O1"].get("full_vocab_top1") for s in scores]
            full_cell = f"{mean(full):.2%}" if all(f is not None for f in full) else "NA"
            values = [mean(s[mode][metric] for s in scores) for mode, metric in (
                ("O1", "top1"), ("O2", "top1"), ("O3", "mean_prefix"), ("O4", "mean_prefix"),
            )]
            notes.append(f"| {name} | +{at} | {values[0]:.2%} | {full_cell} | {values[1]:.2%} | "
                         f"{values[2]:.3f} | {values[3]:.3f} | {len(fits)} |")
    notes += [
        "", "Paired intervals resample prompts within each task domain and condition on the fitted seeds.", "",
        "| Mode | Arm | Control | Anchor | Prefix difference | Relative | Conditional 95% interval |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in pairs:
        lo, hi = row["ci95_conditional_on_training_seeds"]
        relative = "NA" if row["relative"] is None else f"{row['relative']:+.1%}"
        notes.append(f"| {row['mode']} | {row['arm']} | {row['control']} | +{row['anchor']} | "
                     f"{row['delta']:+.3f} | {relative} | [{lo:+.3f}, {hi:+.3f}] |")
    if stage == "train":
        notes += ["", "New fits share one fixed draw order per data seed. The projection basis uses tied encoder and decoder, "
                  "fixed coordinate scaling, and QR retraction for trainable bases. Training starts come from the archived teacher-conditioned path."]
    for row in records:
        if row["status"] == "failed":
            notes.extend(("", f"Failed {row['arm']} seed {row['seed']} with {row['error']}"))
    notes.extend(("", "The per-position Parquet file contains data for depth, margin, context, task, shortlist coverage and EOS breakdowns.", ""))
    (out / "representation_rollout_gap.md").write_text("\n".join(notes))
    save_json(out / "summary.json", dict(receipt, records=records, paired=pairs))


def validate(args):
    if args.stage == "train":
        if len(set(args.arms)) != len(args.arms) or not args.arms:
            raise ValueError("Provide distinct training arms")
        if args.updates <= 0 or args.batch <= 0:
            raise ValueError("Provide positive updates and batch")
        if args.windows > FULL_WINDOWS or args.windows < 1 or args.windows > args.updates * args.batch:
            raise ValueError("Budget a full pass over the requested legal windows")
        if args.windows == FULL_WINDOWS and (len(args.seeds) < 3 or args.updates != 2600 or args.batch != 224):
            raise ValueError("Complete-bank fits use at least three Phase I seeds and the verified 2,600-by-224 budget")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Choose unique training seeds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("audit", "reproduce", "train"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, help="Fresh direct-run directory. Defaults to ROM_NEXT_RUN under reproduce/run.sh")
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["M2", "M3", "M4", "M5", "M7"])
    p.add_argument("--full-vocab", action="store_true")
    p.add_argument("--windows", type=int, default=16384)
    p.add_argument("--updates", type=int, default=500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--data-seed-base", type=int, default=240031)
    args = p.parse_args()
    validate(args)
    env_out = os.environ.get("ROM_NEXT_RUN")
    managed = bool(env_out)
    if managed and args.out is not None and args.out.resolve() != Path(env_out).resolve():
        p.error("--out must agree with ROM_NEXT_RUN when the run wrapper is active")
    if not managed and args.out is None:
        p.error("Supply --out for a direct run")
    args.out = Path(env_out).resolve() if managed else args.out.resolve()
    out = args.out
    raw = Path.cwd().resolve() / "results" / "raw"
    if not out.is_relative_to(raw) or out == raw:
        raise ValueError("Write fresh results under this Phase II worktree results/raw")
    status = out / "status"
    if managed:
        if status.read_text().strip() != "running" or any((out / name).exists() for name in (
            "receipt.json", "summary.json", "oracle_error_decomposition.parquet", "progress.jsonl",
        )):
            raise ValueError("The wrapper must provide a fresh running directory")
    else:
        out.mkdir(parents=True)
        status.write_text("running\n")
    try:
        passed = execute(args, out)
    except BaseException:
        if not managed:
            status.write_text("failed\n")
        raise
    if not managed:
        status.write_text("passed\n" if passed else "partial_failure\n")
    if not passed:
        raise SystemExit(1)


def execute(args, out):
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    receipt = build_receipt(args, device)
    fit = frozen_fits()
    winner_counts = None
    if args.stage in {"audit", "train"}:
        setup_start = perf_counter()
        states, ledger, legal, receipt["bank"] = bank(device, fit)
        receipt["bank_load_and_verify_seconds"] = perf_counter() - setup_start
        save_json(out / "receipt.json", receipt)
        if args.stage == "audit":
            print(json.dumps(receipt["bank"], indent=2), flush=True)
            return True
    anchors, stops, sources = frozen_development(device)
    embedding, ids = shared_frozen(device)
    head = frozen_head(ids)
    receipt["frozen_inputs_sha256"] = {
        **sources, **head.sources,
        "phase1_fits": file_digest(FIT / "summary.json"),
        "phase1_sharing": file_digest(FIT / "shared.pt"),
        "shortlist_ids": tensor_sha(ids),
        "embedding_lookup": tensor_sha(embedding),
        "full_lm_head_storage": tensor_sha(head.weight.view(torch.uint8)),
    }
    receipt["frozen_target_vocab_size"] = len(head.weight)
    receipt["archive_fp32_interior_path_disagreements"] = {
        str(at): int(anchor.target[:, :-1].ne(anchor.consumed[:, 1:]).sum()) for at, anchor in anchors.items()
    }
    receipt["full_vocab_o1_evaluated"] = args.full_vocab
    if args.stage == "train":
        winner_counts = ledger["greedy"].bincount(minlength=len(head.weight))
    records, rows = evaluate_legacy(fit, args.seeds, device, embedding, ids, head, anchors, stops, args.full_vocab,
                                    winner_counts)
    comparisons = [("M1", "M0"), ("M0_no_ridge", "M0"), ("M0_output_metric", "M0")]
    if args.stage == "train":
        labels = head.local[ledger["greedy"]]
        receipt.update(objective_profiles={ARMS[name].profile: PROFILES[ARMS[name].profile] for name in args.arms},
                       normalized_ce_divisor="ln(8192)", optimization_depth_weights="1/sqrt(k), normalized except legacy",
                       selected_windows_per_seed=args.windows, updates=args.updates, batch=args.batch, horizon=HORIZON,
                       target_label_shortlist_coverage=float(labels.ne(-100).float().mean()), sampling=[])
        for seed in args.seeds:
            data_seed = args.data_seed_base + seed
            selected_cpu, draws_cpu = draw_windows(legal, args.windows, args.updates, args.batch, data_seed)
            sampled = out / f"sampled_starts-{seed}.pt"
            torch.save(dict(selected=selected_cpu, draws=draws_cpu), sampled)
            selected, draws = selected_cpu.to(device), draws_cpu.to(device)
            receipt["sampling"].append(dict(
                initialization_seed=seed, data_seed=data_seed, distinct_windows=len(selected), exposures=draws.numel(),
                selected_starts_sha256=tensor_sha(selected_cpu), ordered_start_draws_sha256=tensor_sha(draws_cpu),
                sampled_starts_file_sha256=file_digest(sampled),
            ))
            for name in args.arms:
                try:
                    record, readouts = run_arm(args, out, fit, seed, name, states, ledger, selected, draws, labels,
                                               embedding, head, anchors, stops, winner_counts)
                    rows.extend(readouts)
                except (RuntimeError, ValueError, AssertionError, FloatingPointError) as error:
                    record = dict(arm=name, seed=seed, status="failed", error=str(error), traceback=traceback.format_exc())
                    print(record["traceback"], file=sys.stderr, flush=True)
                records.append(record)
                write_log(out / "progress.jsonl", {**record, "event": "result"})
        comparisons += [(a, b) for a in args.arms for b in ("M0", "M0_no_ridge", "M1", "M2", "M5") if a != b]
        comparisons += [(a, "M3") for a in args.arms if a in ("M5J", "M7", "M7R96")]
        comparisons += [
            ("M2W", "M2L"), ("M3W", "M2W"), ("M3W", "M3"),
            ("M2P", "M2L"), ("M2P", "M2W"), ("M3P", "M3W"), ("M3P", "M2P"),
            ("M6P", "M3P"), ("M6P", "M2P"), ("H0P", "M2P"), ("H1P", "M2P"), ("H1P", "H0P"),
        ]
    pairs = paired(records, anchors, comparisons, "O4") + paired(records, anchors, [("M1", "M0")], "O3")
    parquet = out / "oracle_error_decomposition.parquet"
    write_parquet(parquet, rows)
    receipt["per_position_rows"] = len(rows)
    receipt["per_position_parquet_sha256"] = file_digest(parquet)
    report(out, receipt, records, pairs, args.stage)
    save_json(out / "receipt.json", receipt)
    return all(r["status"] == "passed" for r in records)


if __name__ == "__main__":
    main()

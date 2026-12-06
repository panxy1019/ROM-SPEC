"""Train and score matched Block-ROM and recurrent drafters on archived target states."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import json
import os

import torch

from benchmarks.paired_rom import file_digest, save_json, sha256
from benchmarks.upgrade_external_dense import save_tensor
from phase2.block_data import (
    data_receipt,
    development_panels,
    draw_windows,
    legal_starts,
    load_verified_assets,
    make_affine,
    pod_checkpoint,
    project_bank,
    projection,
    teacher_alignment,
    training_bank,
)
from phase2.block_metrics import evaluate, paired_results, timing
from phase2.block_model import ARMS, WARM_ARMS, BlockDrafter, draft_objective


def train(model, data, draws, args, checkpoint_file, fingerprint, resume_file):
    latent, ledger, indices = data
    device = latent.device
    trained_parameters = [p for p in model.parameters() if p.requires_grad]
    with_training = torch.optim.AdamW(trained_parameters, lr=.0008, fused=True)
    steps_start = 0
    total_seconds = 0.0
    phase_valid = torch.zeros(model.horizon, dtype=torch.long, device=device)
    phase_eligible = torch.zeros_like(phase_valid)
    phase_shortlist = torch.zeros_like(phase_valid)
    if resume_file is not None:
        prior = torch.load(resume_file, map_location=device, weights_only=True)
        if prior["fingerprint"] != fingerprint:
            raise ValueError(f"Resume configuration or data changed: {resume_file}")
        model.load_state_dict(prior["model"])
        with_training.load_state_dict(prior["optimizer"])
        steps_start = prior["step"]
        total_seconds = prior["fit_seconds"]
        phase_valid = prior["archived_valid"]
        phase_eligible = prior["conditional_valid"]
        phase_shortlist = prior["shortlist_covered"]
        last_loss = prior["loss"]

    hs = torch.arange(1, model.horizon + 1, device=device)
    weights = hs.float().rsqrt()[None]
    torch.cuda.synchronize()
    start_time = perf_counter()
    for step in range(steps_start, len(draws)):
        start = draws[step]
        positions = start[:, None] + hs
        anchor = ledger["greedy"][start]
        target = ledger["greedy"][positions]
        expected = indices[target]
        stored = teacher_alignment(ledger["token"], ledger["greedy"], positions)
        actual = model(latent[start], anchor, collect=True)
        loss, aligned = draft_objective(
            model.arm, actual, target, expected, latent[positions], stored, weights,
        )
        with_training.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained_parameters, 2)
        with_training.step()
        if step + 1 == int(.7 * len(draws)):
            with_training.param_groups[0]["lr"] *= .35

        phase_valid += stored.sum(dim=0)
        phase_eligible += aligned.sum(dim=0)
        phase_shortlist += (aligned & expected.ne(-100)).sum(dim=0)
        if (step + 1) % args.checkpoint_interval == 0 or step + 1 == len(draws):
            last_loss = float(loss.detach())
            if not torch.isfinite(loss).item():
                raise ValueError(f"The {model.arm} fit diverged at step {step + 1}")
            total_seconds += perf_counter() - start_time
            save_tensor(checkpoint_file, dict(
                fingerprint=fingerprint, step=step + 1, model=model.state_dict(),
                optimizer=with_training.state_dict(), fit_seconds=total_seconds, loss=last_loss,
                archived_valid=phase_valid, conditional_valid=phase_eligible, shortlist_covered=phase_shortlist,
            ))
            start_time = perf_counter()
    return dict(
        fit_seconds=total_seconds, final_loss=last_loss, steps=len(draws), batch=draws.shape[1],
        archived_valid_draws_by_horizon=phase_valid.tolist(),
        self_conditioning_valid_draws_by_horizon=phase_eligible.tolist(),
        shortlist_ce_draws_by_horizon=phase_shortlist.tolist(),
    )


def tensor_nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def scores_and_timing(model, basis, panels, args, record):
    dtype = torch.bfloat16
    record["shortlist_fp32_diagnostic"] = evaluate(model, basis, panels, "shortlist")
    deployed = deepcopy(model).eval()
    with torch.inference_mode():
        deployed.pack_head()
    deployed.to(dtype=dtype)
    record["shortlist"] = evaluate(deployed, basis, panels, "shortlist")
    record["storage_bytes"] = dict(
        inference_bf16_parameters=sum(tensor_nbytes(p) for p in deployed.parameters()),
        inference_head=sum(tensor_nbytes(t) for t in (
            deployed.head_weight, deployed.head_bias, deployed.warm_head_weight, deployed.warm_head_bias
        ) if t is not None),
        inferred_projector_float32=sum(tensor_nbytes(t) for t in (basis.encoder, basis.center)),
        inference_token_lookup=tensor_nbytes(deployed.embedding),
        inference_shortlist_ids=tensor_nbytes(deployed.shortlist),
        inference_frozen_affine=sum(
            tensor_nbytes(t) for t in (deployed.affine_weight, deployed.affine_bias) if t is not None
        ),
        persistent_request_hidden_history=0,
    )
    record["storage_bytes"]["inference_total_extra"] = sum(record["storage_bytes"].values())
    if args.timing_rounds:
        record["timing"] = timing(
            deployed, basis, panels[0], args.timing_batches, args.timing_rounds,
            profile_launches=not args.no_launch_profile,
        )
        mean_prefix = sum(e["mean_free_prefix"] for e in record["shortlist"].values()) / len(panels)
        for batch in record["timing"].values():
            batch["draft_us_per_estimated_committed_token"] = batch["median_gpu_us"] / (batch["batch"] * (mean_prefix + 1))
    if args.full_head:
        if model.learned_readout:
            record["full_vocabulary"] = dict(status="undefined", reason="B5 learned only shortlist token IDs")
        else:
            with torch.inference_mode():
                deployed.pack_head(tuple(t.to(dtype) for t in basis.full_head))
            record["full_vocabulary"] = evaluate(deployed, basis, panels, "full")
            record["storage_bytes"]["optional_full_vocabulary_head"] = sum(
                tensor_nbytes(t) for t in (deployed.head_weight, deployed.head_bias)
            )
    return record


def make_model(arm, rank, horizon, embedding, shortlist, basis, affine, warm_state=None):
    return BlockDrafter(
        arm, rank, horizon, embedding, shortlist, basis.weight, basis.bias, affine, warm_state,
    ).to(device=embedding.device)


def begin_receipt(args, out, summary, checks, shared, bank, panels, checkpoint_sha):
    source = {
        path.name: file_digest(path) for path in Path(__file__).parent.glob("block_*.py")
        if path.name not in ("block_checks.py", "block_report.py")
    }
    data = data_receipt(summary, checks, shared, checkpoint_sha, bank, panels)
    config = {k: v for k, v in vars(args).items() if k != "resume_from"}
    protocol = dict(
        config=config, source_sha256=source, data=data,
        proposed_unknown_tokens="K after one already known target-greedy anchor",
        labels="Archived native BF16 target winners on the common greedy trajectory",
        alignments="Greedy-consistent archive prefix and any consumed prediction prefix must agree",
        shortlist_coverage="CE masks uncovered labels, scoring counts them as misses",
        inference_dtype="BF16", input_projector_dtype="FP32",
        precision_diagnostic="FP32 computation with the same BF16 trajectory labels",
        training_dtype="FP32", projected_head="Target head times stored POD decoder, materialized once",
        timing_scope="Standalone eager draft from captured hidden state to proposal IDs",
        target_verification_timing=None,
        device=torch.cuda.get_device_name(), torch_version=torch.__version__, torch_cuda=torch.version.cuda,
    )
    save_json(out / "protocol.json", protocol)
    return sha256(json.dumps(protocol, sort_keys=True).encode())


def run(args):
    out = Path(os.environ["ROM_NEXT_RUN"]).resolve()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    begin = perf_counter()
    summary, checks, shared = load_verified_assets()
    frozen, checkpoint_sha = pod_checkpoint(summary)
    bank = training_bank(device, summary)
    states, ledger, _, _ = bank
    panels = development_panels(device)
    identity = begin_receipt(args, out, summary, checks, shared, bank, panels, checkpoint_sha)
    del bank
    embedding = shared["embedding"].to(device)
    shortlist = shared["shortlist"].to(device)
    shortlist_index = torch.full((len(embedding),), -100, dtype=torch.long, device=device)
    shortlist_index[shortlist] = torch.arange(len(shortlist), device=device)
    records = []
    setup_seconds = perf_counter() - begin

    for rank in args.ranks:
        basis = projection(frozen, rank, device, with_full_head=args.full_head)
        latent = project_bank(states, basis)
        affine = make_affine(latent, ledger, frozen, embedding, basis)
        rank_file = out / f"rank{rank}-shared.pt"
        save_tensor(rank_file, dict(
            encoder=basis.encoder.cpu(), decoder=basis.decoder.cpu(), center=basis.center.cpu(),
            projected_weight=basis.weight.cpu(), projected_bias=basis.bias.cpu(), shortlist=shortlist.cpu(),
            affine=[value.cpu() for value in affine], source_embedding_path="Phase I full-bank shared.pt",
            source_embedding_sha256=checks["fit_shared_sha256"],
        ))
        rank_sha = file_digest(rank_file)
        for horizon in args.horizons:
            window_horizon = args.window_horizon or horizon
            starts = legal_starts(ledger["seq"], window_horizon)
            for seed in args.seeds:
                batch_order = draw_windows(starts, args.steps, args.batch, seed, args.window_limit)
                order_hash = sha256(batch_order.numpy().tobytes())
                unique = int(batch_order.unique().numel())
                draws = batch_order.to(device)
                arms = list(args.arms)
                if rank == 128:
                    arms.extend(args.warm_arms)
                if args.historical_control and rank == 128 and seed in summary["seeds"]:
                    arms.append("B0-phase1")
                for arm in arms:
                    torch.manual_seed(seed)
                    torch.cuda.reset_peak_memory_stats()
                    model = make_model(arm, rank, horizon, embedding, shortlist, basis, affine,
                                       warm_state=frozen["net"] if arm in WARM_ARMS else None)
                    calls = horizon if model.recurrent else 1 + int(model.warm or arm in ("B3", "B4"))
                    prefix = f"{arm}-r{rank}-k{horizon}-s{seed}"
                    final = out / f"{prefix}.pt"
                    partial = out / f"{prefix}-progress.pt"
                    prior = args.resume_from / partial.name if args.resume_from is not None else None
                    prior = prior if prior is not None and prior.exists() else None
                    record = dict(
                        arm=arm, rank=rank, horizon=horizon, seed=seed, windows_order_sha256=order_hash,
                        unique_window_draws=unique, window_horizon=window_horizon,
                        projected_vocabulary_head=not model.learned_readout,
                        learned_readout_rank=model.head_rank if model.learned_readout else None,
                        logical_head_calls_per_round=calls, logical_transition_stages=calls,
                        closure_widths=model.widths, parameter_budget=model.budget,
                        warm_anchor_source_sha256=checkpoint_sha if model.warm else None,
                        frozen_network_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                        gradient_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        independent_vocabulary_head_parameters=sum(
                            p.numel() for name, p in model.named_parameters() if name.startswith("free_")
                        ),
                        rank_shared_sha256=rank_sha,
                    )
                    record["closure_parameters"] = (
                        record["gradient_parameters"] - record["independent_vocabulary_head_parameters"]
                    )
                    if arm == "B0-phase1":
                        source, checkpoint_source = pod_checkpoint(summary, seed)
                        torch.testing.assert_close(source["encoder"], frozen["encoder"], atol=0, rtol=0)
                        model.first.load_state_dict(source["net"])
                        record.update(training_status="frozen Phase I checkpoint", source_sha256=checkpoint_source,
                                      windows_order_sha256=None, unique_window_draws=None)
                    else:
                        record.update(train(model, (latent, ledger, shortlist_index), draws, args, partial,
                                            sha256(f"{identity}/{prefix}/{order_hash}".encode()), prior))
                        record.update(training_status="new matched training",
                                      training_peak_cuda_bytes=torch.cuda.max_memory_allocated())
                    save_tensor(final, dict(
                        arm=arm, rank=rank, horizon=horizon, seed=seed,
                        frame=f"rank{rank}-shared.pt", frame_sha256=rank_sha, state=model.state_dict(),
                    ))
                    record["checkpoint_sha256"] = file_digest(final)
                    record["checkpoint_bytes"] = final.stat().st_size
                    model.eval()
                    scores_and_timing(model, basis, panels, args, record)
                    records.append(record)
                    if partial.exists():
                        partial.unlink()
                    progress = dict(setup_seconds=setup_seconds, execution_seconds=perf_counter() - begin,
                                    records=records, paired=paired_results(records))
                    save_json(out / "summary.json", progress)
                    print(prefix, record["training_status"],
                          [round(p["mean_free_prefix"], 4) for p in record["shortlist"].values()],
                          "A40 µs", {k: round(v["median_gpu_us"], 1) for k, v in record.get("timing", {}).items()},
                          flush=True)
        del latent, basis, affine


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", nargs="+", type=int, choices=(64, 128), default=[128])
    parser.add_argument("--horizons", nargs="+", type=int, choices=(2, 4, 6), default=[4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[98171])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--warm-arms", nargs="+", choices=WARM_ARMS, default=[])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--window-limit", type=int, default=None)
    parser.add_argument("--window-horizon", type=int, choices=(2, 4, 6),
                        help="Use the legal draw IDs of a longer horizon for a matched shorter fit")
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    parser.add_argument("--timing-rounds", type=int, default=80)
    parser.add_argument("--timing-batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--no-launch-profile", action="store_true")
    parser.add_argument("--historical-control", action="store_true")
    parser.add_argument("--full-head", action="store_true")
    parser.add_argument("--resume-from", type=Path, default=None)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.checkpoint_interval, *args.timing_batches) < 1:
        parser.error("Steps, batch sizes and checkpoint interval must be positive")
    if args.timing_rounds < 0 or (args.window_limit is not None and args.window_limit < 1):
        parser.error("Timing rounds must be nonnegative and the optional window limit must be positive")
    if args.window_horizon is not None and args.window_horizon < max(args.horizons):
        parser.error("The draw horizon must cover all fitted horizons")
    if args.warm_arms and 128 not in args.ranks:
        parser.error("The Phase I warm first step is available only at rank 128")
    return args


if __name__ == "__main__":
    run(parse_args())

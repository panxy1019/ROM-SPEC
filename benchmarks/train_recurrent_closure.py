"""Compare a rank-sized latent recurrence against the scaled Markov ROM."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.draft_potential import aligned_ranks, describe
from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows, run
from benchmarks.train_history_closure import read_bank
from src.recurrent_closure import AnchoredROM, AttentiveHistoryROM, LatentHistoryROM, RecurrentROM
from src.rom import ROMSpec


def prefix_objective(logits, labels, aligned, previous):
    valid = labels.ge(0)
    labels = labels.masked_fill(~valid, -100)
    weight = 1.0 + aligned * 1.5
    cross_entropy = F.cross_entropy(logits, labels, ignore_index=-100, reduction="none")
    cross_entropy = (cross_entropy * weight).sum() / (weight * valid).sum().clamp_min(1)

    top, choices = logits.detach().topk(3, dim=-1)
    gold = logits.gather(-1, labels.clamp_min(0)[:, None]).flatten()
    eligible = choices[:, :2].eq(labels[:, None]).any(dim=-1)
    second_rival = torch.where(eligible, top[:, 2], top[:, 1])
    survival = previous * valid * torch.sigmoid((gold - second_rival) / 1.25)
    return cross_entropy, survival


def train(base, candidate, args):
    device = base.basis.device
    bank = read_bank(base, device)
    z, tokens, labels, seq = (bank[key] for key in ("z", "token", "greedy", "seq"))
    ids = base.shortlist_ids(size=8192)
    weight, bias = base._head(ids)
    vocab = torch.full((len(base.head_weight),), -100, dtype=torch.long, device=device)
    vocab[ids] = torch.arange(len(ids), device=device)
    valid = (seq[:-args.horizon] == seq[args.horizon:]).nonzero(as_tuple=True)[0]
    alignment_depth = args.horizon if args.full_aligned_horizon else 4
    aligned = torch.stack([tokens[valid + i + 1].eq(labels[valid + i]) for i in range(alignment_depth)], dim=1)
    aligned_starts = valid[aligned.all(dim=1)]
    if len(aligned_starts) < args.batch_size:
        raise ValueError("Insufficient greedy-aligned starts in the training bank")

    candidate.requires_grad_(True)
    candidate.residual.requires_grad_(args.joint_closure)
    exact_history = hasattr(candidate, "seed_memory")
    attentive = isinstance(candidate, AttentiveHistoryROM)
    if attentive:
        sample = z[::64].float().abs().flatten()
        candidate.config["latent_recurrence"]["latent_clip"] = max(16.0, 4 * float(sample.quantile(0.999)))

    residual = set(candidate.residual.parameters())
    parameters = [param for param in candidate.parameters() if param.requires_grad]
    groups = [{"params": [param for param in parameters if param not in residual], "lr": .0006 if attentive else .0018}]
    if args.joint_closure:
        groups.append({"params": list(candidate.residual.parameters()), "lr": .00004 if attentive else .0001})
    optimizer = torch.optim.AdamW(groups)
    torch.set_float32_matmul_precision("high")
    history = []
    rejected = 0
    for iteration in range(args.steps):
        aligned_count = round(args.batch_size * args.aligned_fraction)
        pick = torch.cat((
            valid[torch.randint(len(valid), (args.batch_size - aligned_count,), device=device)],
            aligned_starts[torch.randint(len(aligned_starts), (aligned_count,), device=device)],
        ))
        current = z[pick].float()
        memory = candidate.seed_memory(z, seq, pick) if exact_history else current.tanh()
        alive = torch.ones_like(pick, dtype=torch.bool)
        survival = torch.ones_like(pick, dtype=torch.float32)
        loss = 0.0
        for depth in range(1, args.horizon + 1):
            consumed = tokens[pick + depth]
            alive = alive & consumed.eq(labels[pick + depth - 1])
            current, memory = candidate._advance(current, memory, consumed)
            target = vocab[labels[pick + depth]]
            logits = F.linear(current, weight, bias)
            ce, survival = prefix_objective(logits, target, alive, survival)
            latent = F.mse_loss(current, z[pick + depth].float())
            loss = loss + (ce + 0.10 * latent - 0.40 * survival.mean()) / depth ** 0.5
        optimizer.zero_grad(set_to_none=True)
        if not bool(torch.isfinite(loss).detach()):
            rejected += 1
            continue
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(parameters, 2.0)
        if not bool(gradient.isfinite()):
            rejected += 1
            continue
        optimizer.step()
        if iteration == int(args.steps * 0.75):
            for group in optimizer.param_groups:
                group["lr"] *= 0.3
        if iteration % 200 == 0 or iteration == args.steps - 1:
            history.append({"step": iteration, "loss": float(loss.detach())})
            print(history[-1], flush=True)

    torch.set_float32_matmul_precision("highest")
    candidate.config["latent_recurrence"].update(
        fit_rows=len(z), fit_anchors=len(valid), greedy_aligned_anchors=len(aligned_starts),
        alignment_depth=alignment_depth, aligned_fraction=args.aligned_fraction,
        steps=args.steps, horizon=args.horizon, seed=args.seed, joint_closure=args.joint_closure,
        rejected_nonfinite_updates=rejected,
    )
    if not all(bool(param.isfinite().all()) for param in parameters):
        raise ValueError("The recurrent closure has nonfinite weights")
    candidate.save(args.output)
    return history


def evaluate(base, recurrence, source):
    bank = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    ranks = (1, 2, 4, 8, 16)
    result = []
    initializer = None
    baseline = "on-policy" if base.config.get("on_policy_fraction") else "scaled"
    if hasattr(recurrence, 'seed_memory'):
        with torch.inference_mode():
            latent = torch.cat([recurrence.encode(rows) for rows in bank["final"].split(256)])

        def initializer(anchors):
            memory = recurrence.seed_memory(latent, bank["seq"], anchors)
            return recurrence.initial_state(bank["final"][anchors], ema=memory)

    for split in (1, 2):
        indices = choose_windows(bank, split, 6, 160)
        for name, rom, start in ((baseline, base, None), (recurrence.config["latent_recurrence"]["kind"], recurrence, initializer)):
            ranks_observed, _ = aligned_ranks(rom, bank, indices, 6, 8192, ranks, initializer=start)
            row = dict(split=split, model=name, unbounded_top_k=describe(ranks_observed, ranks),
                       width_four=run(rom, bank, indices, 6, 4, 6.0, 8192, initializer=start))
            result.append(row)
            print(split, name, row["width_four"]["matched_mean"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/qwen-recurrent.pt"))
    parser.add_argument("--report", type=Path, default=Path("results/qwen-recurrent-pilot.json"))
    models = {
        "gru": RecurrentROM, "fixed-anchor": AnchoredROM, "exact-latent-history": LatentHistoryROM, "exact-latent-attention": AttentiveHistoryROM,
    }
    parser.add_argument("--kind", choices=tuple(models), default="gru")
    parser.add_argument("--joint-closure", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--aligned-fraction", type=float, default=0.5)
    parser.add_argument("--full-aligned-horizon", action="store_true")
    parser.add_argument("--seed", type=int, default=73821)
    args = parser.parse_args()
    if (args.train_only and args.evaluate_only or min(args.steps, args.batch_size) < 1 or args.horizon < 4
            or not 0 < args.aligned_fraction <= 1):
        parser.error("Use one optional phase and a valid training budget")
    model_type = models[args.kind]
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if not args.evaluate_only:
        base = ROMSpec.load(args.base, device="cuda", dtype=torch.float32)
        recurrent = model_type.initialize(base)
        losses = train(base, recurrent, args)
        save_json(args.report, {
            "base_sha256": file_digest(args.base), "recurrent_sha256": file_digest(args.output),
            "training": losses, "config": recurrent.config["latent_recurrence"],
        })
    if not args.train_only:
        base = ROMSpec.load(args.base, dtype=torch.float32)
        recurrent = model_type.load(args.output, dtype=torch.float32)
        with args.report.open() as stream:
            report = json.load(stream)
        if report["base_sha256"] != file_digest(args.base) or report["recurrent_sha256"] != file_digest(args.output):
            raise ValueError("Evaluation archives do not match the training report")
        report["evaluation"] = evaluate(base, recurrent, Path("artifacts/qwen-states.pt"))
        save_json(args.report, report)


if __name__ == "__main__":
    main()

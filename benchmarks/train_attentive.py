"""Train the optional 48-slot attentive closure on compressed fit-only Qwen rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from src.attentive import AttentiveMap
from src.rom import ROMSpec


CAPACITY = 48


@dataclass
class Bank:
    z: Tensor
    token: Tensor
    greedy: Tensor
    sequence: Tensor


def past_memory(bank: Bank, starts: Tensor, capacity: int = CAPACITY) -> tuple[Tensor, Tensor, Tensor]:
    """Read transitions ending at or before the anchor and belonging to its sequence."""
    offsets = torch.arange(capacity, 0, -1, device=starts.device)
    source = starts[:, None] - offsets
    rows = source.clamp_min(0)
    valid = source.ge(0) & bank.sequence[rows].eq(bank.sequence[starts, None])
    ids = bank.token[rows + 1].masked_fill(~valid, -1)
    keys = F.normalize(bank.z[rows].float(), dim=-1).masked_fill(~valid[..., None], 0)
    values = bank.z[rows + 1].float().masked_fill(~valid[..., None], 0)
    return keys, ids, values


def valid_anchors(bank: Bank, horizon: int) -> Tensor:
    if horizon < 1 or len(bank.z) <= horizon:
        raise ValueError("not enough rows for the requested training horizon")
    return bank.sequence[:-horizon].eq(bank.sequence[horizon:]).nonzero(as_tuple=True)[0]


@torch.no_grad()
def load_bank(rom: ROMSpec, states_path: Path, extras: list[Path], basis_source: Path) -> Bank:
    original = torch.load(basis_source, map_location="cpu", mmap=True, weights_only=True)["state"]
    for key in ("basis", "center", "feature_scale", "latent_scale"):
        if not torch.equal(original[key], getattr(rom, key).detach().cpu()):
            raise ValueError("scaled ROM basis differs from the extra bank encoder")
    del original
    device = rom.basis.device
    original = torch.load(states_path, map_location="cpu", mmap=True, weights_only=True)
    if rom.requires_middle:
        raise ValueError("the optional Qwen scaled bank expects final-only POD")
    fit = original["split"].eq(0)
    fit_rows = original["final"][fit]
    latent = [torch.cat([rom.encode(part.to(device)).half() for part in fit_rows.split(256)])]
    token = [original["token"][fit].to(device=device, dtype=torch.long)]
    label = [original["greedy"][fit].to(device=device, dtype=torch.long)]
    seq = [original["seq"][fit].to(device=device, dtype=torch.long)]
    del original, fit_rows

    # Remap sequence IDs by partition so unrelated shards cannot share history.
    following = int(seq[0].amax().item()) + 1
    for path in extras:
        data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if "split" in data and not data["split"].eq(0).all():
            raise ValueError(f"non-fit rows in {path}")
        ids = data["seq"].long()
        intervals = ids.unique_consecutive()
        if intervals.unique().numel() != intervals.numel():
            raise ValueError(f"non-contiguous sequence ID in {path}")
        if data["z"].shape != (len(ids), rom.rank):
            raise ValueError(f"invalid compressed rows in {path}")
        if data["token"].shape != ids.shape or data["greedy"].shape != ids.shape:
            raise ValueError(f"unaligned recorded tokens in {path}")
        latent.append(data["z"].to(device=device, dtype=torch.float16))
        token.append(data["token"].to(device=device, dtype=torch.long))
        label.append(data["greedy"].to(device=device, dtype=torch.long))
        _, remapped = ids.unique_consecutive(return_inverse=True)
        seq.append((remapped + following).to(device))
        following += len(intervals)

    bank = Bank(*(torch.cat(group) for group in (latent, token, label, seq)))
    if not torch.isfinite(bank.z).all().item():
        raise ValueError("compressed training bank contains nonfinite states")
    return bank


def forward_draft(rom, kernel, bank, starts, horizon, shortlist, inverse, *, use_memory=True):
    keys, ids, values = past_memory(bank, starts)
    if not use_memory:
        ids = torch.full_like(ids, -1)
        values = torch.zeros_like(values)
    keyed = None
    if kernel is not None:
        memory_embeddings = rom.embedding_lookup[ids.clamp_min(0)]
        keyed = kernel.encode_keys(keys, memory_embeddings)

    z = bank.z[starts].float()
    total = z.new_zeros(())
    details = []
    for horizon_step in range(1, horizon + 1):
        current_row = starts + horizon_step
        token = bank.token[current_row]
        embedding = rom.embedding_lookup[token]
        forecast = rom.predict(z, embedding, z)
        if kernel is not None:
            forecast = forecast + kernel(z, embedding, token, keyed, ids, values)
        z = forecast
        wanted = inverse[bank.greedy[current_row]]
        scores = F.linear(z, shortlist[0], shortlist[1])
        covered = wanted.ge(0)
        count = covered.sum().clamp_min(1)
        ce = F.cross_entropy(scores, wanted, ignore_index=-100, reduction="sum") / count
        mse = F.mse_loss(z, bank.z[current_row].float())
        total = total + (ce + 0.15 * mse) / horizon_step**0.5
        if not torch.is_grad_enabled():
            details.append({
                "step": horizon_step,
                "rows": len(starts), "labels_in_shortlist": int(covered.sum()),
                "shortlist_correct": int(scores.argmax(dim=-1).eq(wanted).sum()),
                "latent_rmse": float(mse.sqrt()), "covered_label_cross_entropy": float(ce),
                "rows_with_memory": int(ids.ge(0).any(dim=1).sum()),
                "rows_with_same_token_history": int(ids.eq(token[:, None]).any(dim=1).sum()),
            })
    return total, details


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def save_variant(base: Path, output: Path, kernel: AttentiveMap, metadata: dict) -> None:
    if base.resolve() == output.resolve():
        raise ValueError("the attentive variant needs a separate checkpoint")
    payload = torch.load(base, map_location="cpu", mmap=True, weights_only=True)
    payload["config"] = {
        **payload["config"],
        "local_closure": True,
        "context_kernel": {name: value.detach().cpu() for name, value in kernel.state_dict().items()},
        "context_training": metadata,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def _verify_archive(base, output):
    """All frozen top-level ROM state must equal the scaled artifact bitwise."""
    before = torch.load(base, map_location="cpu", mmap=True, weights_only=True)["state"]
    after = torch.load(output, map_location="cpu", mmap=True, weights_only=True)
    new = after["state"]
    if before.keys() != new.keys() or any(
        before[key].dtype != new[key].dtype or not torch.equal(before[key], new[key]) for key in before
    ):
        raise RuntimeError("attentive archive changed frozen ROM state")
    if not after["config"]["local_closure"] or not after["config"]["context_kernel"]:
        raise RuntimeError("attentive archive did not retain the optional kernel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    parser.add_argument("--basis-source", type=Path, default=Path("artifacts/qwen-ridge.pt"))
    parser.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    parser.add_argument("--extras", type=Path, nargs="+",
                        default=[Path(f"artifacts/qwen-extra-{i}.pt") for i in range(4)])
    parser.add_argument("--output", type=Path, default=Path("artifacts/qwen-scaled-attentive.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("results/optional-attentive/train.json"))
    parser.add_argument("--trace", type=Path, default=Path("results/optional-attentive/train-steps.jsonl"))
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=160)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=24319)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.horizon) < 1 or args.learning_rate <= 0:
        parser.error("training counts, horizon, and learning rate must be positive")
    if args.rom.resolve() == args.output.resolve():
        parser.error("the scaled ROM and attentive output must be distinct")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    started = perf_counter()
    rom = ROMSpec.load(args.rom, device, dtype=torch.float32)
    rom.requires_grad_(False)
    if rom.config.get("context_kernel") or rom.config["dynamics"] == "ema":
        raise ValueError("start from the plain scaled ROM with a memory-free base recurrence")
    bank = load_bank(rom, args.states, args.extras, args.basis_source)

    valid = valid_anchors(bank, args.horizon)
    monitor = bank.sequence[valid].remainder(17).eq(0)
    training, diagnostic_pool = valid[~monitor], valid[monitor]
    if not len(training) or not len(diagnostic_pool):
        raise ValueError("at least two fit sequences are required for optimization and monitoring")
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    order = torch.randperm(len(diagnostic_pool), device=device, generator=generator)
    diagnostic = diagnostic_pool[order[: min(768, len(order))]]
    ids = rom.shortlist_ids(size=8192)
    inverse = torch.full((len(rom.head_bias),), -100, device=device, dtype=torch.long)
    inverse[ids] = torch.arange(len(ids), device=device)
    head = rom.head_weight[ids], rom.head_bias[ids]
    kernel = AttentiveMap(rom.rank, rom.embedding_lookup.shape[1]).to(device)
    optimizer = torch.optim.AdamW(kernel.parameters(), lr=args.learning_rate)
    metadata = {
        "capacity": CAPACITY, "horizon": args.horizon, "steps": args.steps,
        "batch_size": args.batch_size, "seed": args.seed, "learning_rate": args.learning_rate,
        "latent_rows": len(bank.z), "sequences": int(bank.sequence.unique_consecutive().numel()),
        "eligible_training_anchors": len(training), "eligible_fit_monitor_anchors": len(diagnostic_pool),
        "sampled_fit_monitor_anchors": len(diagnostic), "frozen_shortlist": len(ids),
        "source_rom": str(args.rom), "source_rom_sha256": digest(args.rom),
        "states": str(args.states), "extras": [str(path) for path in args.extras],
        "objective": "shortlist CE plus 0.15 latent MSE weighted by inverse square root of horizon",
        "protocol": "teacher tokens drive multi-step training with a fixed past-only memory bank",
        "monitor_split": "seq % 17 == 0 withheld inside the fit bank for kernel monitoring only",
    }
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(metadata), flush=True)
    with args.trace.open("w", encoding="utf-8") as stream:
        for step in range(args.steps):
            positions = torch.randint(len(training), (args.batch_size,), device=device, generator=generator)
            anchors = training[positions]
            loss, _ = forward_draft(rom, kernel, bank, anchors, args.horizon, head, inverse)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(kernel.parameters(), 2.0)
            optimizer.step()
            if step == int(0.7 * args.steps):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.35
            if step % 50 == 0 or step + 1 == args.steps:
                record = {"step": step, "loss": float(loss.detach()), "grad_norm": float(grad_norm),
                          "wall_seconds": perf_counter() - started}
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                print(json.dumps(record), flush=True)
    kernel.eval()
    reports = {}
    with torch.no_grad():
        for tag, model, use_memory in (
            ("scaled", None, False), ("attentive", kernel, True), ("attentive_empty_memory", kernel, False)
        ):
            score, detail = forward_draft(
                rom, model, bank, diagnostic, args.horizon, head, inverse, use_memory=use_memory,
            )
            reports[tag] = {"weighted_objective": float(score), "by_horizon": detail}
    elapsed = perf_counter() - started
    save_variant(args.rom, args.output, kernel, metadata)
    _verify_archive(args.rom, args.output)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps({
        **metadata, "wall_seconds": elapsed, "fit_only_diagnostics": reports,
        "archive": str(args.output), "archive_sha256": digest(args.output), "frozen_state_bitwise_verified": True,
    }, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output} with unchanged scaled ROM state", flush=True)


if __name__ == "__main__":
    main()

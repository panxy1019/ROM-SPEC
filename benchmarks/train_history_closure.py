"""Fit a recurrent closure on training-only compressed teacher trajectories."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.rom import ROMSpec


@torch.no_grad()
def read_bank(rom, device):
    primary = torch.load("artifacts/qwen-states.pt", map_location="cpu", weights_only=True)
    fit = primary["split"].eq(0)
    initial = {
        "z": torch.cat([rom.encode(block.to(device)).half() for block in primary["final"][fit].split(256)]),
        "token": primary["token"][fit].to(device),
        "greedy": primary["greedy"][fit].to(device),
        "seq": primary["seq"][fit].to(device),
    }
    banks = [initial]
    for chunk in range(4):
        bank = torch.load(f"artifacts/qwen-extra-{chunk}.pt", map_location=device, weights_only=True)
        bank["seq"] = bank["seq"] + 10000
        banks.append(bank)
    return {name: torch.cat([bank[name] for bank in banks]) for name in initial}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=4200)
    parser.add_argument("--out", default="artifacts/qwen-history.pt")
    args = parser.parse_args()
    torch.manual_seed(239834)
    device = torch.device(args.device)
    start = ROMSpec.load("artifacts/qwen-scaled.pt", device=device)
    config = {**start.config, "history_closure": {"decays": [0.55, 0.82, 0.96], "hidden": 384}}
    rom = ROMSpec(config, {name: getattr(start, name) for name in start._buffers_for_archive}).to(device)
    result = rom.load_state_dict(start.state_dict(), strict=False)
    if result.unexpected_keys or any(not key.startswith("history_closure.") for key in result.missing_keys):
        raise RuntimeError(result)
    rom.requires_grad_(False)
    rom.history_closure.requires_grad_(True)
    del start
    bank = read_bank(rom, device)
    z, token, labels, seq = (bank[key] for key in ("z", "token", "greedy", "seq"))
    offsets = torch.arange(-63, 1, device=device)
    ids = rom.shortlist_ids(size=8192)
    W, b = rom._head(ids)
    token_class = torch.full((rom.head_weight.shape[0],), -100, dtype=torch.long, device=device)
    token_class[ids] = torch.arange(len(ids), device=device)
    valid = (seq[:-4] == seq[4:]).nonzero().flatten()
    evaluation = seq[valid].remainder(19).eq(0)
    held = valid[evaluation][:1024]
    valid = valid[~evaluation]
    losses = []

    def forecast(idx):
        history_slots = idx[:, None] + offsets
        past = history_slots.clamp_min(0)
        use = history_slots.ge(0) & seq[past].eq(seq[idx, None])
        memory = rom.history_update(token[past], use)
        h = z[idx].float()
        for step in range(1, 5):
            h, memory = rom._advance(h, memory, token[idx + step])
            yield step, h, F.linear(h, W, b), token_class[labels[idx + step]]

    @torch.no_grad()
    def accuracy():
        counts = [0] * 4
        for idx in held.split(128):
            for step, _, logits, target in forecast(idx):
                counts[step - 1] += int((logits.argmax(1) == target).sum())
        return counts

    baseline = accuracy()
    optimizer = torch.optim.AdamW(rom.history_closure.parameters(), lr=0.0016)
    for n in range(args.steps):
        pick = valid[torch.randint(len(valid), (192,), device=device)]
        loss = 0
        for step, h, logits, target in forecast(pick):
            cross_entropy = F.cross_entropy(logits, target, ignore_index=-100, reduction="sum")
            cross_entropy = cross_entropy / target.ne(-100).sum().clamp_min(1)
            loss = loss + (cross_entropy + 0.12 * F.mse_loss(h, z[pick + step].float())) / step ** 0.5
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rom.history_closure.parameters(), 2.0)
        optimizer.step()
        if n == int(args.steps * 0.75):
            optimizer.param_groups[0]["lr"] *= 0.35
        if n % 500 == 0 or n + 1 == args.steps:
            losses.append({"step": n, "loss": float(loss.detach())})
            print(losses[-1], flush=True)
    after = accuracy()
    rom.config["history_closure"].update(train_anchors=len(valid), steps=args.steps)
    rom.save(args.out)
    report = {
        "banks": len(z),
        "train_anchors": len(valid),
        "fit_only_monitor_anchors": len(held),
        "fit_only_teacher_forced_baseline_counts": baseline,
        "fit_only_teacher_forced_history_counts": after,
        "training": losses,
    }
    Path("results/qwen-history-fit.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()

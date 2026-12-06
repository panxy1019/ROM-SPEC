"""Assess a fixed training-bank latent correction along matched rollout prefixes."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.draft_potential import describe
from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from src.rom import ROMSpec, ROMState


HORIZON = 6
RANKS = (1, 2, 4, 8, 16)


def bank_index(tag):
    shards = [
        torch.load(f"artifacts/{tag}-extra-{i}.pt", map_location="cpu", weights_only=True, mmap=True)
        for i in range(4)
    ]
    bank = {key: torch.cat([s[key] for s in shards]) for key in ("z", "seq", "token", "greedy")}
    seq, token, label = bank["seq"], bank["token"], bank["greedy"]
    aligned = token[1:].eq(label[:-1]).unfold(0, HORIZON, 1).all(1)
    starts = (seq[:-HORIZON].eq(seq[HORIZON:]) & aligned).nonzero(as_tuple=True)[0]
    groups = defaultdict(list)
    for root, anchor in zip(starts.tolist(), token[starts + 1].tolist()):
        groups[anchor].append(root)
    return bank, {key: torch.tensor(ids, dtype=torch.long) for key, ids in groups.items()}


@torch.inference_mode()
def neighbors(bank, groups, queries, anchor):
    candidates = anchor.new_zeros((len(queries), 48))
    confidence = queries.new_full(candidates.shape, -torch.inf)
    for row, selected in enumerate(anchor.tolist()):
        starts = groups.get(selected)
        if starts is None:
            continue
        latent = F.normalize(bank["z"][starts].float(), dim=-1)
        cosine = latent @ F.normalize(queries[row], dim=0)
        values, offsets = cosine.topk(min(len(starts), confidence.size(1)))
        candidates[row, :len(offsets)] = starts[offsets]
        confidence[row, :len(offsets)] = values
    return candidates, confidence


@torch.inference_mode()
def evaluate(rom, bank, groups, held, indices, alpha, shortlist):
    rows = []
    support = []
    weight, bias = rom._head(shortlist)
    for batch in indices.split(16):
        state = rom.initial_state(held["final"][batch])
        anchor = held["token"][batch + 1]
        roots, confidence = neighbors(bank, groups, state.z, anchor)
        eligible = confidence.ge(.45)
        generated = []
        reachable = []
        for k in range(1, HORIZON + 1):
            consume = held["token"][batch + k]
            state = rom.advance(state, consume)
            eligible = eligible & bank["token"][roots + k].eq(consume[:, None])
            scores = confidence.masked_fill(~eligible, -torch.inf)
            mask = eligible.any(1)
            mixture = scores.masked_fill(~mask[:, None], 0).div(.06).softmax(dim=-1)
            target = torch.bmm(mixture[:, None], bank["z"][roots + k].float()).squeeze(1)
            similarity = scores.amax(1)
            influence = alpha * ((similarity - .45) / .35).clamp(0, 1)
            influence = influence.masked_fill(~mask, 0)
            corrected = torch.lerp(state.z, target, influence[:, None])
            state = ROMState(corrected, corrected)
            logits = F.linear(state.z, weight, bias)
            choices = shortlist[logits.topk(max(RANKS), dim=1).indices]
            match = choices.eq(held["token"][batch + k + 1, None])
            generated.append(torch.stack([match[:, :n].any(1) for n in RANKS], dim=-1))
            reachable.append(mask)
        rows.append(torch.stack(generated, dim=1))
        support.append(torch.stack(reachable, dim=1))
    return describe(torch.cat(rows), RANKS), torch.cat(support).sum(0).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", choices=("qwen", "llama"), default="qwen")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    path = Path(f"artifacts/{args.tag}-scaled.pt")
    rom = ROMSpec.load(path, dtype=torch.float32)
    bank, groups = bank_index(args.tag)
    held = torch.load(f"artifacts/{args.tag}-states.pt", map_location="cpu", weights_only=True, mmap=True)
    shortlist = rom.shortlist_ids(size=8192)
    records = []
    for split in (1, 2):
        indices = choose_windows(held, split, HORIZON, 240)
        for alpha in (0.0, .30, .60, .90):
            coverage, supported = evaluate(rom, bank, groups, held, indices, alpha, shortlist)
            records.append({"split": split, "alpha": alpha, "coverage": coverage, "retrieval_support": supported})
            print(split, alpha, supported, [round(row["mean_matched_prefix"], 4) for row in coverage], flush=True)
    save_json(args.output, {
        "rom_sha256": file_digest(path), "fit_windows": sum(map(len, groups.values())),
        "measure": "Unbounded top-ranked prefix coverage with aligned consumed tokens.",
        "horizon": HORIZON, "results": records,
    })


if __name__ == "__main__":
    main()

"""Pilot a calibrated probability for each candidate rank in a broad ROM tree."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from benchmarks.plan_budgeted_tree import evaluate, measured
from src.certificate import StateCertificate, routing_features
from src.rom import ROMSpec


RANKS = 16
DEPTH = 12
CAPS = (28, 64, 128, 256, 512)


def observables(z, top, normalizer, step):
    general = routing_features(z, top[..., :2], normalizer, step)
    relative = (top - top[..., :1]).clamp_min(-30.0) / 5
    return torch.cat((general, relative[..., 2:]), dim=-1)


@torch.inference_mode()
def fit_observations(rom, bank, roots, head):
    weight, bias, ids = head
    examples, labels = [], []
    for anchors in roots.split(64):
        state = rom.initial_state(bank["final"][anchors])
        for step in range(1, DEPTH + 1):
            state = rom.advance(state, bank["token"][anchors + step])
            logits = F.linear(state.z, weight, bias)
            top, shortlist_idx = logits.topk(RANKS, dim=-1)
            token = ids[shortlist_idx]
            candidate = token.eq(bank["greedy"][anchors + step, None])
            nonmatch = torch.full((len(anchors),), RANKS, dtype=torch.long)
            labels.append(torch.where(candidate.any(-1), candidate.long().argmax(-1), nonmatch))
            examples.append(observables(state.z, top, logits.logsumexp(-1), step))
    return torch.cat(examples), torch.cat(labels)


def fit_rank(estimates, labels):
    finite = estimates.isfinite().all(-1)
    x = estimates[finite].double()
    y = labels[finite].clone()
    if len(x) == 0:
        raise ValueError("Rank routing has no finite fit observations.")
    center = x.mean(0)
    spread = x.std(0, correction=0).clamp_min(0.05)
    x = ((x - center) / spread).clamp(-8.0, 8.0)
    model = torch.nn.Linear(x.shape[1], RANKS + 1, dtype=torch.float64)
    optimizer = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y) + 0.005 * model.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return center.float(), spread.float(), model.weight.detach().mT.float().contiguous(), model.bias.detach().float()


@torch.inference_mode()
def expand(rom, bank, roots, lanes, fit, certificate, head):
    weight, bias, shortlist = head
    center, spread, routing_weight, routing_bias = fit
    exact = rom.initial_state(bank["final"][roots])
    current, memory = rom._advance(exact.z, exact.ema, bank["token"][roots + 1])
    batch = len(roots)
    scores = current.new_zeros((batch, 1))
    parents = torch.zeros((batch, 1), dtype=torch.long)
    row = torch.arange(batch)[:, None]
    offset = 1
    nodes, ancestry, probabilities = [], [], []
    for step in range(1, DEPTH + 1):
        logits = F.linear(current, weight, bias).unflatten(0, (batch, -1))
        top, names = logits.topk(RANKS, dim=-1)
        z = current.unflatten(0, (batch, -1))
        estimates = observables(z, top, logits.logsumexp(-1), step)
        finite = estimates.isfinite().all(-1)
        normalized = ((estimates - center) / spread).nan_to_num().clamp(-8.0, 8.0)
        branch = (normalized @ routing_weight + routing_bias).log_softmax(-1)[..., :-1]
        margin = top[..., 0] - top[..., 1]
        secure = margin > 2 * certificate.predict(z, top[..., :2], step)
        alternate = (~secure[..., None]) & (top[..., :1] - top[..., 1:] <= 10.0)
        mask = torch.cat((torch.ones_like(secure[..., None]), alternate), dim=-1)
        probability = (scores.unsqueeze(-1) + branch).masked_fill(~(mask & finite[..., None]), -torch.inf).flatten(1)
        words = shortlist[names].flatten(1)
        nodes.append(words)
        ancestry.append(parents.repeat_interleave(RANKS, dim=1))
        probabilities.append(probability)
        if step < DEPTH:
            scores, expansion = probability.topk(min(lanes, probability.shape[1]), dim=1)
            origin = (row * parents.size(1) + expansion // RANKS).flatten()
            parents = offset + expansion
            current, memory = rom._advance(current[origin], memory[origin], words.gather(1, expansion).flatten())
        offset += probability.shape[1]
    return torch.cat(nodes, 1), torch.cat(ancestry, 1), torch.cat(probabilities, 1)


def compare(rom, bank, roots, lanes, fit, cert, head):
    observed = [[] for _ in CAPS]
    for root in roots.split(16):
        nodes, parents, probabilities = expand(rom, bank, root, lanes, fit, cert, head)
        gold = bank["token"][root[:, None] + torch.arange(2, DEPTH + 2)]
        for rows, result in zip(observed, measured(nodes, parents, probabilities, gold, CAPS)):
            rows.extend(result)
    return [{"budget": cap, "match": sum(r[0] for r in rows)/len(rows), "mean_queries": sum(r[1] for r in rows)/len(rows)}
            for cap, rows in zip(CAPS, observed)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path("artifacts/qwen-enriched-mixed.pt"))
    parser.add_argument("--certificate", type=Path, default=Path("artifacts/qwen-enriched-mixed-tree-cert.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/qwen-rank-router-pilot.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(774747)
    rom = ROMSpec.load(args.rom, dtype=torch.float32)
    certificate = StateCertificate.load(args.certificate)
    certificate.validate(rom)
    if file_digest(args.rom) != certificate.metadata["rom_sha256"]:
        raise ValueError("Certificate archive must match the predictor")
    head = rom.prepare_head(rom.shortlist_ids(size=certificate.metadata["shortlist_size"]))
    bank = torch.load("artifacts/qwen-states.pt", map_location="cpu", weights_only=True, mmap=True)
    fit_indices = choose_windows(bank, 0, DEPTH, 4096)
    x, y = fit_observations(rom, bank, fit_indices, head)
    fitted = fit_rank(x, y)
    original = certificate.routing_parameters("cpu")
    result = {}
    for split, name in ((1, "calibration"), (2, "heldout")):
        roots = choose_windows(bank, split, DEPTH, 160)
        baseline = evaluate(rom, bank, roots, 48, RANKS, DEPTH, certificate, original, head, CAPS, branch_margin=10.0)
        calibrated = compare(rom, bank, roots, 48, fitted, certificate, head)
        result[name] = {"original": baseline, "listwise": calibrated}
        print(name, [(old["query_budget"], round(old["matched_draft"], 3), round(new["match"], 3))
                     for old, new in zip(baseline, calibrated)], flush=True)
    save_json(args.output, {
        "descriptor": "Original rank-one/two model and separately fitted rank probabilities on 12-step correct prefixes",
        "rom_sha256": file_digest(args.rom), "certificate_sha256": file_digest(args.certificate),
        "fit_anchor_count": len(fit_indices), "fit_observations": len(y),
        "finite_fit_observations": int(x.isfinite().all(-1).sum()),
        "fit_rank_counts": torch.bincount(y, minlength=RANKS + 1).tolist(),
        "ranking": [value.tolist() for value in fitted], "results": result,
    })


if __name__ == "__main__":
    main()

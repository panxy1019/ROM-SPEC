"""Calibrate candidate-path scores using correct and incorrect lanes of the draft pool."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from benchmarks.plan_budgeted_tree import measured
from src.budgeted_beam import candidate_pool
from src.certificate import StateCertificate
from src.rom import ROMSpec


class ErrorTrace:
    def __init__(self, certificate):
        self.certificate = certificate
        self.risk = []

    def predict(self, latent, pair, step):
        estimate = self.certificate.predict(latent, pair, step)
        margin = (pair[..., 0] - pair[..., 1]).clamp_min(1e-6)
        self.risk.append((estimate / margin).log1p().clamp_max(25.0))
        return estimate


def features(tokens, parents, scores, risk, gold, fanout):
    depth_shape = [r.shape[1] * fanout for r in risk]
    depth = torch.repeat_interleave(torch.arange(1, len(risk) + 1), torch.tensor(depth_shape))
    rank = torch.arange(scores.size(1)).remainder(fanout).add(1).float()
    risk = torch.cat([r.repeat_interleave(fanout, dim=1) for r in risk], dim=1)
    paths = scores.clamp(-50, 0)
    parent_scores = F.pad(paths, (1, 0)).gather(1, parents)
    edge = (paths - parent_scores).clamp(-50, 0)
    lineage_risk = torch.zeros((len(scores), scores.size(1) + 1))
    root_rank = torch.zeros_like(lineage_risk)
    correct = torch.zeros_like(lineage_risk, dtype=torch.bool)
    correct[:, 0] = True
    offset = 0
    for level, width in enumerate(depth_shape):
        here = slice(offset, offset + width)
        nodes = slice(offset + 1, offset + width + 1)
        previous = parents[:, here]
        lineage_risk[:, nodes] = torch.maximum(lineage_risk.gather(1, previous), risk[:, here])
        root_rank[:, nodes] = rank[here] if level == 0 else root_rank.gather(1, previous)
        correct[:, nodes] = correct.gather(1, previous) & tokens[:, here].eq(gold[:, level, None])
        offset += width
    depth = depth.expand_as(scores).float()
    rank = rank.expand_as(scores).log()
    lineage_risk = lineage_risk[:, 1:]
    base = torch.stack((paths, parent_scores, edge, depth, rank, root_rank[:, 1:].log(),
                        risk, lineage_risk, depth * paths, edge * risk, rank * risk), dim=-1)
    return base, correct[:, 1:] & scores.isfinite(), depth_shape


@torch.inference_mode()
def traces(rom, certificate, bank, starts, width, cutoff, protect):
    head = rom.prepare_head(rom.shortlist_ids(size=certificate.metadata["shortlist_size"]))
    routing = certificate.routing_parameters("cpu")
    horizon, fanout = 6, 8
    blocks = []
    for roots in starts.split(16):
        inputs = bank["token"][roots + 1]
        state = rom.initial_state(bank["final"][roots], bank["middle"][roots] if rom.requires_middle else None)
        trace = ErrorTrace(certificate)
        tokens, parents, scores, _ = candidate_pool(
            rom, state.z, state.ema, inputs, inputs.new_full((len(roots),), horizon),
            *head, inputs[:0], horizon, width, fanout, 6.0, trace, routing, cutoff, protect,
        )
        gold = bank["token"][roots[:, None] + torch.arange(2, horizon + 2)]
        x, match, shape = features(tokens, parents, scores, trace.risk, gold, fanout)
        blocks.append((tokens, parents, scores, gold, x, match, shape))
    return blocks


def fit(blocks):
    # Equal problem-split membership is fixed by the latent bank before fitting.
    observations = [(x[scores.isfinite()], match[scores.isfinite()])
                    for _, _, scores, _, x, match, _ in blocks]
    x, y = (torch.cat(parts).clone() for parts in zip(*observations))
    if not torch.isfinite(x).all() or not (y.any() and (~y).any()):
        raise ValueError("Fitted path examples need finite features and both outcomes")
    center, scale = x.mean(0), x.std(0).clamp_min(1e-4)
    inputs = (x - center) / scale
    model = nn.Linear(x.size(-1), 1)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=68, line_search_fn="strong_wolfe")

    def step():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(inputs).flatten(), y.float())
        loss = loss + .001 * model.weight.square().mean()
        loss.backward()
        return loss

    optimizer.step(step)
    return model, center, scale, len(x), int(y.sum())


def clamp_to_ancestry(raw, parents, scores, depths):
    packed = F.pad(raw.masked_fill(~scores.isfinite(), -torch.inf), (1, 0))
    offset = 0
    for width in depths:
        here = slice(offset + 1, offset + width + 1)
        parent = parents[:, offset:offset + width]
        packed[:, here] = torch.minimum(packed[:, here], packed.gather(1, parent))
        offset += width
    return packed[:, 1:]


@torch.inference_mode()
def evaluate(blocks, trained, caps):
    model, center, scale, _, _ = trained
    output = {method: [[] for _ in caps] for method in ("original", "path model")}
    for tokens, parents, scores, gold, x, _, depths in blocks:
        estimated = F.logsigmoid(model((x - center) / scale).squeeze(-1))
        estimated = clamp_to_ancestry(estimated, parents, scores, depths)
        for method, selected in (("original", scores), ("path model", estimated)):
            for target, observed in zip(output[method], measured(tokens, parents, selected, gold, caps)):
                target.extend(observed)
    return [
        {"method": method, "query_cap": cap, "anchors": len(value),
         "matched_draft": sum(x[0] for x in value) / len(value),
         "queries": sum(x[1] for x in value) / len(value)}
        for method, rows in output.items() for cap, value in zip(caps, rows)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", type=Path, required=True)
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--small-cutoff", type=float, default=48.0)
    p.add_argument("--wide-cutoff", type=float, default=160.0)
    a = p.parse_args()
    torch.manual_seed(7452)
    torch.set_num_threads(4)
    rom = ROMSpec.load(a.rom, dtype=torch.float32)
    certificate = StateCertificate.load(a.certificate)
    certificate.validate(rom)
    if certificate.metadata["rom_sha256"] != file_digest(a.rom):
        raise ValueError("Expected the certificate for this exact ROM")
    bank = torch.load(a.states, map_location="cpu", weights_only=True, mmap=True)
    comparisons = []
    for width, cutoff, caps in ((4, a.small_cutoff, (8, 12, 16, 20)), (8, a.wide_cutoff, (16, 20, 28, 40))):
        train_roots = choose_windows(bank, 0, 6, 960)
        selected = fit(traces(rom, certificate, bank, train_roots, width, cutoff, 4))
        rows, hits = selected[-2:]
        for split in (1, 2):
            roots = choose_windows(bank, split, 6, 320)
            result = evaluate(traces(rom, certificate, bank, roots, width, cutoff, 4), selected, caps)
            comparisons.append({"split": split, "width": width, "cutoff": cutoff, "fit_rows": rows,
                                "fit_matches": hits, "results": result})
            print(width, split, [(row["method"], row["query_cap"], round(row["matched_draft"], 3))
                                 for row in result], flush=True)
    save_json(a.output, {
        "rom_sha256": file_digest(a.rom), "certificate_sha256": file_digest(a.certificate),
        "measure": "Offline acceptance under nested query caps on identical aligned windows.",
        "comparison": comparisons,
    })


if __name__ == "__main__":
    main()

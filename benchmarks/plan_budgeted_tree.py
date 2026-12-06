"""Evaluate certificate-aware node budgets on aligned target prefixes."""

import argparse
import itertools
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from src.budgeted_beam import candidate_pool
from src.certificate import StateCertificate
from src.rom import ROMSpec


@torch.inference_mode()
def pool(rom, bank, roots, width, fanout, horizon, cert, routing, fixed_head, cutoff, protect, branch_margin):
    anchor = bank["token"][roots + 1]
    middle = bank["middle"][roots] if rom.requires_middle else None
    state = rom.initial_state(bank["final"][roots], middle)
    weight, bias, shortlist = fixed_head
    return candidate_pool(
        rom, state.z, state.ema, anchor, anchor.new_full((len(roots),), horizon),
        weight, bias, shortlist, anchor[:0], horizon, width, fanout, branch_margin, cert, routing, cutoff, protect,
    )[:3]


def measured(nodes, parents, scores, gold, budgets):
    result = [[] for _ in budgets]
    for tokens, ancestry, benefit, proof in zip(nodes, parents, scores, gold):
        positive = benefit.isfinite()
        order = benefit.masked_fill(~positive, -torch.inf).argsort(descending=True, stable=True)
        order = order[:int(positive.sum())] + 1
        tokens, ancestry, proof = tokens.tolist(), ancestry.tolist(), proof.tolist()
        for i, budget in enumerate(budgets):
            selected = order[:budget - 1].tolist()
            keep = set(selected) | {0}
            if any(ancestry[node - 1] not in keep for node in selected):
                raise ValueError("Capped tree lost a parent; path log probabilities must be monotone")
            next_node = {(ancestry[node - 1], tokens[node - 1]): node for node in selected}
            consumed = 0
            node = 0
            for t in proof:
                node = next_node.get((node, t))
                if node is None:
                    break
                consumed += 1
            result[i].append((consumed, len(keep)))
    return result


def evaluate(rom, bank, roots, width, fanout, horizon, cert, routing, prepared, budgets,
             cutoff=None, protect=0, branch_margin=6.0):
    observations = [[] for _ in budgets]
    for anchors in roots.split(16):
        nodes, parents, scores = pool(
            rom, bank, anchors, width, fanout, horizon, cert, routing, prepared, cutoff, protect, branch_margin,
        )
        gold = bank["token"][anchors[:, None] + torch.arange(2, horizon + 2)]
        for group, entries in zip(observations, measured(nodes, parents, scores, gold, budgets)):
            group.extend(entries)
    return [dict(width=width, fanout=fanout, horizon=horizon, query_budget=budget, anchors=len(roots),
                 matched_draft=sum(x[0] for x in entries) / len(entries),
                 queries=sum(x[1] for x in entries) / len(entries))
            for budget, entries in zip(budgets, observations)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    p.add_argument("--certificate", type=Path, default=Path("artifacts/qwen-scaled-tree-cert-rank-routing.pt"))
    p.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    p.add_argument("--output", type=Path, default=Path("results/qwen-budgeted-tree-pilot.json"))
    args = p.parse_args()
    torch.set_num_threads(4)
    rom = ROMSpec.load(args.rom, dtype=torch.float32)
    cert = StateCertificate.load(args.certificate)
    cert.validate(rom)
    if cert.metadata["rom_sha256"] != file_digest(args.rom):
        raise ValueError("Certificate digest does not match the ROM archive")
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    routing = cert.routing_parameters("cpu")
    prepared = rom.prepare_head(rom.shortlist_ids(size=cert.metadata["shortlist_size"]))
    split = choose_windows(bank, 1, 12, 160)
    heldout = choose_windows(bank, 2, 12, 160)
    budgets = (12, 20, 28, 40)
    calibration = []
    for width, fanout, horizon in itertools.product((4, 8), (2, 4, 8), (6, 12)):
        entry = evaluate(rom, bank, split, width, fanout, horizon, cert, routing, prepared, budgets)
        calibration.extend(entry)
        print(width, fanout, horizon, [(r["query_budget"], round(r["matched_draft"], 3)) for r in entry], flush=True)
    selected = []
    for cost in (.002, .010, .025):
        best = max(calibration, key=lambda r: (1 + r["matched_draft"]) / (1 + cost * (r["queries"] - 1)))
        tested, = evaluate(rom, bank, heldout, best["width"], best["fanout"], best["horizon"], cert, routing,
                           prepared, (best["query_budget"],))
        selected.append(dict(incremental_query_cost=cost, calibration=best, heldout=tested))
    six_step = []
    for cost, limit in ((.002, 28), (.010, 12)):
        candidates = [row for row in calibration if row["horizon"] == 6 and row["query_budget"] == limit
                      and row["width"] == (8 if limit == 28 else 4)]
        best = max(candidates, key=lambda r: (1 + r["matched_draft"]) / (1 + cost * (r["queries"] - 1)))
        tested, = evaluate(rom, bank, heldout, best["width"], best["fanout"], 6, cert, routing, prepared, (limit,))
        six_step.append(dict(incremental_query_cost=cost, calibration=best, heldout=tested))
    tail_tests = []
    for lanes, limit in ((8, 28), (4, 12)):
        policies = []
        cost = 0.002 if lanes == 8 else 0.010
        for cutoff in (24.0, 48.0, 96.0, 160.0):
            row, = evaluate(rom, bank, split, lanes, 8, 6, cert, routing, prepared, (limit,), cutoff=cutoff, protect=4)
            policies.append(dict(row, cutoff=cutoff, protected_depth=4))
        best = max(policies, key=lambda r: (1 + r["matched_draft"]) / (1 + cost * (r["queries"] - 1)))
        tested, = evaluate(rom, bank, heldout, lanes, 8, 6, cert, routing, prepared, (limit,),
                           cutoff=best["cutoff"], protect=best["protected_depth"])
        tail_tests.append(dict(incremental_query_cost=cost, calibration=policies, selected=best, heldout=tested))
    save_json(args.output, dict(calibration=calibration, selected=selected, six_step=six_step, tail_ablations=tail_tests,
                               certificate_support=cert.metadata["depth"],
                               rom_sha256=file_digest(args.rom), certificate_sha256=file_digest(args.certificate),
                               measure="Aligned continuation coverage under a fixed target-query cap. Offline proxy."))
    print("Selected", selected, flush=True)
    print("Within the calibrated six-step horizon", six_step, flush=True)
    print("Ratio tail ablations", tail_tests, flush=True)


if __name__ == "__main__":
    main()

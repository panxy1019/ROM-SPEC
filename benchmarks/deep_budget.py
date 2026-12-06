"""Stress-test accepted draft length at larger offline node budgets."""

import argparse
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from benchmarks.plan_budgeted_tree import evaluate
from src.certificate import StateCertificate
from src.rom import ROMSpec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    parser.add_argument("--anchors", type=int, default=160)
    parser.add_argument("--extended", action="store_true", help="Probe larger offline pools and the 1,024-query cap")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rom = ROMSpec.load(args.rom, dtype=torch.float32)
    cert = StateCertificate.load(args.certificate)
    cert.validate(rom)
    if cert.metadata["rom_sha256"] != file_digest(args.rom):
        raise ValueError("Timing candidates and certificate have different ROM digests")
    routing = cert.routing_parameters("cpu")
    head = rom.prepare_head(rom.shortlist_ids(size=cert.metadata["shortlist_size"]))
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    depth = 12
    budgets = (28, 64, 128, 256, 512, 1024) if args.extended else (28, 64, 128, 256, 512)
    anchors = choose_windows(bank, 1, depth, args.anchors)
    held = choose_windows(bank, 2, depth, args.anchors)
    candidates = []
    shapes = ((8, 8, 6.0), (16, 8, 9.0), (16, 16, 9.0),
              (32, 16, 9.0), (64, 16, 12.0), (64, 32, 12.0))
    if args.extended:
        shapes += ((96, 32, 12.0), (128, 32, 12.0))
    for lanes, fanout, margin in shapes:
        group = evaluate(rom, bank, anchors, lanes, fanout, depth, cert, routing, head, budgets,
                         branch_margin=margin)
        candidates.extend(dict(row, branch_margin=margin) for row in group)
        print(lanes, fanout, margin, [(r["query_budget"], round(r["matched_draft"], 3)) for r in group], flush=True)
    comparisons = []
    for cap in budgets:
        selected = max((candidate for candidate in candidates if candidate["query_budget"] == cap),
                       key=lambda candidate: candidate["matched_draft"])
        tested, = evaluate(rom, bank, held, selected["width"], selected["fanout"], depth, cert, routing,
                           head, (cap,), branch_margin=selected["branch_margin"])
        comparisons.append({"calibration_selected": selected, "heldout": tested})
    save_json(args.output, {
        "rom_sha256": file_digest(args.rom), "certificate_sha256": file_digest(args.certificate),
        "horizon": depth, "finite_certificate_through_step": cert.metadata["depth"],
        "units": "Conditional on an exact anchor and an aligned reference window. Offline planning.",
        "calibration": candidates, "comparisons": comparisons,
    })
    print("Held-out",[(r["heldout"]["query_budget"],round(r["heldout"]["matched_draft"],4))
                       for r in comparisons],flush=True)


if __name__ == "__main__":
    main()

"""Fit a physical compact-or-wide query policy from certificate tail activity."""

from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from benchmarks.plan_budgeted_tree import measured
from src.budgeted_beam import candidate_pool
from src.certificate import StateCertificate
from src.rom import ROMSpec


BASE = Path("artifacts/qwen-scaled.pt")
CERT = Path("artifacts/qwen-scaled-tree-cert-rank-routing.pt")
CAPS = (12, 16, 20, 24, 28)
WIDTH = 8
DEPTH = 6
RAW_RATIO = 24.0
PROTECTED = 4


@torch.inference_mode()
def observations(rom, cert, bank, roots):
    batches = []
    head = rom.prepare_head(rom.shortlist_ids(size=cert.metadata["shortlist_size"]))
    route = cert.routing_parameters("cpu")
    for idx in roots.split(16):
        state = rom.initial_state(bank["final"][idx])
        anchor = bank["token"][idx + 1]
        tokens, parents, scores, activity = candidate_pool(
            rom, state.z, state.ema, anchor, anchor.new_full((len(idx),), DEPTH),
            *head, anchor[:0], DEPTH, WIDTH, 8, 6.0, cert, route, RAW_RATIO, PROTECTED,
        )
        desired = bank["token"][idx[:, None] + torch.arange(2, DEPTH + 2)]
        results = torch.tensor(measured(tokens, parents, scores, desired, CAPS))
        probability = scores.sort(dim=1, descending=True, stable=True).values.exp().cumsum(1)
        benefits = probability[:, torch.tensor(CAPS) - 2].T
        pruned_fraction = activity[:, 4] / activity[:, 2].clamp_min(1)
        batches.append((results[..., 0], results[..., 1], benefits, pruned_fraction))
    joined = [torch.cat(rows, dim=-1) for rows in zip(*batches)]
    return tuple(joined)


def policy(observed, compact, cutoff, side, cost, use_gain):
    accepted, queries, estimates, fraction = observed
    last = len(CAPS) - 1
    position = torch.arange(fraction.numel())
    eligible = fraction >= cutoff if side == "high" else fraction <= cutoff
    if use_gain:
        compact_speed = (1 + estimates[compact]) / (1 + cost * (queries[compact] - 1))
        wide_speed = (1 + estimates[last]) / (1 + cost * (queries[last] - 1))
        eligible = eligible & (compact_speed >= wide_speed)
    choice = torch.where(eligible, compact, last)
    matched = float(accepted[choice, position].float().mean())
    scheduled = float(queries[choice, position].float().mean())
    return {
        "compact_cap": CAPS[compact], "tail_pruning_fraction_cutoff": cutoff,
        "compact_side": side, "use_expected_gain_check": use_gain,
        "compact_fraction": float(eligible.float().mean()), "mean_matched": matched,
        "mean_scheduled_queries": scheduled, "commit_cost_proxy": (1 + matched) / (1 + cost * (scheduled - 1)),
    }


def main():
    torch.set_num_threads(4)
    rom = ROMSpec.load(BASE, dtype=torch.float32)
    cert = StateCertificate.load(CERT)
    cert.validate(rom)
    if cert.metadata["rom_sha256"] != file_digest(BASE):
        raise ValueError("The certificate must match the scaled checkpoint")
    bank = torch.load("artifacts/qwen-states.pt", map_location="cpu", weights_only=True, mmap=True)
    calibration = observations(rom, cert, bank, choose_windows(bank, 1, DEPTH, 320))
    heldout = observations(rom, cert, bank, choose_windows(bank, 2, DEPTH, 320))
    summaries = []
    for cost in (.001, .002, .004, .006):
        fixed_cal = policy(calibration, len(CAPS)-1, -1.0, "high", cost, False)
        fixed_held = policy(heldout, len(CAPS)-1, -1.0, "high", cost, False)
        rows = []
        for compact in range(len(CAPS)-1):
            for side in ("low", "high"):
                for gain in (False, True):
                    for cutoff in (.15, .25, .35, .45, .55, .65, .75, .85):
                        r = policy(calibration, compact, cutoff, side, cost, gain)
                        if r["compact_fraction"] >= .10:
                            rows.append(r)
        choice = max(rows, key=lambda r: r["commit_cost_proxy"])
        tested = policy(heldout, CAPS.index(choice["compact_cap"]), choice["tail_pruning_fraction_cutoff"],
                        choice["compact_side"], cost, choice["use_expected_gain_check"])
        summaries.append({"incremental_query_cost": cost, "fixed_calibration": fixed_cal,
                          "fixed_heldout": fixed_held, "selected_calibration": choice, "heldout": tested})
        print(cost, "fixed", fixed_held["commit_cost_proxy"], "adaptive", tested, flush=True)
    save_json(Path("results/qwen-certificate-adaptive-budget.json"), {
        "rom": str(BASE), "rom_sha256": file_digest(BASE), "certificate_sha256": file_digest(CERT),
        "wide_cap": CAPS[-1], "tree_width": WIDTH, "family": "Certificate tail-pruning fraction",
        "measure": "Correct-anchor teacher-aligned windows with a linear target-query cost proxy.",
        "conditions": summaries,
    })


if __name__ == "__main__":
    main()

"""Replay the three deployed certificates on their archived held-out paths (CPU only)."""

import csv
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.fit_rom import load_frozen_head, load_states
from benchmarks.paired_rom import file_digest, sha256
from benchmarks.state_certificate import TARGETS, problem_anchors, problem_metadata
from benchmarks.tree_calibration import observe_path
from src.certificate import StateCertificate
from src.rom import ROMSpec

ARTIFACTS = Path("artifacts")
OUTPUT = Path("results/icml-upgrade/calibration-reliability")
REPORTS = Path("results/paper_artifacts")
POLICIES = Path("results/final-graph-expanded")
SOURCES = {
    "qwen": ("q8", "qwen-scaled-tree-cert-rank-routing.pt", "tree_certificate_routing"),
    "llama": ("l8", "llama-scaled-tree-cert.pt", "tree_certificate_llama"),
    "q14": ("q14", "q14-transfer-tree-cert.pt", "tree_certificate_q14_scaled_transfer"),
}


def replay(tag):
    policy_key, certificate_name, report_dir = SOURCES[tag]
    certificate_path = ARTIFACTS / certificate_name
    report_path = REPORTS / report_dir / "tree_certificate_summary.json"
    policy_path = POLICIES / f"{policy_key}-policy.json"
    state_path = ARTIFACTS / f"{tag}-states.pt"
    manifest_path = state_path.with_suffix(".json")
    report = json.loads(report_path.read_text())
    policy = json.loads(policy_path.read_text())
    certificate = StateCertificate.load(certificate_path)
    meta = certificate.metadata
    rom_path = Path(meta["basis_archive"])
    rom_hash, certificate_hash = file_digest(rom_path), file_digest(certificate_path)
    if (
        report["archive"] != str(certificate_path)
        or rom_hash != meta["rom_sha256"]
        or rom_hash != policy["rom_sha256"]
        or certificate_hash != policy["certificate_sha256"]
        or meta != report["configuration"]
        or certificate.multiplier != report["conformal_adjustment"]
    ):
        raise ValueError(f"{tag}: replay inputs do not match the deployed and archived estimators")

    rom = ROMSpec.load(rom_path, dtype=torch.float32)
    certificate.validate(rom)
    shortlist = rom.shortlist_ids(size=meta["shortlist_size"])
    if sha256(json.dumps(shortlist.tolist(), separators=(",", ":")).encode()) != meta["shortlist_ids_sha256"]:
        raise ValueError(f"{tag}: frozen shortlist digest mismatch")

    states = load_states(state_path)
    problems = problem_metadata(states, manifest_path)
    horizon = meta["depth"] + 1
    ids, anchors = problem_anchors(states, problems, 2, horizon, meta["anchor_seed"] + 2)
    if (
        ids != meta["heldout_problem_ids"]
        or set(ids) & (set(meta["fit_problem_ids"]) | set(meta["calibration_problem_ids"]))
    ):
        raise ValueError(f"{tag}: held-out anchors do not match the certificate")
    domains = [problems[int(states["seq"][row])]["domain"] for row in anchors]
    if Counter(domains) != {"math": 24, "code": 24}:
        raise ValueError(f"{tag}: held-out domain counts differ from the original split")

    _, head, bias = load_frozen_head(Path("models") / TARGETS[tag][0])
    observed = observe_path(rom, states, anchors, shortlist, head, bias, horizon, 4096, oracle=False)
    estimate = certificate.predict(observed["latent"], observed["scores"], torch.arange(horizon))
    eligible = observed["matched"]
    margin, error, hits = observed["margin"], observed["error"], observed["agrees"]
    ratio = estimate / margin
    if not (ratio[eligible].isfinite().all() and (margin[eligible] > 0).all() and (ratio[eligible] >= 0).all()):
        raise ValueError(f"{tag}: the held-out sample contains ineligible ratios")
    covered = eligible & error.isfinite() & error.le(estimate)
    strict = margin > 2 * estimate
    if (strict[eligible] != (ratio[eligible] < 0.5)).any():
        raise ValueError(f"{tag}: rounding changes the strict ratio classification")
    strict[:, 0] = True
    reachable = eligible & strict.cumprod(dim=1).bool()
    approved = eligible & strict
    cutoff = policy["prune_ratio"]
    if ((margin[eligible] * cutoff < estimate[eligible]) != (ratio[eligible] > cutoff)).any():
        raise ValueError(f"{tag}: rounding changes the deployed tail classification")

    audit = {
        "heldout_problems": len(anchors),
        "finite_heldout_problems": int(eligible.any(dim=1).sum()),
        "finite_covered_problems": int(((~eligible | covered).all(dim=1) & eligible.any(dim=1)).sum()),
        "matched_positions": int(eligible.sum()),
        "finite_positions": int((eligible & estimate.isfinite()).sum()),
        "covered_finite_positions": int(covered.sum()),
        "recorded_teacher_greedy_matches": int((eligible & hits).sum()),
        "gate_approved": int(reachable.sum()),
        "gate_incorrect": int((reachable & ~hits).sum()),
    }
    archived = report["heldout"]
    approved_counts = {"strict_approvals": int(approved.sum()), "strict_bf16_disagreements": int((approved & ~hits).sum())}
    archived_counts = report["aligned_coverage"][-1]
    if (
        any(archived[key] != value for key, value in audit.items())
        or archived_counts["split"] != "heldout"
        or archived_counts["certified_on_aligned_path"] != approved_counts["strict_approvals"]
        or archived_counts["certified_but_bf16_disagrees"] != approved_counts["strict_bf16_disagreements"]
    ):
        raise ValueError(f"{tag}: replay diverges from the archived hold-out report")

    measurements = {
        "draft_margin": margin,
        "error_estimate": estimate,
        "ratio": ratio,
        "realized_half_gap_erosion": error,
        "bf16_teacher_hit": hits.int(),
        "fp32_head_agrees_with_teacher": observed["fp32_teacher_agrees"].int(),
        "covered": covered.int(),
        "strict_approval": approved.int(),
        "strict_reachable": reachable.int(),
    }
    rows = [
        {
            "target": tag,
            "problem_id": key,
            "domain": domains[i],
            "anchor_row": row,
            "draft_depth": depth,
            "eligible": int(eligible[i, depth]),
            **{name: values[i, depth].item() if eligible[i, depth] else None for name, values in measurements.items()},
        }
        for i, (key, row) in enumerate(zip(ids, anchors.tolist()))
        for depth in range(1, horizon)
    ]
    provenance = {
        "archive_report": str(report_path),
        "deployed_policy": str(policy_path),
        "prune_ratio": cutoff,
        "protected_depth": policy["protected_depth"],
        "certificate_archive": str(certificate_path),
        "certificate_sha256": certificate_hash,
        "rom_archive": str(rom_path),
        "rom_sha256": rom_hash,
        "state_archive": str(state_path),
        "state_manifest": str(manifest_path),
        "state_manifest_sha256": file_digest(manifest_path),
        "anchor_seed": meta["anchor_seed"] + 2,
        "depth": meta["depth"],
        "certificate_multiplier": certificate.multiplier,
        "heldout_domain_counts": dict(Counter(domains)),
        "attempted_positions": len(rows),
        "ineligible_positions": len(rows) - audit["matched_positions"],
        **audit,
        **approved_counts,
    }
    return rows, provenance


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, audit = [], {}
    for tag in SOURCES:
        observations, provenance = replay(tag)
        rows.extend(observations)
        audit[tag] = provenance
        print(
            f"{tag}: {provenance['matched_positions']} eligible positions, "
            f"{provenance['recorded_teacher_greedy_matches']} hits, archived counts reproduced",
            flush=True,
        )
    with (OUTPUT / "positions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "replay_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()

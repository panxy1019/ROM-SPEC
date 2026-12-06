"""Read the hash-verified Phase I replay and the two BF16 development anchors."""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.fit_rom import load_frozen_head
from benchmarks.next_dynamics import EVALS
from benchmarks.next_full_representations import full_state_bank, ridge
from benchmarks.next_oracle import MODEL, development_rows
from benchmarks.next_output_metric import BANKS, PANEL
from benchmarks.paired_rom import file_digest, sha256


ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT.parent / "icml_next"
FIT = PHASE1 / "results/raw/E4-E5-Q8-full-bank-001"
DECOMPOSITION = PHASE1 / "results/raw/E5-Q8-rollout-decomposition-001"


def load_verified_assets():
    summary = json.loads((FIT / "summary.json").read_text())
    checks = json.loads((DECOMPOSITION / "receipt.json").read_text())
    if file_digest(FIT / "summary.json") != checks["fit_summary_sha256"]:
        raise ValueError("The Phase I fit summary differs from its replay receipt")
    if file_digest(FIT / "shared.pt") != checks["fit_shared_sha256"]:
        raise ValueError("The fixed shortlist or embedding differs from its replay receipt")
    shared = torch.load(FIT / "shared.pt", map_location="cpu", weights_only=True)
    if shared["shortlist"].numel() != summary["frozen_shortlist"]:
        raise ValueError("The fixed shortlist size differs from the Phase I fit")
    return summary, checks, shared


def pod_checkpoint(summary, seed=98171):
    path = FIT / f"POD-RidgeClosure-{seed}.pt"
    [record] = [
        r for r in summary["results"]
        if (r["basis"], r["dynamics"], r["seed"]) == ("POD", "RidgeClosure", seed)
    ]
    digest = file_digest(path)
    if digest != record["sha256"]:
        raise ValueError(f"The frozen POD fit differs from its Phase I receipt: {path}")
    return torch.load(path, map_location="cpu", weights_only=True), digest


def training_bank(device, summary):
    states, ledger, four_starts, ordered_hash, replay_hashes = full_state_bank(device)
    if (
        ordered_hash != summary["window_ids_sha256"]
        or replay_hashes != summary["full_replay_sha256"]
        or len(four_starts) != summary["legal_windows"]
        or len(states) != summary["rows"]
    ):
        raise ValueError("The full-state bank differs from the Phase I comparison")
    return states, ledger, four_starts, ordered_hash


def legal_starts(seq, horizon):
    """Require every edge within a window to stay in the same sequence."""
    starts = torch.arange(len(seq) - horizon, device=seq.device)
    same = torch.ones_like(starts, dtype=torch.bool)
    for offset in range(horizon):
        same &= seq[starts + offset].eq(seq[starts + offset + 1])
    return starts[same]


def teacher_alignment(tokens, greedy, positions):
    """The state that predicts a scored token must be on the greedy trajectory."""
    return tokens[positions].eq(greedy[positions - 1]).int().cumprod(dim=-1).bool()


def draw_windows(starts, steps, batch, seed, window_limit=None):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    starts = starts.cpu()
    order = starts[torch.randperm(len(starts), generator=rng)]
    if window_limit is not None:
        order = order[:window_limit]
    count = steps * batch
    if count > len(order):
        repeats = order[torch.randint(len(order), (count - len(order),), generator=rng)]
        order = torch.cat((order, repeats))
    return order[:count].reshape(steps, batch)


@dataclass
class Panel:
    problems: list
    domains: list
    initial: torch.Tensor
    exact: torch.Tensor
    anchor: torch.Tensor
    targets: torch.Tensor
    fp32_readout_targets: torch.Tensor
    hashes: dict


def development_panels(device):
    panels = {}
    for offset, name in BANKS.items():
        archive = PHASE1 / name
        oracle_path = PHASE1 / EVALS[offset]
        panel_file = PHASE1 / PANEL
        bank, path, inputs, eligible, positions = development_rows(archive, panel_file)
        receipt = json.loads(oracle_path.read_text())
        archive_sha = file_digest(archive)
        panel_sha = file_digest(panel_file)
        if archive_sha != receipt["archive_sha256"] or panel_sha != receipt["manifest_sha256"]:
            raise ValueError("The Phase I BF16 trajectory differs from its oracle receipt")
        depth = path.shape[1] - 1
        if not eligible.all() or depth != 6:
            raise ValueError("Each development path must contain six aligned proposal labels")
        greedy = bank["greedy"][path[:, 1:]]
        fp32 = []
        for index, (old, current) in enumerate(zip(receipt["eligible"], positions, strict=True)):
            if any(old[key] != current[key] for key in ("problem", "depth", "domain", "archive_row")):
                raise ValueError("The archived oracle row identity changed")
            if old["bf16_teacher"] != int(greedy.flatten()[index]):
                raise ValueError("The archived BF16 teacher label changed")
            fp32.append(old["fp32_winner"])
        panels[offset] = Panel(
            [p["problem"] for p in positions[::depth]],
            [p["domain"] for p in positions[::depth]],
            bank["final"][path[:, 0]].to(device),
            bank["final"][path[:, 1:]].to(device),
            inputs[:, 1].to(device),
            greedy.to(device),
            torch.tensor(fp32, dtype=torch.long, device=device).reshape_as(greedy),
            {"archive": archive_sha, "panel": panel_sha, "oracle": file_digest(oracle_path)},
        )
    if panels[0].problems != panels[12].problems or panels[0].domains != panels[12].domains:
        raise ValueError("The two anchor panels do not contain the same paired prompts")
    return panels


@dataclass
class Basis:
    rank: int
    center: torch.Tensor
    encoder: torch.Tensor
    decoder: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor
    full_head: tuple[torch.Tensor, torch.Tensor] | None


def projection(checkpoint, rank, device, with_full_head=False):
    center = checkpoint["mean"].to(device)
    encoder = checkpoint["encoder"][:, :rank].contiguous().to(device)
    decoder = checkpoint["decoder"][:, :rank].contiguous().to(device)
    weight = checkpoint["head_weight"][:, :rank].contiguous().to(device)
    bias = checkpoint["head_bias"].to(device)
    full_head = None
    if with_full_head:
        _, target_weight, target_bias = load_frozen_head(MODEL)
        target_weight = target_weight.to(device=device, dtype=torch.float32)
        target_bias = None if target_bias is None else target_bias.to(device=device, dtype=torch.float32)
        full_head = target_weight @ decoder, F.linear(center, target_weight, target_bias)
    return Basis(rank, center, encoder, decoder, weight, bias, full_head)


def project_bank(states, basis):
    return torch.cat([(block.float() - basis.center) @ basis.encoder for block in states.split(8192)])


def make_affine(coords, ledger, checkpoint, embedding, basis):
    if basis.rank == checkpoint["encoder"].shape[1]:
        return tuple(x.to(coords.device) for x in checkpoint["affine"])
    return ridge(coords, embedding, ledger["token"], ledger["seq"])


def data_receipt(summary, checks, shared, checkpoint_sha, bank, panels):
    states, ledger, four_starts, fingerprint = bank
    cohorts = {}
    for horizon in (2, 4, 6):
        starts = legal_starts(ledger["seq"], horizon)
        if horizon == 4 and not torch.equal(starts, four_starts):
            raise ValueError("The new continuity check changes the frozen four-step windows")
        positions = starts[:, None] + torch.arange(1, horizon + 1, device=starts.device)
        aligned = teacher_alignment(ledger["token"], ledger["greedy"], positions)
        cohorts[str(horizon)] = dict(
            legal_windows=len(starts),
            legal_window_sha256=sha256(torch.stack((ledger["seq"][starts], starts), dim=1).cpu().numpy().tobytes()),
            greedy_aligned_windows_by_depth=aligned.sum(dim=0).tolist(),
        )
    return dict(
        full_state_shape=list(states.shape),
        full_state_dtype=str(states.dtype),
        frozen_four_window_ids_sha256=fingerprint,
        full_replay_sha256=summary["full_replay_sha256"],
        phase1_fit_sha256=checks["fit_summary_sha256"],
        shared_sha256=checks["fit_shared_sha256"],
        pod_checkpoint_sha256=checkpoint_sha,
        shortlist_size=shared["shortlist"].numel(),
        shortlist_ids_sha256=sha256(shared["shortlist"].numpy().tobytes()),
        anchor_provenance={str(key): val.hashes for key, val in panels.items()},
        training_windows=cohorts,
    )

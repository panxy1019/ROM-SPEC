"""Measure representation and rollout errors on archived aligned Qwen3-8B trajectories."""
import argparse
import csv
import json
import os
from pathlib import Path
from itertools import takewhile

import torch
import torch.nn.functional as F

from benchmarks.fit_rom import load_frozen_head, load_states
from benchmarks.paired_rom import file_digest, save_json
from benchmarks.state_certificate import problem_anchors, problem_metadata
from src.certificate import StateCertificate
from src.rom import ROMSpec

RANKS = (16, 32, 64, 128, 256, 512, 1024)
SHORTLISTS = (2048, 4096, 8192, 16384, 32768)
ARCHIVE = Path("artifacts/qwen-states.pt")
METADATA = ARCHIVE.with_suffix(".json")
ROM = Path("artifacts/qwen-scaled.pt")
CERTIFICATE = Path("artifacts/qwen-scaled-tree-cert-rank-routing.pt")
MODEL = Path("models/Qwen3-8B")


def aligned_rows(bank, certificate, archive_path, manifest_path):
    horizon = certificate.metadata["depth"] + 1
    problems = problem_metadata(bank, manifest_path)
    ids, anchors = problem_anchors(bank, problems, 2, horizon, certificate.metadata["anchor_seed"]+2)
    if ids != certificate.metadata["heldout_problem_ids"]:
        raise ValueError(f"Archived split or anchor seed changed: {archive_path}")
    path = anchors[:, None] + torch.arange(horizon)
    inputs = bank["token"][path].long()
    labels = bank["greedy"][path].long()
    eligible = inputs[:, 1:].eq(labels[:, :-1]).cumprod(dim=1).bool()
    domains = [problems[int(bank["seq"][row])]["domain"] for row in anchors]
    positions = [dict(problem=ids[i], domain=domains[i], depth=j+1, archive_row=int(path[i, j+1]))
                 for i, j in eligible.nonzero().tolist()]
    return path, inputs, eligible, positions


def score(logits, reference, competitor, fp32_margin, teacher, token_ids=None):
    """Logit errors use the fixed reference winner and its reference runner-up."""
    if token_ids is None:
        hits = logits.argmax(dim=-1).eq(reference)
        ids5 = logits.topk(5, dim=-1).indices
        chosen = logits.argmax(dim=-1)
        reference_value = logits.gather(1, reference[:, None]).squeeze(1)
        runner_value = logits.gather(1, competitor[:, None]).squeeze(1)
        coverage = torch.ones_like(hits)
        runner_coverage = coverage
    else:
        chosen = token_ids[logits.argmax(dim=-1)]
        hits = chosen.eq(reference)
        ids5 = token_ids[logits.topk(5, dim=-1).indices]
        selector = reference[:, None].eq(token_ids)
        runner_selector = competitor[:, None].eq(token_ids)
        coverage = selector.any(dim=-1)
        runner_coverage = runner_selector.any(dim=-1)
        reference_value = (logits * selector).sum(dim=-1)
        runner_value = (logits * runner_selector).sum(dim=-1)
    nll = logits.logsumexp(dim=-1) - reference_value
    error = fp32_margin - (reference_value-runner_value)
    return dict(hit=hits, top5=(ids5==reference[:, None]).any(dim=-1), teacher_hit=chosen.eq(teacher),
                winner=chosen, covered=coverage, runner_covered=runner_coverage, nll=nll, signed_pair_error=error)


def record(result, positions, name, rank, shortlist, errors=None):
    vals = {key: v.tolist() for key, v in result.items()}
    values = None if errors is None else errors.tolist()
    out = []
    for i, pos in enumerate(positions):
        row = dict(pos, arm=name, rank=rank, shortlist=shortlist, **{key: v[i] for key, v in vals.items()})
        if not row["covered"]:
            row["nll"] = None
        if not row["covered"] or not row["runner_covered"]:
            row["signed_pair_error"] = None
        row["relative_hidden_error"] = None if values is None else values[i]
        out.append(row)
    return out


def aggregate(rows):
    groups = {}
    for row in rows:
        prefix = (row["arm"], row["rank"], row["shortlist"])
        for key in (("all", "all"), ("all", row["depth"]), (row["domain"], "all")):
            groups.setdefault(prefix + key, []).append(row)
    result = []
    for (arm, rank, width, domain, depth), records in groups.items():
        n = len(records)
        covered = sum(r["covered"] for r in records)
        margin = [abs(r["signed_pair_error"]) for r in records if r["signed_pair_error"] is not None]
        nll = [r["nll"] for r in records if r["nll"] is not None]
        errors = [r["relative_hidden_error"] for r in records if r["relative_hidden_error"] is not None]
        paths = {}
        for row in records:
            paths.setdefault(row["problem"], []).append((row["depth"], row["hit"]))
        prefix_lengths = [sum(1 for _ in takewhile(lambda item: item[1], sorted(path)))
                          for path in paths.values()] if depth == "all" else None
        result.append(dict(arm=arm, rank=rank, shortlist=width, domain=domain, depth=depth, positions=n,
                           problems=len(paths), winner_hits=sum(r["hit"] for r in records),
                           winner_accuracy=sum(r["hit"] for r in records)/n, coverage=covered/n,
                           accuracy_when_covered=sum(r["hit"] for r in records)/covered if covered else None,
                           top5_accuracy=sum(r["top5"] for r in records)/n,
                           bf16_teacher_accuracy=sum(r["teacher_hit"] for r in records)/n,
                           mean_nll_when_covered=sum(nll)/len(nll) if nll else None,
                           mean_abs_true_pair_error=sum(margin)/len(margin) if margin else None,
                           mean_relative_hidden_error=sum(errors)/len(errors) if errors else None,
                           mean_greedy_prefix_matches=sum(prefix_lengths)/len(prefix_lengths) if prefix_lengths else None))
    return result


def development_rows(archive, panel_file):
    receipt = json.loads(archive.with_name("receipt.json").read_text())
    if file_digest(archive) != receipt["states_sha256"] or file_digest(panel_file) != receipt["manifest_file_sha256"]:
        raise ValueError("Frozen development states or panel changed")
    bank = torch.load(archive, mmap=True, map_location="cpu", weights_only=True)
    panel = json.loads(panel_file.read_text())
    keys = panel["selected"]
    path = torch.arange(len(keys)*receipt["depths"]).reshape(len(keys), receipt["depths"])
    if not torch.equal(bank["seq"][path], torch.arange(len(keys))[:,None].expand_as(path)):
        raise ValueError("Development row ordering differs from the frozen cohort")
    inputs = bank["token"][path]
    eligible = inputs[:,1:].eq(bank["greedy"][path][:,:-1]).cumprod(dim=1).bool()
    assert eligible.all()
    positions = [dict(problem=keys[i]["id"], domain=keys[i]["domain"], depth=j+1, archive_row=int(path[i,j+1]))
                 for i,j in eligible.nonzero().tolist()]
    return bank, path, inputs, eligible, positions


@torch.inference_mode()
def main(dev_archive=None, panel_file=None):
    out = Path(os.environ["ROM_NEXT_RUN"])
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    fit_bank = load_states(ARCHIVE)
    cert = StateCertificate.load(CERTIFICATE)
    if file_digest(ROM) != cert.metadata["rom_sha256"]:
        raise ValueError("The loaded ROM differs from the deployed certificate")
    rom = ROMSpec.load(ROM, device=device, dtype=torch.float32)
    cert.validate(rom)
    if dev_archive is None:
        bank = fit_bank
        archive_file, manifest_file = ARCHIVE, METADATA
        path, consumed, eligible, positions = aligned_rows(bank, cert, archive_file, manifest_file)
        assert len(positions) == 288
    else:
        archive_file, manifest_file = dev_archive, panel_file
        bank, path, consumed, eligible, positions = development_rows(archive_file, manifest_file)
    fit = fit_bank["final"][fit_bank["split"] == 0].to(device=device, dtype=torch.float32)
    mean = fit.mean(0)
    fit -= mean
    norm2 = fit.square().sum()
    # A shared scalar feature scale gives the same POD directions as unscaled centered states.
    _, vectors = torch.linalg.eigh((fit.T @ fit) / len(fit))
    basis = vectors[:, -max(RANKS):].flip(1).contiguous()
    fit_coords = fit @ basis
    energies = fit_coords.square().sum(dim=0).cumsum(dim=0) / norm2
    del fit, fit_coords, vectors
    print("Nested POD fit on split zero", flush=True)
    _, weight, bias = load_frozen_head(MODEL)
    w = weight.to(device=device, dtype=torch.float32)
    if bias is not None:
        bias = bias.to(device=device, dtype=torch.float32)
    h = bank["final"][path[:, 1:]][eligible].to(device=device, dtype=torch.float32)
    teacher = bank["greedy"][path[:, 1:]][eligible].to(device)
    center_head = F.linear(mean, w, bias)
    logits = F.linear(h, w, bias)
    ordered = logits.topk(2, dim=-1)
    reference = logits.argmax(dim=1)
    competitor = torch.where(ordered.indices[:, 0].eq(reference), ordered.indices[:, 1], ordered.indices[:, 0])
    margin = ordered.values[:, 0] - ordered.values[:, 1]
    for i, (ref, other, tgt, m) in enumerate(zip(reference.tolist(), competitor.tolist(),
                                                  teacher.tolist(), margin.tolist())):
        positions[i].update(fp32_winner=ref, fp32_runner=other, bf16_teacher=tgt, fp32_margin=m)
    shortlist = rom.shortlist_ids(size=max(SHORTLISTS))
    rows = record(score(logits, reference, competitor, margin, teacher), positions, "O0_full_state", 4096, "full")
    for width in SHORTLISTS:
        ids = shortlist[:width]
        result = score(logits[:, ids], reference, competitor, margin, teacher, ids)
        rows.extend(record(result, positions, "O1_full_state", 4096, str(width)))
    del logits

    proj = h - mean
    coordinates, head = proj @ basis, w @ basis
    norms = proj.norm(dim=-1).clamp_min(1e-9)
    for rank in RANKS:
        z = coordinates[:, :rank].contiguous()
        head_at_rank = head[:, :rank].contiguous()
        error = (proj-z @ basis[:, :rank].T).norm(dim=-1) / norms
        values = F.linear(z, head_at_rank, center_head)
        rows.extend(record(score(values, reference, competitor, margin, teacher), positions, "O2_refit_POD", rank,
                           "full", error))
        for width in (SHORTLISTS if rank==128 else (8192,)):
            ids = shortlist[:width]
            result = score(values[:, ids], reference, competitor, margin, teacher, ids)
            rows.extend(record(result, positions, "O3_refit_POD", rank, str(width), error))

    # The production factorial holds the archived rank, basis, and token inputs fixed.
    states = bank["final"][path].to(device)
    exact = rom.encode(h)
    state = rom.initial_state(states[:, 0])
    predictions = []
    for tokens in consumed[:, 1:].T:
        state = rom.advance(state, tokens.to(device))
        predictions.append(state.z)
    predicted = torch.stack(predictions, dim=1)[eligible.to(device)]
    exact_physical = rom.reconstruct_final(exact)
    predicted_physical = rom.reconstruct_final(predicted)
    projection_residual = h - exact_physical
    rollout_residual = exact_physical - predicted_physical
    decision_direction = w[reference] - w[competitor]
    project_pair = (decision_direction * projection_residual).sum(-1)
    rollout_pair = (decision_direction * rollout_residual).sum(-1)
    exact_pair = (decision_direction * (h - predicted_physical)).sum(-1)
    torch.testing.assert_close(project_pair + rollout_pair, exact_pair, rtol=3e-4, atol=4e-5)
    for i, (a,b,c,e) in enumerate(zip(project_pair.tolist(), rollout_pair.tolist(), exact_pair.tolist(),
                                    (predicted-exact).square().mean(-1).sqrt().tolist())):
        positions[i].update(pair_error_projection=a, pair_error_rollout=b, pair_error_sum=c, latent_rmse=e)
    for latent, actual, full_arm, short_arm in (
        (exact, exact_physical, "O2_v0", "O3_v0"),
        (predicted, predicted_physical, "O4_v0", "O5_v0"),
    ):
        logits = rom.logits(latent)
        error = (h - actual).norm(dim=-1) / norms
        rows.extend(record(score(logits, reference, competitor, margin, teacher), positions, full_arm,
                           128, "full", error))
        ids = shortlist[:8192]
        rows.extend(record(score(logits[:, ids], reference, competitor, margin, teacher, ids), positions,
                           short_arm, 128, "8192", error))
    # Align optional production-decomposition columns for every row in the raw export.
    schema = list(dict.fromkeys(key for row in rows for key in row))
    with (out/"positions.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema)
        writer.writeheader()
        writer.writerows(rows)
    stats = aggregate(rows)
    with (out/"metrics.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    save_json(out/"summary.json", dict(
        phase="historical_diagnostic" if dev_archive is None else "development",
        archive_sha256=file_digest(archive_file), manifest_sha256=file_digest(manifest_file),
        fit_source_sha256=file_digest(ARCHIVE),
        rom_sha256=file_digest(ROM), certificate_sha256=file_digest(CERTIFICATE),
        sort_tie="argmax on rows in full vocabulary or recorded fit-frequency order",
        reference="archived BF16 hidden state with full frozen FP32 head",
        eligible=positions, fit_rows=int(fit_bank["split"].eq(0).sum()),
        retained_energy={str(rank): float(energies[rank-1]) for rank in RANKS}, metrics=stats,
        device=torch.cuda.get_device_name(device), torch=torch.__version__))
    print(f"Scored {len(positions)} aligned positions with {len(rows)} audited point-arm observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-states",type=Path)
    parser.add_argument("--panel",type=Path, default=Path("results/raw/E3-Q8-development-split-001/development_cohort.json"))
    args = parser.parse_args()
    main(args.development_states,args.panel)

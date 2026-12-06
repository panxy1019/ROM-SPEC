"""Extend a POD with frozen-head discrimination and orthogonal hidden residuals."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import linear, normalize

from benchmarks.fit_rom import load_frozen_head, load_states
from src.rom import ROMSpec


def remove_span(rows, basis):
    remainder = rows - (rows @ basis) @ basis.T
    return remainder - (remainder @ basis) @ basis.T


def leading_rows(rows, rank):
    _, _, vectors = torch.pca_lowrank(rows, q=rank + 12, center=False, niter=2)
    return vectors[:, :rank]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3-8B")
    p.add_argument("--rom", default="artifacts/qwen-scaled.pt")
    p.add_argument("--states", default="artifacts/qwen-states.pt")
    p.add_argument("--output", default="artifacts/qwen-enriched-head-init.pt")
    p.add_argument("--rank", type=int, default=256)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.manual_seed(746)
    device = torch.device(args.device)
    rom = ROMSpec.load(args.rom, device=device)
    states = load_states(Path(args.states))
    _, native, _ = load_frozen_head(Path(args.model))
    native = native.to(device)
    original = rom.rank
    added = args.rank - original
    if added < 2 or rom.config["dynamics"] != "swiglu" or rom.requires_middle:
        raise ValueError("enrichment requires a larger final-state SwiGLU subspace")
    train = states["split"].eq(0)
    rows, labels = states["final"][train], states["greedy"][train].to(device)
    rows = rows.to(device)
    normalized = (rows.float() - rom.center) / rom.feature_scale
    shortlist = rom.shortlist_ids(size=8192)
    W, bias = rom._head(shortlist)
    targets = torch.cat([shortlist[linear(z, W, bias).argmax(1)]
                         for z in rom.encode(rows).split(256)])
    misses = labels.ne(targets)
    normals = (native[labels[misses]].float() - native[targets[misses]].float()) * rom.feature_scale
    normals = normalize(remove_span(normals, rom.basis), dim=-1)
    discriminative = leading_rows(normals, added // 2)
    first = torch.linalg.qr(torch.cat((rom.basis, discriminative), dim=1), mode="reduced").Q
    residuals = remove_span(normalized, first)
    tail = leading_rows(residuals, added - added//2)
    new_modes = torch.linalg.qr(torch.cat((first, tail), dim=1), mode="reduced").Q[:, original:]
    modes = torch.cat((rom.basis, new_modes), 1)
    orthogonal_error = float((modes.T @ modes - torch.eye(args.rank, device=device)).abs().max())
    scales = (normalized @ new_modes).square().mean(dim=0).sqrt().clamp_min(1e-4)
    head_extension = []
    adapted_decoder = (new_modes * scales) * rom.feature_scale[:, None]
    for rows_native in native.split(4096):
        head_extension.append(rows_native.float() @ adapted_decoder)
    new_head = torch.cat((rom.head_weight, torch.cat(head_extension)), dim=1)
    ridge = rom.ridge_weight.new_zeros((args.rank + rom.embedding_lookup.shape[1], args.rank))
    ridge[:original, :original] = rom.ridge_weight[:original]
    ridge[args.rank:, :original] = rom.ridge_weight[original:]
    ridge_bias = rom.ridge_bias.new_zeros(args.rank)
    ridge_bias[:original] = rom.ridge_bias
    config = dict(rom.config, rank=args.rank, parent_rank=original, basis_mode="logit_enriched",
                  head_normals=added//2, residual_modes=added-added//2)
    config.pop("calibration", None)
    buffers = {name: getattr(rom, name) for name in rom._buffers_for_archive}
    buffers.update(
        basis=modes, latent_scale=torch.cat((rom.latent_scale, scales)), head_weight=new_head,
        ridge_weight=ridge, ridge_bias=ridge_bias, error_thresholds=rom.error_thresholds[:, :0],
    )
    result = ROMSpec(config, buffers).to(device)
    result.residual.up.weight.zero_()
    result.residual.up.weight[:, :original] = rom.residual.up.weight[:, :original]
    result.residual.up.weight[:, args.rank:] = rom.residual.up.weight[:, original:]
    result.residual.up.bias.copy_(rom.residual.up.bias)
    result.residual.down.weight[:original] = rom.residual.down.weight
    result.residual.down.bias[:original] = rom.residual.down.bias
    one = torch.arange(12, device=device)
    initial = rom.initial_state(rows[one])
    expanded = result.initial_state(rows[one])
    next_tokens = labels[one]
    torch.testing.assert_close(
        rom.advance(initial, next_tokens).z, result.advance(expanded, next_tokens).z[:, :original],
        rtol=2e-4, atol=2e-4,
    )
    result.save(args.output)
    audit = {
        "fit_rows": len(rows), "head_disagreements": int(misses.sum()), "rank": args.rank,
        "orthogonality_max_abs_error": orthogonal_error,
        "oracle": {},
    }
    evaluation = states["split"].eq(2)
    probe = states["final"][evaluation].to(device)
    desired = states["greedy"][evaluation].to(device)
    for name, model in (("POD", rom), ("enriched", result)):
        correct = 0
        for block, gold in zip(probe.split(32), desired.split(32)):
            correct += int(model.logits(model.encode(block)).argmax(-1).eq(gold).sum())
        audit["oracle"][name] = {"tokens": len(desired), "matches": correct}
    Path("results/qwen-enriched-head-basis.json").write_text(json.dumps(audit, indent=2))
    print(audit, flush=True)


if __name__ == "__main__":
    main()

"""Fit a CPU ROM from disjoint teacher trajectory splits and frozen target weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open

from src.rom import ROMSpec


def load_states(path: Path, min_rows: int = 12000) -> dict[str, torch.Tensor]:
    states = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    required = ("final", "token", "greedy", "seq", "split")
    if any(name not in states for name in required):
        raise ValueError(f"state file must contain {required}")
    hidden = states["final"]
    rows = len(hidden)
    if hidden.ndim != 2 or rows < min_rows or not hidden.is_floating_point():
        raise ValueError(f"expected at least {min_rows} floating-point final hidden rows")
    if "middle" in states and states["middle"].shape != hidden.shape:
        raise ValueError("middle and final hidden rows must align")
    for name in required[1:]:
        vector = states[name]
        if vector.shape != (rows,) or vector.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError(f"{name} must be an integer vector aligned to the hidden rows")
    seq, split = states["seq"], states["split"]
    boundaries = torch.cat((torch.ones(1, dtype=torch.bool), seq[1:].ne(seq[:-1])))
    if seq[boundaries].unique().numel() != int(boundaries.sum()):
        raise ValueError("each sequence must occupy one contiguous interval")
    if torch.any(seq[1:].eq(seq[:-1]) & split[1:].ne(split[:-1])):
        raise ValueError("each sequence must belong to exactly one split")
    if set(split.tolist()) != {0, 1, 2}:
        raise ValueError("fit, certificate, and held-out splits must all be present")
    return states


def load_frozen_head(model: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Read just embedding and head tensors from indexed or monolithic safetensors."""
    embed_key, head_key, bias_key = "model.embed_tokens.weight", "lm_head.weight", "lm_head.bias"
    keys = {embed_key, head_key, bias_key}
    index = model / "model.safetensors.index.json"
    tensors = {}
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        files = {model / weight_map[key] for key in keys.intersection(weight_map)}
    else:
        files = set(model.glob("*.safetensors"))
    for path in sorted(files):
        with safe_open(path, framework="pt", device="cpu") as file:
            for key in keys.intersection(file.keys()):
                tensors[key] = file.get_tensor(key)

    if embed_key not in tensors:
        raise ValueError(f"target embedding tensor is absent from {model}")
    if head_key not in tensors:
        config = json.loads((model / "config.json").read_text())
        if not config.get("tie_word_embeddings"):
            raise ValueError(f"target LM head tensor is absent from {model}")
        tensors[head_key] = tensors[embed_key]
    return tensors[embed_key], tensors[head_key], tensors.get(bias_key)


def _pod(matrix: torch.Tensor, rank: int, seed: int) -> torch.Tensor:
    limit = min(matrix.shape)
    if not 1 <= rank <= limit:
        raise ValueError(f"rank {rank} exceeds matrix dimensions {tuple(matrix.shape)}")
    if limit <= rank + 24:
        return torch.linalg.svd(matrix, full_matrices=False).Vh[:rank].mT.contiguous()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        _, _, modes = torch.pca_lowrank(matrix, q=rank + 16, center=False, niter=2)
    return modes[:, :rank].contiguous()


def _center_scaled(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = rows.mean(dim=0)
    rows.sub_(mean)
    scale = rows.square().mean().sqrt().clamp_min(1e-6)
    rows.div_(scale)
    return rows, mean, scale


def _basis(states, fit_rows, transitions, rank, basis_mode, seed):
    final = states["final"].index_select(0, fit_rows).float()
    final, center, scale = _center_scaled(final)
    scale = scale.expand(final.shape[1])
    matrix = final
    if basis_mode == "fused":
        middle = states["middle"].index_select(0, fit_rows).float()
        middle, aux_center, aux_scale = _center_scaled(middle)
        matrix = torch.cat((final, middle), dim=-1)
        center = torch.cat((center, aux_center))
        scale = torch.cat((scale, aux_scale.expand(middle.shape[1])))

    if basis_mode == "residual" and rank > 1:
        first_rank = min(rank - 1, max(1, (3 * rank) // 4))
        leading = _pod(matrix, first_rank, seed)
        innovations = states["final"].index_select(0, transitions + 1).float()
        innovations.sub_(states["final"].index_select(0, transitions).float()).div_(scale)
        innovations.sub_((innovations @ leading) @ leading.mT)
        trailing = _pod(innovations, rank - first_rank, seed + 1)
        vectors = torch.linalg.qr(torch.cat((leading, trailing), dim=1), mode="reduced").Q
    else:
        vectors = _pod(matrix, rank, seed)

    projected = matrix @ vectors
    latent_scale = projected.square().mean(dim=0).sqrt().clamp_min(1e-4)
    fit_energy = float(projected.square().sum() / matrix.square().sum().clamp_min(1e-12))
    return vectors.contiguous(), center, scale.clone(), latent_scale, projected / latent_scale, fit_energy


def _embedding_table(weights, tokens, rank, chunk, seed):
    rows = weights.index_select(0, tokens).float()
    center = rows.mean(dim=0)
    rows.sub_(center)
    rank = min(rank, *rows.shape)
    basis = _pod(rows, rank, seed)
    scale = (rows @ basis).square().mean(dim=0).sqrt().clamp_min(1e-4)
    projection = basis / scale
    offset = center @ projection
    table = torch.empty((len(weights), rank), dtype=torch.float32)
    for start in range(0, len(weights), chunk):
        stop = min(start + chunk, len(weights))
        table[start:stop] = weights[start:stop].float() @ projection - offset
    return table


def _project_head(weights, original_bias, decoder, center, chunk):
    rank = decoder.shape[1]
    head = torch.empty((len(weights), rank), dtype=torch.float32)
    offset = torch.empty(len(weights), dtype=torch.float32)
    for start in range(0, len(weights), chunk):
        stop = min(start + chunk, len(weights))
        block = weights[start:stop].float()
        head[start:stop] = block @ decoder
        offset[start:stop] = block @ center
        if original_bias is not None:
            offset[start:stop] += original_bias[start:stop].float()
    return head, offset


def _teacher_ema(z, seq, split, decay):
    ema = z.clone()
    for row in range(1, len(z)):
        if split[row] == 0 and seq[row] == seq[row - 1]:
            ema[row] = torch.lerp(z[row], ema[row - 1], decay)
    return ema


def _ridge(inputs, target, penalty):
    x_mean = inputs.mean(dim=0)
    y_mean = target.mean(dim=0)
    x = (inputs - x_mean).double()
    y = (target - y_mean).double()
    gram = (x.mT @ x) / len(x)
    gram.diagonal().add_(penalty)
    weights = torch.linalg.solve(gram, (x.mT @ y) / len(x)).float()
    return weights, y_mean - x_mean @ weights


def fit_rom(
    states, embedding_weights, head_weights, native_bias, *, rank, basis_mode="final",
    dynamics="ridge", embedding_rank=64, penalty=1e-3, network_hidden=128,
    expert_count=3, memory_decay=0.85, epochs=8, batch_size=256, chunk=4096, seed=2039,
):
    if basis_mode not in ("final", "fused", "residual") or dynamics not in ("ridge", "swiglu", "moe", "ema"):
        raise ValueError("unsupported basis mode or dynamics")
    if basis_mode == "fused" and "middle" not in states:
        raise ValueError("fused POD requires recorded middle hidden states")

    started = perf_counter()
    torch.manual_seed(seed)
    final = states["final"]
    width = final.shape[1]
    if head_weights.ndim != 2 or head_weights.shape[1] != width or len(embedding_weights) != len(head_weights):
        raise ValueError("target head and embedding must align to teacher states and vocabulary")
    seq, split = states["seq"], states["split"]
    tokens = states["token"].long()
    fit = split.eq(0)
    transitions = (fit[:-1] & fit[1:] & seq[:-1].eq(seq[1:])).nonzero(as_tuple=True)[0]
    if transitions.numel() == 0:
        raise ValueError("no fit transitions occur within a sequence")
    fit_rows = fit.nonzero(as_tuple=True)[0]
    vectors, center, scale, latent_scale, fit_z, energy = _basis(
        states, fit_rows, transitions, rank, basis_mode, seed
    )
    z = torch.zeros((len(final), rank))
    z[fit_rows] = fit_z
    reduced_embeddings = _embedding_table(
        embedding_weights, tokens[transitions + 1], embedding_rank, chunk, seed + 2
    )
    consumed = reduced_embeddings.index_select(0, tokens[transitions + 1])
    ema = _teacher_ema(z, seq.tolist(), split.tolist(), memory_decay) if dynamics == "ema" else z
    items = (z[transitions], consumed, ema[transitions]) if dynamics == "ema" else (z[transitions], consumed)
    inputs = torch.cat(items, dim=-1)
    target = z[transitions + 1]
    ridge_weight, ridge_bias = _ridge(inputs, target, penalty)
    decoder = vectors[:width] * scale[:width, None] * latent_scale[None, :]
    head, bias = _project_head(head_weights, native_bias, decoder, center[:width], chunk)

    vocab_size = len(head_weights)
    greedy_counts = torch.bincount(states["greedy"][fit_rows].long(), minlength=vocab_size)
    input_counts = torch.bincount(tokens[fit_rows], minlength=vocab_size)
    ranked_ids = (2 * greedy_counts + input_counts).argsort(descending=True, stable=True)[:8192]
    config = {
        "shortlist_ids": ranked_ids.tolist(),
        "shortlist_source": "two times fit greedy count plus fit actual-token count",
        "rank": rank, "hidden_size": width, "basis_mode": basis_mode, "dynamics": dynamics,
        "network_hidden": network_hidden, "expert_count": expert_count, "memory_decay": memory_decay,
        "seed": seed, "fit_rows": len(fit_rows), "fit_transitions": len(transitions),
        "fit_feature_energy": energy, "vocab_size": len(head_weights),
    }
    buffers = {
        "basis": vectors, "center": center, "feature_scale": scale, "latent_scale": latent_scale,
        "embedding_lookup": reduced_embeddings, "head_weight": head, "head_bias": bias,
        "ridge_weight": ridge_weight, "ridge_bias": ridge_bias,
        "error_thresholds": torch.empty((2, 0), dtype=torch.float32),
    }
    rom = ROMSpec(config, buffers)
    base = inputs @ ridge_weight + ridge_bias
    if rom.residual is not None:
        optimizer = torch.optim.AdamW(rom.residual.parameters(), lr=2e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(seed + 3)
        for _ in range(epochs):
            for step in torch.randperm(len(inputs), generator=generator).split(batch_size):
                error = base[step] + rom.residual(inputs[step]) - target[step]
                optimizer.zero_grad(set_to_none=True)
                error.square().mean().backward()
                optimizer.step()

    with torch.no_grad():
        prediction = base if rom.residual is None else base + rom.residual(inputs)
        rom.config["fit_one_step_latent_rmse"] = float((prediction - target).square().mean().sqrt())
        rom.config["fit_wall_seconds"] = perf_counter() - started
    return rom.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--basis", choices=("final", "fused", "residual"), default="final")
    parser.add_argument("--dynamics", choices=("ridge", "swiglu", "moe", "ema"), default="ridge")
    parser.add_argument("--min-rows", type=int, default=12000)
    parser.add_argument("--embedding-rank", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--experts", type=int, default=3)
    parser.add_argument("--ema-decay", type=float, default=0.85)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--seed", type=int, default=2039)
    args = parser.parse_args()
    if min(args.rank, args.min_rows, args.embedding_rank, args.hidden, args.experts, args.batch_size, args.vocab_chunk) < 1:
        parser.error("ranks, sizes, and chunk lengths must be positive")
    if not 0 <= args.ema_decay < 1 or args.epochs < 1 or args.ridge <= 0:
        parser.error("require positive epochs and ridge penalty, and EMA decay in [0, 1)")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    states = load_states(args.states, min_rows=args.min_rows)
    embedding, head, bias = load_frozen_head(args.model)
    print(f"Fitting {args.basis}/{args.dynamics} rank {args.rank} from {len(states['final']):,} rows", flush=True)
    rom = fit_rom(
        states, embedding, head, bias, rank=args.rank, basis_mode=args.basis,
        dynamics=args.dynamics, embedding_rank=args.embedding_rank, penalty=args.ridge,
        network_hidden=args.hidden, expert_count=args.experts, memory_decay=args.ema_decay,
        epochs=args.epochs, batch_size=args.batch_size, chunk=args.vocab_chunk, seed=args.seed,
    )
    rom.config.update({"states": str(args.states), "target_model": str(args.model)})
    rom.save(args.output)
    print(json.dumps({key: value for key, value in rom.config.items() if key != "shortlist_ids"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

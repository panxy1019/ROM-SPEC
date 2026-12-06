"""Reduced-rank linear fusion shared by the two draft teachers."""

import torch
from torch import nn
from torch.nn import functional as F


def directions(x, rank):
    return torch.pca_lowrank(x, q=min(rank + 24, *x.shape), niter=3, center=False)[2]


def fit_shared_context(shared, samples, ranks):
    """Project balanced stacked teacher responses with one encoder per input layer."""
    result = {f"{method}{rank}": [] for method in ("pod", "joint") for rank in ranks}
    device = next(iter(shared.values())).device
    max_rank = max(ranks)
    width = samples[0].shape[-1]
    if (min(ranks) <= 0 or len(shared) < 2 or
            any(w.shape != (width, len(samples) * width) for w in shared.values())):
        raise ValueError("Teacher weights must have compatible grouped context maps")
    for layer, sample in enumerate(samples):
        x = sample.to(device=device, dtype=torch.float32)
        center = x.mean(0)
        x = x - center
        weights = [w[:, width * layer:width * (layer + 1)].float() for w in shared.values()]
        projected = [x @ w.T for w in weights]
        scales = [value.square().mean().sqrt().clamp_min(1e-6) for value in projected]
        u = directions(torch.cat([a / b for a, b in zip(projected, scales, strict=True)], dim=1), max_rank)
        blocks = u.split(width)
        e = sum((w.T @ part) / scale for w, part, scale in zip(weights, blocks, scales, strict=True))
        q, triangular = torch.linalg.qr(e, mode="reduced")
        p = directions(x, max_rank)
        for rank in ranks:
            ordinary = p[:, :rank].contiguous()
            reduced = q[:, :rank].contiguous()
            # X Q R U^T = X E U^T. Recover each output block directly
            # from the shared coordinates, without estimating the raw features.
            responses = {
                name: (triangular[:rank, :rank] @ part[:, :rank].T * scale).cpu()
                for name, part, scale in zip(shared, blocks, scales, strict=True)
            }
            result[f"pod{rank}"].append(dict(mean=center.cpu(), basis=ordinary.cpu()))
            result[f"joint{rank}"].append(dict(mean=center.cpu(), basis=reduced.cpu(), response=responses))
    return result


class FactorizedFusion(nn.Module):
    def __init__(self, fc, maps, teacher=None):
        super().__init__()
        weights = fc.weight.float()
        device = weights.device
        self.width = weights.shape[0]
        mean = torch.cat([p["mean"].to(device) for p in maps])
        self.origin = F.linear(mean, weights, fc.bias.float() if fc.bias is not None else None)
        self.factors = []
        for w, p in zip(weights.split(self.width, dim=1), maps, strict=True):
            encode = p["basis"].to(device).contiguous()
            if "response" in p:
                decode = p["response"][teacher].to(device)
            else:
                decode = encode.T @ w.T
            self.factors.append((p["mean"].to(device), encode, decode.bfloat16()))

    def forward(self, x):
        value = self.origin
        for part, (mean, encode, decode) in zip(x.split(self.width, dim=-1), self.factors, strict=True):
            state = ((part.float() - mean) @ encode).to(x.dtype)
            value = value + (state @ decode).float()
        return value.to(x.dtype)


@torch.inference_mode()
def rebase_context_weights(state, old_maps, new_maps):
    """Re-express a trained input projection in another orthonormal context basis."""
    weight = state["context.weight"].float()
    bias = state["context.bias"].float().clone()
    pieces = weight.split([p["basis"].shape[1] for p in old_maps], dim=1)
    result = []
    for before, after, block in zip(old_maps, new_maps, pieces, strict=True):
        original = before["basis"].float()
        encoded = after["basis"].float()
        result.append(block @ (original.T @ encoded))
        bias += block @ ((after["mean"].float() - before["mean"].float()) @ original)
    return dict(state, **{"context.weight": torch.cat(result, dim=1).to(state["context.weight"]),
                          "context.bias": bias.to(state["context.bias"])})

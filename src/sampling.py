"""Categorical target sampling with caller-supplied logical-position uniforms."""
import torch


def uniform_table(values, batch, budget, device):
    """Validate the draws once and place them next to the target logits."""
    draws = torch.as_tensor(values, device=device, dtype=torch.float64)
    if draws.shape != (batch, budget):
        raise ValueError("sampling_uniforms must have shape [batch, budget]")
    if not ((draws >= 0) & (draws < 1)).all():
        raise ValueError("sampling_uniforms must belong to [0, 1)")
    return draws


def categorical_from_uniform(logits, draws):
    """Return the first categorical CDF boundary strictly above each draw."""
    if logits.ndim < 1 or logits.shape[-1] == 0 or logits.shape[:-1] != draws.shape:
        raise ValueError("expect one uniform per nonempty logit vector")
    scores = logits.to(dtype=torch.float64)
    weights = (scores - scores.amax(dim=-1, keepdim=True)).exp_()
    mass = weights.cumsum(dim=-1)
    total = mass[..., -1]
    if not (total.isfinite() & total.gt(0)).all():
        raise ValueError("each sampled target row must have finite positive probability mass")
    boundary = torch.minimum(draws * total, torch.nextafter(total, torch.zeros_like(total)))
    return torch.searchsorted(mass, boundary.unsqueeze(-1), right=True).squeeze(-1)

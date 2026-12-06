"""Prospective logit-error estimates calibrated by whole problem."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor


def features(z: Tensor, scores: Tensor, step: Tensor | int) -> Tensor:
    """Only quantities known before verifier evaluation enter the scale model."""
    z, scores = z.float(), scores.float()
    margin = (scores[..., 0] - scores[..., 1]).clamp_min(0)
    depth = torch.as_tensor(step, device=z.device, dtype=z.dtype).expand(margin.shape).log1p()
    log_margin = margin.log1p()
    log_rms = (torch.linalg.vector_norm(z, dim=-1) / z.shape[-1]**0.5).log1p()
    top_logit = (scores[..., 0] / 10).asinh()
    return torch.stack((depth, log_margin, log_rms, top_logit, depth * log_margin), dim=-1)


def routing_features(z: Tensor, scores: Tensor, normalizer: Tensor, step: Tensor | int) -> Tensor:
    relative_log_prob = (scores.float() - normalizer.float().unsqueeze(-1)).clamp(-30.0, 0.0)
    return torch.cat((features(z, scores, step), relative_log_prob), dim=-1)


def fit_log_scale(x: Tensor, error: Tensor, ridge: float = 0.05) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fit a positive prediction scale using fixed-penalty log-error ridge."""
    valid = torch.isfinite(x).all(dim=-1) & torch.isfinite(error) & error.ge(0)
    x, error = x[valid].double(), error[valid].double()
    if len(x) == 0:
        raise ValueError("the fit split has no finite matched-prefix errors")
    mean = x.mean(dim=0)
    deviation = x.std(dim=0, correction=0).clamp_min(0.01)
    x = (x - mean) / deviation
    y = error.clamp_min(1e-4).log()
    intercept = y.mean()
    gram = (x.mT @ x) / len(x)
    gram.diagonal().add_(ridge)
    coefficient = torch.linalg.solve(gram, (x.mT @ (y - intercept)) / len(x))
    return mean.float(), deviation.float(), coefficient.float(), intercept.float()


def calibration_order_statistic(scores: Tensor, alpha: float) -> tuple[float, int]:
    """Return the conservative split-conformal order statistic and one-based rank."""
    if scores.ndim != 1 or not 0 < alpha < 1:
        raise ValueError("supply a vector of problem scores and alpha in (0, 1)")
    count = scores.numel()
    rank = ceil((count + 1) * (1 - alpha))
    if rank > count:
        return float("inf"), rank
    scores = torch.where(torch.isfinite(scores) & scores.ge(0), scores, torch.inf)
    return float(scores.kthvalue(rank).values), rank


def rom_signature(rom) -> dict:
    fields = (
        "target_model", "basis_mode", "dynamics", "rank", "vocab_size", "hidden_size",
        "fit_rows", "fit_transitions", "seed", "fit_wall_seconds",
    )
    return {key: rom.config.get(key) for key in fields}


@dataclass
class StateCertificate:
    mean: Tensor
    deviation: Tensor
    coefficient: Tensor
    intercept: Tensor
    supported: Tensor
    multiplier: float
    metadata: dict

    def scale(self, observable_features: Tensor) -> Tensor:
        x = observable_features.float()
        center = self.mean.to(x)
        spread = self.deviation.to(x)
        coefficient = self.coefficient.to(x)
        intercept = self.intercept.to(x)
        trend = ((x - center) / spread * coefficient).sum(dim=-1) + intercept
        return trend.clamp(min=-12, max=12).exp()

    def predict(self, z: Tensor, scores: Tensor, step: Tensor | int) -> Tensor:
        """Estimate L∞ error or half-gap erosion for a known-anchor rollout slot."""
        step = torch.as_tensor(step, device=z.device, dtype=torch.long)
        scale = self.scale(features(z, scores, step))
        if self.supported.numel() == 0:
            return torch.full_like(scale, torch.inf)
        sizes = self.supported.numel()
        valid_step = (step >= 0) & (step < sizes)
        supported = self.supported.to(z.device)[step.clamp(0, sizes - 1)] & valid_step
        if self.metadata.get("conformal_mode") == "additive":
            estimate = (scale.double() + self.multiplier).float()
        else:
            estimate = (scale.double() * self.multiplier).float()
        upper = torch.nextafter(estimate, torch.full_like(estimate, torch.inf))
        return torch.where(supported & torch.isfinite(upper), upper, torch.inf)

    def routing_parameters(self, device):
        values = self.metadata.get("rank_routing")
        if values is None:
            raise ValueError("this certificate archive has no fitted rank-routing model")
        return tuple(torch.tensor(values[key], dtype=torch.float32, device=device)
                     for key in ("center", "scale", "coefficients", "bias"))

    def validate(self, rom) -> None:
        if rom.head_weight.dtype != torch.float32:
            raise ValueError("the state certificate requires the calibrated FP32 ROM head")
        if self.metadata["rom"] != rom_signature(rom):
            raise ValueError("the state certificate belongs to a different ROM fit")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1, "metadata": self.metadata, "multiplier": self.multiplier,
            **{
                field: getattr(self, field).detach().cpu()
                for field in ("mean", "deviation", "coefficient", "intercept", "supported")
            },
        }
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(payload, stream)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> StateCertificate:
        payload = torch.load(path, weights_only=True, map_location=device)
        if payload.pop("version") != 1:
            raise ValueError("unsupported state certificate version")
        return cls(**payload)

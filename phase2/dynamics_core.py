"""Tied low-rank coordinates and matched teacher-conditioned dynamics fits."""

from dataclasses import dataclass
from math import log
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.next_dynamics import HIDDEN
from src.rom import SwiGLU
from .dynamics_data import HORIZON, RANK, known_previous


@dataclass(frozen=True)
class Arm:
    basis: str
    joint: bool
    ridge: bool
    history: int = 0
    rank: int = RANK
    warm: bool = False
    profile: str = "balanced"
    head_rank: int = 0
    adapter_source: str = ""


ARMS = {
    "M2": Arm("POD", False, True),
    "M3": Arm("POD", True, True),
    "M4": Arm("LearnedLinear", True, True),
    "M5": Arm("POD", False, False),
    "M5J": Arm("POD", True, False),
    "M7": Arm("POD", True, True, history=32),
    "M7R96": Arm("POD", True, True, history=32, rank=96),
    "M2L": Arm("POD", False, True, warm=True, profile="legacy"),
    "M2W": Arm("POD", False, True, warm=True),
    "M3W": Arm("POD", True, True, warm=True),
    "M2P": Arm("POD", False, True, warm=True, profile="rollout"),
    "M3P": Arm("POD", True, True, warm=True, profile="rollout"),
    "M6P": Arm("POD", False, True, warm=True, profile="rollout", head_rank=63),
    "H0P": Arm("POD", False, True, history=32, warm=True, profile="rollout", adapter_source="current"),
    "H1P": Arm("POD", False, True, history=32, warm=True, profile="rollout", adapter_source="previous"),
}
BASELINE_BUDGET = (2 * (RANK + 64 + 1) + RANK) * HIDDEN + RANK


class Coordinates(nn.Module):
    def __init__(self, basis, scale, mean, joint):
        super().__init__()
        if joint:
            self.basis = nn.Parameter(basis.detach().clone())
        else:
            self.register_buffer("basis", basis)
        self.register_buffer("scale", scale)
        self.register_buffer("mean", mean)
        self.joint = joint

    def matrices(self):
        return self.basis / self.scale, self.basis * self.scale

    @torch.no_grad()
    def project_gradient(self):
        gram = self.basis.T @ self.basis.grad
        self.basis.grad.sub_(self.basis @ ((gram + gram.T) / 2))

    @torch.no_grad()
    def retract(self):
        q, r = torch.linalg.qr(self.basis, mode="reduced")
        signs = torch.where(r.diagonal() < 0, -1, 1)
        self.basis.copy_(q * signs)


class Transition(nn.Module):
    def __init__(self, rank, embed_width, width, affine, history=0, adapter_source=""):
        super().__init__()
        self.history = history
        self.width = width
        self.adapter_source = adapter_source
        self.adapter = None
        if adapter_source:
            self.adapter = nn.Sequential(
                nn.Linear(history + 1, 16, bias=False), nn.SiLU(), nn.Linear(16, rank, bias=False),
            )
            nn.init.zeros_(self.adapter[-1].weight)
        extra_width = history + 1 if history and not adapter_source else 0
        self.net = SwiGLU(rank + embed_width + extra_width, width, rank)
        self.register_buffer("coef", None if affine is None else affine[0])
        self.register_buffer("intercept", None if affine is None else affine[1])

    def forward(self, z, embedding, previous, available):
        base = torch.cat((z, embedding), dim=-1)
        features = base
        if self.history:
            source = z if self.adapter_source == "current" else previous
            selected = source[..., :self.history].masked_fill(~available[..., None], 0)
            context = torch.cat((selected, available[..., None].to(z.dtype)), dim=-1)
            if self.adapter is None:
                features = torch.cat((base, context), dim=-1)
        residual = self.net(features)
        if self.coef is not None:
            residual = (base @ self.coef + self.intercept) + residual
        if self.adapter is not None:
            residual = residual + self.adapter(context)
        return residual

    def rollout(self, z, embedding, previous, known):
        predictions = []
        for features in embedding.unbind(dim=1):
            next_z = self(z, features, previous, known)
            previous, z = z, next_z
            known = torch.ones_like(known)
            predictions.append(z)
        return torch.stack(predictions, dim=1)

    def one_step(self, initial, exact, embedding, previous, known):
        current = torch.cat((initial[:, None], exact[:, :-1]), dim=1)
        prior = torch.cat((previous[:, None], current[:, :-1]), dim=1)
        availability = torch.cat((known[:, None], torch.ones_like(current[:, 1:, 0], dtype=torch.bool)), dim=1)
        return self(current, embedding, prior, availability)


class HeadAdjustment(nn.Module):
    """Free trainable logit adjustment folded into the shortlist head after fitting."""

    def __init__(self, vocab, input_rank, update_rank):
        super().__init__()
        self.output = nn.Parameter(torch.zeros(vocab, update_rank))
        self.input = nn.Parameter(torch.empty(update_rank, input_rank))
        nn.init.orthogonal_(self.input)

    def forward(self):
        return self.output @ self.input


@torch.no_grad()
def prepare_coordinates(frozen, arm, states, calibration):
    encoder, decoder = frozen["encoder"], frozen["decoder"]
    if arm.basis == "POD":
        scale = decoder.norm(dim=0)[:arm.rank]
        basis = decoder[:, :arm.rank] / scale
        torch.testing.assert_close(basis / scale, encoder[:, :arm.rank], atol=2e-6, rtol=2e-5)
        return basis, scale
    # The closest rank-r orthoprojector to the historical oblique map
    # E D^T uses the leading modes of its symmetric part. Solve in span(E,D).
    balance = (decoder.norm(dim=0) / encoder.norm(dim=0)).sqrt()
    q, r = torch.linalg.qr(torch.cat((encoder * balance, decoder / balance), dim=1))
    e, d = r.chunk(2, dim=1)
    product = e @ d.T
    _, rotation = torch.linalg.eigh((product + product.T) / 2)
    basis = q @ rotation[:, -arm.rank:].flip(dims=(1,))
    scale = ((states[calibration].float() - frozen["mean"]) @ basis).square().mean(0).sqrt().clamp_min(1e-4)
    return basis, scale


@torch.no_grad()
def matched_ridge(states, ledger, selected, encoder, mean, embedding):
    # Fit the fixed affine component only on distinct edges used in the matched rollout pool.
    edges = (selected[:, None] + torch.arange(HORIZON, device=states.device)).flatten().unique(sorted=True)
    rank = encoder.shape[1]
    features = rank + embedding.shape[1]
    gram = torch.zeros((features, features), device=states.device)
    cross = torch.zeros((features, rank), device=states.device)
    xsum = torch.zeros(features, device=states.device)
    ysum = torch.zeros(rank, device=states.device)
    for rows in edges.split(4096):
        z = (states[rows].float() - mean) @ encoder
        x = torch.cat((z, embedding[ledger["token"][rows + 1]]), dim=1)
        y = (states[rows + 1].float() - mean) @ encoder
        xsum += x.sum(0)
        ysum += y.sum(0)
        gram.addmm_(x.T, x)
        cross.addmm_(x.T, y)
    n = len(edges)
    gram -= torch.outer(xsum, xsum) / n
    cross -= torch.outer(xsum, ysum) / n
    gram.diagonal().add_(0.001)
    coef = torch.linalg.solve(gram, cross)
    return (coef, (ysum - xsum @ coef) / n), n


def closure_width(rank, embed_width, history):
    input_width = rank + embed_width + (history + 1 if history else 0)
    return (BASELINE_BUDGET - rank) // (2 * (input_width + 1) + rank)


def masked_ce(logits, labels, weights=None, per_depth=False):
    if weights is None:
        return F.cross_entropy(
            logits.flatten(0, -2), labels.flatten(), reduction="sum", ignore_index=-100
        ) / labels.ne(-100).sum().clamp_min(1)
    per_position = F.cross_entropy(
        logits.transpose(1, 2), labels, reduction="none", ignore_index=-100
    )
    present = labels.ne(-100)
    if per_depth:
        return (per_position.sum(0) / present.sum(0).clamp_min(1) * weights).sum()
    return (per_position * weights).sum() / (present * weights).sum().clamp_min(1e-8)


WEIGHTS = dict(observation=0.25, one_step=0.15, rollout_ce=1.0, rollout_latent=0.15, reconstruction=0.05)
LEGACY_LATENT_WEIGHT = 0.15 / log(8192)
PROFILES = {
    "balanced": WEIGHTS,
    "rollout": dict(
        observation=0.0625, one_step=LEGACY_LATENT_WEIGHT, rollout_ce=1.0,
        rollout_latent=LEGACY_LATENT_WEIGHT, reconstruction=0.05,
    ),
    "legacy": dict(
        observation=0.0, one_step=0.0, rollout_ce=1.0,
        rollout_latent=LEGACY_LATENT_WEIGHT, reconstruction=0.0,
    ),
}


def objective(coords, transition, state, previous, present, embeddings, labels, head, bias,
              depth_weight, variance, project, adjustment, profile):
    weights = PROFILES[profile]
    enc, dec = coords.matrices()
    encoded = (state - coords.mean) @ enc
    past = (previous - coords.mean) @ enc if transition.history else previous[:, :enc.shape[1]]
    initial, exact = encoded[:, 0], encoded[:, 1:]
    target = exact.detach()
    rollout = transition.rollout(initial, embeddings, past, present)
    projected = head @ dec if project is None else project
    if adjustment is not None:
        projected = projected + adjustment()
    normalizer = log(len(head))
    legacy = profile == "legacy"
    losses = dict(
        rollout_ce=masked_ce(F.linear(rollout, projected, bias), labels[:, 1:], depth_weight, legacy) / normalizer,
        rollout_latent=(rollout.sub(target).square().mean(dim=-1) * depth_weight).sum(dim=1).mean(),
    )
    if not legacy:
        one = transition.one_step(initial, exact, embeddings, past, present)
        losses.update(
            observation=masked_ce(F.linear(encoded, projected, bias), labels) / normalizer,
            one_step=(one.sub(target).square().mean(dim=-1) * depth_weight).sum(dim=1).mean(),
            reconstruction=F.mse_loss(encoded @ dec.T, state - coords.mean) / variance,
        )
    loss = sum(weights[name] * value for name, value in losses.items())
    # The legacy branch also preserves the unnormalized per-depth loss magnitude.
    return loss * normalizer if legacy else loss, losses


def _diagnostics(loss, losses, grad, labels):
    return dict(
        objective=float(loss.detach()),
        components={k: float(value.detach()) for k, value in losses.items()},
        gradient_norm=float(grad.detach()),
        covered_labels_fraction=float(labels.ne(-100).float().mean()),
    )


def train(coords, transition, states, ledger, draws, labels, embedding, head, bias, variance, progress,
          *, adjustment=None, profile="balanced"):
    depth = torch.arange(1, HORIZON + 1, device=states.device, dtype=torch.float32).rsqrt()
    if profile != "legacy":
        depth /= depth.sum()
    params = [{"params": list(transition.parameters()), "lr": 8e-4, "weight_decay": 0.01}]
    if coords.joint:
        params.append({"params": [coords.basis], "lr": 8e-5, "weight_decay": 0.0})
    if adjustment is not None:
        params.append({"params": list(adjustment.parameters()), "lr": 8e-4, "weight_decay": 0.01})
    active_parameters = [parameter for group in params for parameter in group["params"]]
    optimizer = torch.optim.AdamW(params)
    fixed_project = None if coords.joint else head @ coords.matrices()[1]
    offsets = torch.arange(HORIZON + 1, device=states.device)
    if states.is_cuda:
        torch.cuda.synchronize(states.device)
    begin = perf_counter()
    log_interval = max(1, len(draws) // 5)
    for update, starts in enumerate(draws, 1):
        path = starts[:, None] + offsets
        token_features = embedding[ledger["token"][path[:, 1:]]]
        present = known_previous(starts, ledger["seq"])
        path_labels = labels[path]
        loss, losses = objective(
            coords, transition, states[path].float(), states[(starts - 1).clamp_min(0)].float(), present,
            token_features, path_labels, head, bias, depth, variance, fixed_project, adjustment, profile,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if coords.joint:
            coords.project_gradient()
        grad = torch.nn.utils.clip_grad_norm_(active_parameters, 2.0)
        if update == 1 or update % log_interval == 0 or update == len(draws):
            metrics = _diagnostics(loss, losses, grad, path_labels)
            progress(dict(update=update, **metrics))
            if not torch.isfinite(loss) or not torch.isfinite(grad):
                raise FloatingPointError(f"Non-finite objective or gradient at update {update}")
        optimizer.step()
        if coords.joint:
            coords.retract()
        if update == int(0.7 * len(draws)):
            for group in optimizer.param_groups:
                group["lr"] *= 0.35
    if states.is_cuda:
        torch.cuda.synchronize(states.device)
    return perf_counter() - begin

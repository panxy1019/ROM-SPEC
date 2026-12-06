"""Verified target features for the ordinary Phase II Q6 proposal path."""

from dataclasses import dataclass
import logging
import os

import torch
from torch import Tensor

from phase3.context_model import LAYER_DIM, load_context_rom


LOGGER = logging.getLogger(__name__)


@dataclass
class History:
    z: Tensor
    layers: Tensor | None
    tokens: Tensor
    valid: Tensor

    @classmethod
    def stack(cls, histories):
        layers = [row.layers for row in histories] if histories[0].layers is not None else None
        return cls(torch.stack([row.z for row in histories]),
                   torch.stack(layers) if layers is not None else None,
                   torch.stack([row.tokens for row in histories]),
                   torch.stack([row.valid for row in histories]))


def tail_indexes(counts: list[int], size: int, device):
    """Indices of at most H recent rows in concatenated request segments."""
    lengths = torch.as_tensor(counts, device=device, dtype=torch.long)
    start = lengths.cumsum(0) - lengths
    choice = lengths[:, None] - size + torch.arange(size, device=device)
    return start[:, None] + choice.clamp_min(0), choice.ge(0)


def update_history(previous: History, observed: History, counts: list[int]) -> History:
    """Append the accepted rows in order and retain the last H for each request."""
    device = previous.z.device
    size = previous.z.shape[1]
    count = torch.as_tensor(counts, device=device, dtype=torch.long)
    start = count.cumsum(0) - count
    col = torch.arange(size, device=device)
    use_new = col >= size - count[:, None]
    next_idx = start[:, None] + (col + count[:, None] - size).clamp_min(0)
    old_idx = (col + count[:, None]).clamp_max(size - 1)
    rows = torch.arange(len(counts), device=device)[:, None]

    def merge(old, new):
        active = use_new.reshape(use_new.shape + (1,) * (old.ndim - 2))
        return torch.where(active, new[next_idx], old[rows, old_idx])

    return History(
        merge(previous.z, observed.z),
        None if previous.layers is None else merge(previous.layers, observed.layers),
        merge(previous.tokens, observed.tokens),
        merge(previous.valid, observed.valid),
    )


def setup_context(worker, archive, checkpoint):
    model = load_context_rom(archive, checkpoint, base=worker.rom)
    if not model.conditioned:
        LOGGER.info("ROM v2 loaded %s without an added context state", model.arm)
        return None
    if not worker.packed_commit:
        raise ValueError("ROM v2 uses the Phase II packed verified-path commit")
    if os.environ.get("ROM_V2_ZERO_CORRECTION") == "1":
        with torch.no_grad():
            model.correction[-1].weight.zero_()
            model.correction[-1].bias.zero_()
    return ContextRuntime(worker.model_runner.model, model, worker.device)


class ContextRuntime:
    """Consume target representations only after their request positions are known."""

    def __init__(self, target, model, device):
        self.model = model
        self.device = device
        self.recording = False
        self.pending = None
        self.encoder = self.mean = None
        if model.uses_layers:
            projection = model.projection
            indices = projection["layer_indices"]
            self.encoder = projection["encoder"].to(device)
            self.mean = projection["mean"].to(device)
            expected = (2, model.base.hidden_size, LAYER_DIM)
            if self.encoder.shape != expected or self.mean.shape != expected[:2]:
                raise ValueError("The layer checkpoint must have two fitted rank-32 projections")
            if len(indices) != 2 or indices != sorted(set(indices)):
                raise ValueError("The stored capture layers must be distinct and in order")
            target.set_dflash_layers_to_capture(indices)
            if target.model.layers_to_capture != [i + 1 for i in indices]:
                raise ValueError("Target intermediate states must be indexed after the trained blocks")
        target.logits_processor.register_forward_pre_hook(self._capture)
        features = 128 + (2 * LAYER_DIM if model.uses_layers else 0)
        bytes_per_history = model.history * (4 * features + 8 + 1)
        LOGGER.info("ROM v2 arm=%s verified history=%d storage_bytes_per_request=%d context_dim=64",
                    model.arm, model.history, bytes_per_history)

    def _capture(self, _processor, inputs):
        # Forward the original hidden tensor and lm_head to the unchanged logits processor.
        ids, hidden, _, _, auxiliary, *_ = inputs
        if self.recording:
            if self.pending is not None:
                raise ValueError("Expected exactly one target pass before updating verified history")
            if self.model.uses_layers and (auxiliary is None or len(auxiliary) != 2):
                raise ValueError("Qwen3 did not produce the two trained intermediate states")
            self.pending = ids, hidden, auxiliary
        if auxiliary is not None:
            return (*inputs[:4], None, *inputs[5:])
        return None

    def forward(self, target, worker_batch, **kwargs):
        if self.pending is not None:
            raise ValueError("The previous target capture still has no verified consumer")
        self.recording = True
        try:
            result = target.forward_batch_generation(worker_batch, **kwargs)
        finally:
            self.recording = False
        if self.pending is None:
            raise ValueError("Target generation skipped the context capture")
        return result

    def _observations(self, index, valid, expected_rows):
        ids, last, auxiliary = self.pending
        self.pending = None
        if len(ids) != expected_rows or len(last) != expected_rows:
            raise ValueError("Captured target positions do not align with the verifier")
        rows = index.flatten()
        tokens = ids.index_select(0, rows).reshape(index.shape)
        z = self.model.base.encode(last.index_select(0, rows)).reshape(*index.shape, -1)
        layers = None
        if self.model.uses_layers:
            projected = []
            for i, source in enumerate(auxiliary):
                selected = source.index_select(0, rows).float()
                projected.append((selected - self.mean[i]) @ self.encoder[i])
            layers = torch.stack(projected, dim=1).reshape(*index.shape, 2, LAYER_DIM)
        return History(z, layers, tokens, valid)

    def _save(self, requests, history, consumed):
        # Retain the original last-row projection as the latest persistent observation.
        history.z[:, -1].copy_(torch.stack([req.rom_next_state[1] for req in requests]))
        for i, (req, end) in enumerate(zip(requests, consumed, strict=True)):
            layers = None if history.layers is None else history.layers[i]
            req.rom_v2_history = end, History(history.z[i], layers, history.tokens[i], history.valid[i])

    def prefill(self, requests, consumed):
        if not requests or min(consumed) < 1:
            raise ValueError("A complete prefill is required to seed the verified history")
        index, mask = tail_indexes(consumed, self.model.history, self.device)
        history = self._observations(index, mask, sum(consumed))
        self._save(requests, history, consumed)

    def commit(self, requests, before, after, accepted, physical_cap):
        counts = [end - start for start, end in zip(before, after, strict=True)]
        if any(c < 1 or c > physical_cap for c in counts) or sum(counts) != accepted.numel():
            raise ValueError("Target path and committed context slots disagree")
        previous = self._history(requests, before)
        observed = self._observations(accepted.flatten().long(), torch.ones_like(accepted.flatten(), dtype=torch.bool),
                                      len(requests) * physical_cap)
        self._save(requests, update_history(previous, observed, counts), after)

    def _history(self, requests, consumed):
        history = []
        for req, count in zip(requests, consumed, strict=True):
            position, data = req.rom_v2_history
            if position != count:
                raise ValueError("Context does not match the last accepted position of its request")
            history.append(data)
        return History.stack(history)

    def proposal_context(self, requests, consumed):
        frame = self._history(requests, consumed)
        return self.model.encode_context(frame.z, frame.layers, frame.tokens, frame.valid)

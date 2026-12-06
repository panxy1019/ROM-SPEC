"""Reusable CUDA graphs for compact and wide target verification rounds."""

from dataclasses import dataclass
from time import perf_counter

import torch
from transformers.cache_utils import StaticCache


@dataclass
class CapturedWidth:
    tokens: torch.Tensor
    positions: torch.Tensor
    attention: torch.Tensor
    graph: torch.cuda.CUDAGraph
    hidden: torch.Tensor


class TargetGraphArena:
    """Keep one physical KV allocation for prefill and all verification graph widths."""

    def __init__(self, model, batch, capacity, widths, cache_type=StaticCache):
        self.model = model
        self.batch = batch
        self.capacity = capacity
        self.widths = tuple(sorted(set(widths)))
        self.device = next(model.parameters()).device
        if self.device.type != "cuda" or not self.widths or max(self.widths) > capacity:
            raise ValueError("target graph capture needs a CUDA model and valid query widths")
        self.offsets = torch.arange(capacity, device=self.device)
        config = model.config
        self.cache = cache_type(config=config, max_cache_len=capacity)
        self.cache.early_initialization(
            batch, config.num_key_value_heads, config.head_dim, model.dtype, self.device
        )
        self.counters = [layer.cumulative_length for layer in self.cache.layers]
        if any(not isinstance(counter, torch.Tensor) or counter.device != self.device for counter in self.counters):
            raise ValueError("target graph requires in-place tensor cache frontiers")
        self.captured = {}
        self.capture_seconds = 0.0
        for width in self.widths:
            self.captured[width] = self.capture_width(width)
        self.reset()

    def reset(self):
        # Stale KV cells remain behind the per-round attention mask.
        torch._foreach_zero_(self.counters)

    @torch.inference_mode()
    def capture_width(self, width):
        torch.cuda.synchronize(self.device)
        before = perf_counter()
        token = torch.zeros((self.batch, width), dtype=torch.long, device=self.device)
        pos = token.clone()
        pos[:] = self.offsets[:width]
        visible = self.offsets[None, :] <= self.offsets[:width, None]
        matrix = torch.zeros((self.batch, 1, width, self.capacity), dtype=self.model.dtype, device=self.device)
        matrix.masked_fill_(~visible, torch.finfo(matrix.dtype).min)

        def forward():
            return self.model.model(
                input_ids=token, position_ids=pos, attention_mask=matrix,
                past_key_values=self.cache, use_cache=True,
            ).last_hidden_state

        warm_stream = torch.cuda.Stream(device=self.device)
        warm_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warm_stream):
            for _ in range(2):
                self.reset()
                forward()
            self.reset()
        torch.cuda.current_stream(self.device).wait_stream(warm_stream)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            hidden = forward()
        torch.cuda.synchronize(self.device)
        self.capture_seconds += perf_counter() - before
        return CapturedWidth(token, pos, matrix, captured, hidden)

    def width_for(self, needed):
        for width in self.widths:
            if needed <= width:
                return width
        raise ValueError(f"no captured verifier width fits {needed} queries")

    def verify(self, tokens, positions, attention):
        buffers = self.captured[tokens.shape[1]]
        buffers.tokens.copy_(tokens)
        buffers.positions.copy_(positions)
        buffers.attention.copy_(attention)
        buffers.graph.replay()
        return buffers.hidden

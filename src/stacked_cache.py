"""Pack verified KV paths across all decoder layers with one gather and scatter."""

import torch
from transformers.cache_utils import StaticCache, StaticLayer


class LayerStackCache(StaticCache):
    def __init__(self, config, max_cache_len):
        super().__init__(config=config, max_cache_len=max_cache_len)
        if any(type(layer) is not StaticLayer for layer in self.layers):
            raise ValueError("Layer-stacked KV storage requires ordinary full-attention static layers")
        self.capacity = max_cache_len
        self.storage = None

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.storage is None:
            self.allocate(key_states, value_states)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def early_initialization(self, batch_size, num_heads, head_dim, dtype, device):
        if self.storage is None:
            empty = torch.empty((batch_size, num_heads, 0, head_dim), dtype=dtype, device=device)
            self.allocate(empty, empty)

    def allocate(self, keys, values):
        if keys.shape != values.shape or keys.dtype != values.dtype or keys.device != values.device:
            raise ValueError("Layer-stacked KV storage requires matching key and value layouts")
        batch, heads, _, dimension = keys.shape
        self.storage = keys.new_zeros((len(self.layers), 2, batch, heads, self.capacity, dimension))
        for index, layer in enumerate(self.layers):
            layer.dtype, layer.device = keys.dtype, keys.device
            layer.batch_size, layer.num_heads = batch, heads
            layer.k_head_dim = layer.v_head_dim = dimension
            layer.keys, layer.values = self.storage[index, 0], self.storage[index, 1]
            layer.cumulative_length = layer.cumulative_length.to(keys.device)
            layer.is_initialized = True


def pack_layers(cache, paths, frontiers, start, width):
    """Keep row-local consumed prefix slots and roll back the common staging frontier."""
    end = [frontier + len(path) for frontier, path in zip(frontiers, paths)]
    stop = max(end)
    moves = [
        (row, start + node, frontier + distance)
        for row, (frontier, path) in enumerate(zip(frontiers, paths))
        for distance, node in enumerate(path)
        if start + node != frontier + distance
    ]
    if moves:
        storage = cache.storage
        rows, source, destination = torch.tensor(moves, dtype=torch.long, device=storage.device).T
        # Advanced indexing materializes the selected values before any overlapping write.
        values = storage[:, :, rows, :, source]
        storage[:, :, rows, :, destination] = values
    rollback = stop - (start + width)
    if rollback:
        torch._foreach_add_([layer.cumulative_length for layer in cache.layers], rollback)
    return end, stop

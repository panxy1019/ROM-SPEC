"""Pack official EAGLE-3 anchors while keeping each draft on its own causal path."""

import torch
from transformers import DynamicCache


def packed_rollout(model, latent, verified, anchors, truth):
    """Yield normalized states and logits for forced and free rows at each depth."""
    anchors = anchors.to(device=latent.device, dtype=torch.long)
    truth = truth.to(device=latent.device, dtype=torch.long)
    count, steps = truth.shape
    last = int(anchors.max())
    cache = DynamicCache()
    for index, layer in enumerate(verified.layers):
        keys = layer.keys[:, :, :last].expand(2 * count, -1, -1, -1)
        values = layer.values[:, :, :last].expand(2 * count, -1, -1, -1)
        cache.update(keys, values, index)

    bounds = anchors.repeat(2)
    state = latent[:, anchors - 1].transpose(0, 1).repeat(2, 1, 1)
    columns = torch.arange(last + steps - 1, device=latent.device)
    visible = (columns[None] < bounds[:, None]) | (columns[None] >= last)
    mask = torch.zeros_like(visible, dtype=latent.dtype).masked_fill(~visible, float("-inf"))
    mask = mask[:, None, None]

    for step in range(steps):
        normalized = model.norm(state[:, 0])
        logits = model.lm_head(normalized)
        yield normalized, logits
        if step + 1 == steps:
            break
        previous = torch.cat((truth[:, step], logits[count:].argmax(-1)))
        state = model(
            hidden_states=state,
            input_ids=previous[:, None],
            position_ids=(bounds + step)[:, None],
            past_key_values=cache,
            use_cache=True,
            attention_mask=mask[..., :last + step + 1],
        )

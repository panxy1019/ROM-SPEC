"""Exact re-layout of the frozen gate and up projections for target verification."""

import torch
from torch import nn
from torch.nn import functional as F


class MergedMLP(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.gate_proj = mlp.gate_proj
        self.up_proj = mlp.up_proj
        self.down_proj = mlp.down_proj
        self.activation = mlp.act_fn
        self.use_merged = False
        gate, up = self.gate_proj, self.up_proj
        if gate.weight.shape != up.weight.shape or (gate.bias is None) != (up.bias is None):
            raise ValueError("Gate and up projections have incompatible layouts")
        with torch.no_grad():
            weight = torch.cat((gate.weight, up.weight))
            gate.weight = nn.Parameter(weight[:gate.out_features], requires_grad=False)
            up.weight = nn.Parameter(weight[gate.out_features:], requires_grad=False)
            bias = None
            if gate.bias is not None:
                bias = torch.cat((gate.bias, up.bias))
                gate.bias = nn.Parameter(bias[:gate.out_features], requires_grad=False)
                up.bias = nn.Parameter(bias[gate.out_features:], requires_grad=False)
        self.register_buffer("packed_weight", weight, persistent=False)
        self.register_buffer("packed_bias", bias, persistent=False)

    def forward(self, hidden):
        if self.use_merged:
            gate, up = F.linear(hidden, self.packed_weight, self.packed_bias).chunk(2, dim=-1)
        else:
            gate, up = self.gate_proj(hidden), self.up_proj(hidden)
        return self.down_proj(self.activation(gate) * up)


def merge_target_projections(model):
    if model.config.model_type not in ("llama", "qwen3"):
        raise ValueError("Merged MLP currently supports frozen Llama and Qwen3 targets")
    layers = model.model.layers
    for layer in layers:
        layer.mlp = MergedMLP(layer.mlp).eval()
    return tuple(layer.mlp for layer in layers)


def use_merged_projection(layers, enabled):
    for layer in layers:
        layer.use_merged = enabled

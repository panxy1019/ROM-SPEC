"""Fixed verified context for the original Qwen3-8B ROM recurrence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.rom import ROMSpec


R1_ARMS = ("A0", "A0-FT", "A2", "A3", "A4", "A5")
JOINT_STARTS = {"A2-FT": "A2", "A5-FT": "A5"}
R2_ARMS = (*JOINT_STARTS, "B3-A2", "B3", "B6", "B7")
ARMS = R1_ARMS + R2_ARMS
RANK = 128
EMBED_DIM = 64
LAYER_DIM = 32
CONTEXT_DIM = 64
CORRECTION_HIDDEN = 128
HISTORY = 8
SHORTLIST = 8192


class ContextROM(nn.Module):
    """Keep the original latent basis and one immutable context per tree."""

    def __init__(self, base: ROMSpec, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown context arm {arm!r}")
        if (
            base.rank != RANK or base.embedding_lookup.shape[1] != EMBED_DIM
            or base.requires_middle or base.requires_history or base.config["dynamics"] != "swiglu"
            or len(base.config.get("shortlist_ids", ())) < SHORTLIST
        ):
            raise ValueError("Phase III needs the original rank-128 final-state ROM and 8192-token shortlist")
        self.arm = arm
        self.base = base.requires_grad_(False)
        self.config = dict(base.config)
        # This is the ordinary certificate-free Q6 beam selected in Phase II.
        self.config.pop("tree_query_budget", None)
        self.history = HISTORY if arm in ("A4", "A5", "A5-FT", "B3", "B6", "B7") else 1
        self.uses_layers = arm in ("A3", "A5", "A5-FT", "B3", "B6", "B7")
        self.encoder = None
        self.correction = None
        self.gate_context = None
        self.transition_mlp = None
        self.gru_input = None
        self.gru = None
        self.projection = None
        self.tunes_closure = arm == "A0-FT" or arm in JOINT_STARTS
        if self.tunes_closure:
            self.base.residual.requires_grad_(True)
        if arm not in ("A0", "A0-FT"):
            observation_dim = RANK + (2 * LAYER_DIM if self.uses_layers else 0)
            encoder_input = observation_dim * (1 + (self.history > 1)) + EMBED_DIM
            a5_input = 2 * (RANK + 2 * LAYER_DIM) + EMBED_DIM
            # Match encoder capacity across the information ablations without unused weights.
            hidden = round((a5_input + CONTEXT_DIM + 1) * 64 / (encoder_input + CONTEXT_DIM + 1))
            self.encoder = nn.Sequential(nn.Linear(encoder_input, hidden), nn.SiLU(), nn.Linear(hidden, CONTEXT_DIM))
        conditioned_features = RANK + EMBED_DIM + CONTEXT_DIM
        if arm in ("A2", "A3", "A4", "A5", *JOINT_STARTS):
            self.correction = nn.Sequential(
                nn.Linear(conditioned_features, CORRECTION_HIDDEN), nn.SiLU(), nn.Linear(CORRECTION_HIDDEN, RANK),
            )
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)
        if arm in ("B3-A2", "B3"):
            self.gate_context = nn.Linear(CONTEXT_DIM, base.residual.up.out_features, bias=False)
            nn.init.zeros_(self.gate_context.weight)
        if arm in ("B6", "B7"):
            # The encoder is shared with A5-FT. Match its remaining trainable transition budget.
            correction_params = (conditioned_features + RANK + 1) * CORRECTION_HIDDEN + RANK
            transition_budget = correction_params + sum(p.numel() for p in base.residual.parameters())
            if arm == "B6":
                hidden = round((transition_budget - RANK) / (conditioned_features + RANK + 1))
                self.transition_mlp = nn.Sequential(nn.Linear(conditioned_features, hidden), nn.SiLU(), nn.Linear(hidden, RANK))
            else:
                gru_fixed_params = 3 * RANK * (RANK + 2)
                gru_input_features = EMBED_DIM + CONTEXT_DIM
                hidden = round((transition_budget - gru_fixed_params) / (gru_input_features + 1 + 3 * RANK))
                if hidden < 1:
                    raise ValueError("The original closure is too small to match a rank-128 GRU budget")
                self.gru_input = nn.Sequential(nn.Linear(gru_input_features, hidden), nn.SiLU())
                self.gru = nn.GRUCell(hidden, RANK)
        for name, module in self.adapter_modules().items():
            if name != "closure":
                module.to(base.ridge_weight)

    @property
    def conditioned(self) -> bool:
        return self.encoder is not None

    @property
    def can_reuse_f0(self) -> bool:
        return self.gate_context is None and self.transition_mlp is None and self.gru is None

    @property
    def head_weight(self) -> Tensor:
        return self.base.head_weight

    def _head(self, shortlist: Tensor | None) -> tuple[Tensor, Tensor]:
        return self.base._head(shortlist)

    def encode_context(
        self, z_history: Tensor, layers_history: Tensor | None, token_history: Tensor, history_mask: Tensor,
    ) -> Tensor | None:
        """Read the latest verified row and a decay-weighted summary of earlier valid rows."""
        if not self.conditioned:
            return None
        if z_history.ndim != 3 or z_history.shape[-1] != RANK or z_history.shape[1] < 1:
            raise ValueError("Verified latent history must have shape [batch, time, 128]")
        if z_history.shape[:2] != history_mask.shape or history_mask.shape != token_history.shape:
            raise ValueError("History mask and token IDs must align with history rows")
        if self.uses_layers and (
            layers_history is None or layers_history.shape != (*history_mask.shape, 2, LAYER_DIM)
        ):
            raise ValueError("Multilayer history must have shape [batch, time, 2, 32]")

        observations = z_history[:, -self.history:].to(self.base.ridge_weight)
        if self.uses_layers:
            layers = layers_history[:, -self.history:].flatten(-2).to(observations)
            observations = torch.cat((observations, layers), dim=-1)
        embedding = self.base.embedding_lookup.index_select(0, token_history[:, -1])
        inputs = [observations[:, -1], embedding]
        if self.history > 1:
            past = observations[:, :-1]
            valid = history_mask[:, -self.history:-1].bool()
            ages = torch.arange(past.shape[1] - 1, -1, -1, device=past.device, dtype=past.dtype)
            weights = (0.8 ** ages) * valid
            pooled = (past.masked_fill(~valid[..., None], 0) * weights[..., None]).sum(dim=1)
            inputs.append(pooled / weights.sum(dim=1, keepdim=True).clamp_min(1))
        return self.encoder(torch.cat(inputs, dim=-1))

    def correct(self, z: Tensor, token_ids: Tensor, context: Tensor, base_next_z: Tensor | None) -> Tensor:
        """Use a supplied packed F0 result for additive models or evaluate the alternate transition."""
        if not self.conditioned:
            return base_next_z
        embedding = self.base.embedding_lookup.index_select(0, token_ids)
        if self.gate_context is not None:
            features = torch.cat((z, embedding), dim=-1)
            original = features @ self.base.ridge_weight + self.base.ridge_bias
            closure = self.base.residual
            gate, value = (closure.up(features) + self.gate_context(context)).chunk(2, dim=-1)
            return original + closure.down(F.silu(gate) * value)
        if self.transition_mlp is not None:
            return self.transition_mlp(torch.cat((z, embedding, context), dim=-1))
        if self.gru is not None:
            gru_input = self.gru_input(torch.cat((embedding, context), dim=-1))
            return self.gru(gru_input, z)
        return base_next_z + self.correction(torch.cat((z, embedding, context), dim=-1))

    def _advance(self, z: Tensor, memory: Tensor, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        if not self.can_reuse_f0:
            return self.correct(z, token_ids, memory, None), memory
        base_next_z, base_next_memory = self.base._advance(z, z, token_ids)
        if not self.conditioned:
            return base_next_z, base_next_memory
        return self.correct(z, token_ids, memory, base_next_z), memory

    def adapter_modules(self) -> dict[str, nn.Module]:
        modules = {
            "closure": self.base.residual if self.tunes_closure else None,
            "encoder": self.encoder, "correction": self.correction,
            "gate_context": self.gate_context, "mlp": self.transition_mlp,
            "gru_input": self.gru_input, "gru": self.gru,
        }
        return {name: module for name, module in modules.items() if module is not None}

    def adapter_state(self) -> dict:
        return {name: module.state_dict() for name, module in self.adapter_modules().items()}

    def load_adapter_state(self, state: dict) -> None:
        modules = self.adapter_modules()
        if state.keys() != modules.keys():
            raise ValueError("The adapter tensors do not match the selected arm")
        for name, module in modules.items():
            module.load_state_dict(state[name])


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_context_checkpoint(
    path: str | Path, model: ContextROM, base_sha256: str, *, projection: dict | None, metadata: dict,
) -> None:
    """Store trainable tensors and the projection only; keep the F0 artifact external."""
    output = Path(path)
    payload = {
        "version": 1, "arm": model.arm, "base_sha256": base_sha256,
        "adapter": {
            name: {key: value.detach().cpu() for key, value in state.items()}
            for name, state in model.adapter_state().items()
        },
        "projection": projection if model.uses_layers else None, "metadata": metadata,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def load_context_rom(
    base_path: str | Path, checkpoint_path: str | Path | None, device: str | torch.device = "cpu", *,
    base: ROMSpec | None = None,
) -> ContextROM:
    """Load the adapter; use a previously verified runtime F0 object when supplied."""
    if base is None:
        base = ROMSpec.load(base_path, device=device, dtype=torch.float32)
    if checkpoint_path is None:
        return ContextROM(base, "A0").eval()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != 1 or checkpoint["base_sha256"] != sha256_file(base_path):
        raise ValueError("The context checkpoint requires its exact original F0 archive")
    model = ContextROM(base, checkpoint["arm"])
    model.load_adapter_state(checkpoint["adapter"])
    model.projection = checkpoint["projection"]
    return model.eval()

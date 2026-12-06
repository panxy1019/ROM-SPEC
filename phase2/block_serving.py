"""Opt-in trained Block-ROM proposals for the existing SGLang v1 target verifier."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

import torch

from benchmarks.next_sglang_rom import ROMNextWorker, _Proposal
from benchmarks.paired_rom import file_digest
from phase2.block_data import FIT, MODEL
from phase2.block_model import ARMS, CONTROLS, MINIMUM_FIT_SEEDS, WARM_ARMS, BlockDrafter


@dataclass(frozen=True)
class Selection:
    root: Path
    arm: str
    rank: int
    horizon: int
    seed: int

    @classmethod
    def from_env(cls):
        return cls(
            Path(os.environ["ROM_PHASE2_BLOCK_SCREEN"]),
            os.environ["ROM_PHASE2_BLOCK_ARM"],
            int(os.environ["ROM_PHASE2_BLOCK_RANK"]),
            int(os.environ["ROM_PHASE2_BLOCK_K"]),
            int(os.environ["ROM_PHASE2_BLOCK_SEED"]),
        )

    @property
    def name(self):
        return f"{self.arm}-r{self.rank}-k{self.horizon}-s{self.seed}"

    def record(self):
        if (self.root / "status").read_text().strip() != "passed":
            raise ValueError("Serving requires a completed Block-ROM screening receipt")
        results = json.loads((self.root / "summary.json").read_text())
        candidates = [
            r for r in results["records"]
            if (r["arm"], r["rank"], r["horizon"], r["seed"])
            == (self.arm, self.rank, self.horizon, self.seed)
        ]
        if len(candidates) != 1:
            raise ValueError("The selected arm and fit are not unique in the screen")
        if self.arm in CONTROLS:
            return candidates[0]
        matched = "B0-warm" if self.arm.endswith("-warm") else "B0"
        controls = {
            r["arm"] for r in results["records"]
            if r["arm"] in (matched, "B0-phase1") and (r["rank"], r["horizon"], r["seed"])
            == (self.rank, self.horizon, self.seed)
        }
        qualifying = {
            p["control"]: set(p["training_seeds"]) for p in results["paired"]
            if (p["rank"], p["proposals"], p["arm"], p["anchor"])
            == (self.rank, self.horizon, self.arm, "paired_anchors")
            and self.seed in p["training_seeds"] and p["development_integration_screen"]
        }
        if matched not in controls or not controls.issubset(qualifying):
            raise ValueError("The candidate did not meet the development gate against the recurrent controls")
        common_seeds = set.intersection(*(qualifying[control] for control in controls))
        if len(common_seeds) < MINIMUM_FIT_SEEDS:
            raise ValueError("The candidate needs three independent fits before online qualification")
        return candidates[0]


def load_verified(path, digest):
    if file_digest(path) != digest:
        raise ValueError(f"Checkpoint changed since it was screened: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def load_drafter(selection, device):
    record = selection.record()
    if selection.arm not in (*ARMS, *WARM_ARMS, "B0-phase1"):
        raise ValueError(f"Unrecognized draft arm: {selection.arm}")
    archive = load_verified(selection.root / f"{selection.name}.pt", record["checkpoint_sha256"])
    identity = tuple(archive[k] for k in ("arm", "rank", "horizon", "seed"))
    if identity != (selection.arm, selection.rank, selection.horizon, selection.seed):
        raise ValueError("The checkpoint identifies a different arm")
    rank_file = f"rank{selection.rank}-shared.pt"
    if archive["frame"] != rank_file or archive["frame_sha256"] != record["rank_shared_sha256"]:
        raise ValueError("The checkpoint uses a different projection frame")
    frame = load_verified(selection.root / rank_file, record["rank_shared_sha256"])
    provider = load_verified(FIT / "shared.pt", frame["source_embedding_sha256"])
    ids = frame["shortlist"]
    torch.testing.assert_close(ids, provider["shortlist"], atol=0, rtol=0)
    model = BlockDrafter(
        selection.arm, selection.rank, selection.horizon, provider["embedding"], ids,
        frame["projected_weight"], frame["projected_bias"], tuple(frame["affine"]),
    )
    model.load_state_dict(archive["state"], strict=True)
    model.eval()
    model.pack_head()
    model.to(device=device, dtype=torch.bfloat16)
    return model, frame["center"].to(device), frame["encoder"].to(device)


def make_chain(anchor, proposed, remaining):
    # Reserve one new output token for the target correction or bonus.
    take = min(len(proposed), max(remaining - 1, 0))
    return _Proposal([anchor, *proposed[:take]], [-1, *range(take)])


def validate(args):
    selection = Selection.from_env()
    if (
        args.speculative_num_draft_tokens != selection.horizon + 1
        or args.speculative_num_draft_tokens not in (3, 5, 7)
        or args.tp_size != 1 or args.dp_size != 1 or args.page_size != 1
        or not args.disable_overlap_schedule or args.enable_mixed_chunk
        or args.chunked_prefill_size not in (-1, None)
        or Path(args.model_path).resolve() != MODEL.resolve()
        or args.dtype != "bfloat16"
    ):
        raise ValueError("ROMBLOCK requires the pinned BF16 target, legal narrow width and standard v1 pilot")
    args.speculative_eagle_topk = 1
    args.speculative_num_steps = selection.horizon


def register():
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class VerifiedChain(CustomSpecAlgo):
        def is_ngram(self):
            return True

    @SpeculativeAlgorithm.register("ROMBLOCK", validate_server_args=validate, spec_class=VerifiedChain)
    def factory(_args):
        return BlockWorker


class BlockWorker(ROMNextWorker):
    """Supply only proposals; use the inherited target verify, KV and commit path."""

    def __init__(self, server_args, gpu_id, tp_rank, dp_rank, moe_ep_rank, attn_cp_rank,
                 moe_dp_rank, nccl_port, target_worker):
        self.target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.device = torch.device("cuda", gpu_id)
        self.cap = server_args.speculative_num_draft_tokens
        self.selection = Selection.from_env()
        self.drafter, self.center, self.encoder = load_drafter(self.selection, self.device)
        self.trace_path = os.environ.get("ROM_NEXT_SERVING_TRACE")

    def store_verified(self, requests, hidden, consumed):
        if hidden.ndim != 2 or len(hidden) != len(requests):
            raise ValueError("The target did not return one verified hidden row per request")
        latent = ((hidden.float() - self.center) @ self.encoder).bfloat16()
        for req, code, count in zip(requests, latent, consumed, strict=True):
            req.rom_next_state = (int(count), code.detach().clone())

    def prepare_tree(self, batch, prefix):
        anchors, states, remaining = [], [], []
        for req, count in zip(batch.reqs, prefix, strict=True):
            end, coord = req.rom_next_state
            if end != count or not req.output_ids:
                raise ValueError("Block seed differs from that request's committed target prefix")
            anchors.append(req.output_ids[-1])
            states.append(coord)
            remaining.append(req.sampling_params.max_new_tokens - len(req.output_ids))
        if max(remaining) > 1:
            tokens = torch.tensor(anchors, dtype=torch.long, device=self.device)
            proposed = self.drafter(torch.stack(states), tokens).tokens.tolist()
        else:
            proposed = [[] for _ in anchors]
        return [make_chain(a, row, left) for a, row, left in zip(anchors, proposed, remaining, strict=True)]

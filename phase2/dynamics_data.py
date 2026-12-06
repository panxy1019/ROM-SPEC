"""Verified Phase I inputs and deterministic, paired Phase II windows."""

from dataclasses import dataclass
from hashlib import sha256 as byte_sha256
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from benchmarks import next_full_representations as phase1
from benchmarks.next_dynamics import EVALS
from benchmarks.next_oracle import MODEL, development_rows
from benchmarks.next_output_metric import BANKS, PANEL
from benchmarks.paired_rom import file_digest, sha256

FIT = Path("results/raw/E4-E5-Q8-full-bank-001")
HORIZON = 4
FULL_WINDOWS = 533765
RANK = 128
SEEDS = phase1.SEEDS


def tensor_sha(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return byte_sha256(memoryview(array)).hexdigest()


def frozen_fits():
    if (FIT / "status").read_text().strip() != "passed":
        raise ValueError("Phase I fit source is missing its passed receipt")
    return json.loads((FIT / "summary.json").read_text())


def checkpoint(record, device):
    path = FIT / f"{record['basis']}-{record['dynamics']}-{record['seed']}.pt"
    if file_digest(path) != record["sha256"]:
        raise ValueError(f"Frozen fit hash mismatch: {path}")
    return torch.load(path, map_location=device, weights_only=True)


def shared_frozen(device):
    trace_receipt = json.loads(
        (Path("results/raw/E5-Q8-rollout-decomposition-001") / "receipt.json").read_text()
    )
    for name, key in (("summary.json", "fit_summary_sha256"), ("shared.pt", "fit_shared_sha256")):
        if file_digest(FIT / name) != trace_receipt[key]:
            raise ValueError(f"Phase I source hash mismatch: {name}")
    data = torch.load(FIT / "shared.pt", map_location=device, weights_only=True)
    if len(data["shortlist"]) != 8192 or data["shortlist"].unique().numel() != 8192:
        raise ValueError("The expected frozen shortlist has 8,192 distinct tokens")
    return data["embedding"], data["shortlist"]


def bank(device, fit):
    states, ledger, starts, identity, replay_hashes = phase1.full_state_bank(device)
    plan_path = phase1.ARCHIVE / "replay_plan.json"
    plan = json.loads((phase1.ARCHIVE / "replay_plan_receipt.json").read_text())
    if file_digest(plan_path) != plan["plan_sha256"]:
        raise ValueError("Full replay token plan hash mismatch")
    if len(starts) != FULL_WINDOWS or identity != fit["window_ids_sha256"]:
        raise ValueError("Phase I and Phase II legal starts differ")
    if replay_hashes != fit["full_replay_sha256"] or states.shape != (554501, 4096):
        raise ValueError("Phase I and Phase II full-width hidden replay differ")
    if states.dtype != torch.bfloat16:
        raise ValueError("Replay states must be BF16")
    seq = ledger["seq"]
    groups = seq.unique_consecutive()
    if len(groups) != plan["sequences"] or len(groups.unique()) != len(groups):
        raise ValueError("The archived trajectories are not contiguous and unique")
    if not torch.equal(starts, seq[:-HORIZON].eq(seq[HORIZON:]).nonzero().flatten()):
        raise ValueError("The training window ledger does not match the replay boundaries")
    sources = []
    for path in replay_hashes:
        proof = json.loads(Path(path).with_suffix(".json").read_text())
        if proof["rows"] != proof["labels_equal"] or proof["rows"] != proof["projection_rows_equal"]:
            raise ValueError(f"Replay shard does not reproduce frozen source rows and labels: {path}")
        sources.append({k: proof[k] for k in ("chunk", "rows", "archive_sha256", "sha256")})
    valid_edges = seq[1:].eq(seq[:-1])
    receipt = dict(
        rows=len(states),
        hidden_width=states.shape[1],
        hidden_dtype=str(states.dtype),
        trajectories=len(groups),
        legal_windows=len(starts),
        window_ids_sha256=identity,
        replay_plan_sha256=plan["plan_sha256"],
        source_row_counts=plan["rows"],
        source_replays=sources,
        base_archive_sha256=plan["source_sha256"][str(phase1.BASE)],
        recorded_edges=int(valid_edges.sum()),
        edges_using_greedy=int((valid_edges & ledger["token"][1:].eq(ledger["greedy"][:-1])).sum()),
        windows_with_same_trajectory_predecessor=int(known_previous(starts, seq).sum()),
    )
    return states, ledger, starts, receipt


def known_previous(starts, seq):
    return starts.gt(0) & seq[starts].eq(seq[(starts - 1).clamp_min(0)])


def draw_windows(starts, count, updates, batch, seed):
    if not 1 <= count <= len(starts) or updates * batch < count:
        raise ValueError("Select legal windows and budget for one complete pass over them")
    starts = starts.cpu()
    rng = torch.Generator().manual_seed(seed)
    selected = starts[torch.randperm(len(starts), generator=rng)[:count]]
    repeat = torch.randint(count, (updates * batch - count,), generator=rng)
    return selected, torch.cat((selected, selected[repeat])).reshape(updates, batch)


@dataclass
class Anchor:
    offset: int
    initial: torch.Tensor
    later: torch.Tensor
    consumed: torch.Tensor
    target: torch.Tensor
    bf16: torch.Tensor
    runner: torch.Tensor
    margin: torch.Tensor
    previous: torch.Tensor
    known_previous: torch.Tensor
    problems: list
    domains: list
    contexts: list
    supplemental: bool


def frozen_development(device):
    legacy = phase1.development(device)
    panel = json.loads(PANEL.read_text())["selected"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    lengths = []
    for row in panel:
        tokens = tokenizer.encode(row["prompt"], add_special_tokens=False)
        digest = sha256(json.dumps(tokens, separators=(",", ":")).encode())
        if digest != row["raw_token_sequence_sha256"]:
            raise ValueError(f"Frozen development prompt tokens changed: {row['id']}")
        lengths.append(len(tokenizer.encode(row["prompt"], add_special_tokens=True)))
    anchors = {}
    sources = {"development_panel": file_digest(PANEL), "development_tokenizer": file_digest(MODEL / "tokenizer.json")}
    for offset, archive in BANKS.items():
        original = legacy[offset]
        snapshot, path, consumed, _, positions = development_rows(archive, PANEL)
        reference = json.loads(EVALS[offset].read_text())["eligible"]
        ref_shape = original["target"].shape

        def reference_tensor(name, dtype):
            return torch.tensor([r[name] for r in reference], device=device, dtype=dtype).reshape(ref_shape)

        bf16 = snapshot["greedy"][path[:, 1:]].long().to(device)
        if not torch.equal(bf16, reference_tensor("bf16_teacher", torch.long)):
            raise ValueError(f"Archived BF16 labels differ from the label receipt for +{offset}")
        if not torch.equal(bf16[:, :-1], consumed[:, 2:].to(device)):
            raise ValueError(f"Archived +{offset} labels do not follow their consumed prefix")
        if [v["problem"] for v in positions[::ref_shape[1]]] != [p["id"] for p in panel]:
            raise ValueError("Development prompt IDs differ from the panel")
        common = dict(
            target=original["target"],
            bf16=bf16,
            runner=reference_tensor("fp32_runner", torch.long),
            margin=reference_tensor("fp32_margin", torch.float32),
            problems=[p["id"] for p in panel],
            domains=original["tags"],
        )
        anchors[offset] = Anchor(
            offset=offset, initial=original["initial"], later=original["later"], consumed=original["input"],
            previous=torch.zeros_like(original["initial"]),
            known_previous=torch.zeros(len(panel), dtype=torch.bool, device=device),
            contexts=[n + offset for n in lengths], supplemental=False, **common,
        )
        # The archives start at +0 and +12. Their immediate successors have an
        # observed same-prefix predecessor and give a separate paired history probe.
        anchors[offset + 1] = Anchor(
            offset=offset + 1, initial=original["later"][:, 0], later=original["later"][:, 1:],
            consumed=original["input"][:, 1:], previous=original["initial"],
            known_previous=torch.ones(len(panel), dtype=torch.bool, device=device),
            contexts=[n + offset + 1 for n in lengths], supplemental=True,
            **{key: value[:, 1:] if isinstance(value, torch.Tensor) else value for key, value in common.items()},
        )
        sources[f"states_anchor_{offset}"] = file_digest(archive)
        sources[f"fp32_labels_anchor_{offset}"] = file_digest(EVALS[offset])
    ends = json.loads((MODEL / "generation_config.json").read_text())["eos_token_id"]
    stop_tokens = {ends} if isinstance(ends, int) else set(ends)
    sources["generation_config"] = file_digest(MODEL / "generation_config.json")
    return anchors, stop_tokens, sources

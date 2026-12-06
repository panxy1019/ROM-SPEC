"""Fit matched V1 adapters and replay greedy chains and the selected Phase II Q6 tree."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import Tensor
from torch.nn import functional as F

from phase3.context_model import (
    ARMS, CONTEXT_DIM, JOINT_STARTS, LAYER_DIM, R1_ARMS, RANK, SHORTLIST,
    ContextROM, save_context_checkpoint, sha256_file,
)
from src.rom import ROMSpec, ROMState


K_TRAIN = 4
K_EVAL = 8
Q6_DEPTH = 4
Q6_CAP = 6
FIELDS = ("z", "layers", "token", "winner", "trajectory", "position", "prompt")


def read_split(raw: dict, device: torch.device, vocab: int) -> dict:
    data = {key: raw[key].to(device) for key in FIELDS}
    n = len(data["z"])
    if not n or data["z"].shape != (n, RANK) or data["layers"].shape != (n, 2, LAYER_DIM):
        raise ValueError("The bank must contain nonempty original latent and two fixed layer projections")
    for name in FIELDS[2:]:
        if data[name].shape != (n,):
            raise ValueError(f"Misaligned bank column {name}")
    for name in ("token", "winner", "trajectory", "position"):
        data[name] = data[name].long()
    data["prompt"] = data["prompt"].bool()
    for name in ("token", "winner"):
        if not bool(((data[name] >= 0) & (data[name] < vocab)).all()):
            raise ValueError(f"Bank column {name} contains invalid token IDs")
    data["records"] = {int(key): row for key, row in raw["records"].items()}
    return data


def eos_mask(values: Tensor, eos: Tensor) -> Tensor:
    return values[..., None].eq(eos).any(dim=-1)


def adjacent(data: dict) -> Tensor:
    return (
        data["trajectory"][:-1].eq(data["trajectory"][1:])
        & data["position"][:-1].add(1).eq(data["position"][1:])
    )


def train_windows(data: dict, eos: Tensor) -> Tensor:
    """Require four contiguous states after the seed; permit controlled off-greedy edges."""
    if len(data["z"]) <= K_TRAIN:
        return data["token"].new_empty((0,))
    real_consumed = ~data["prompt"][1:] & ~eos_mask(data["token"][1:], eos)
    valid = (adjacent(data) & real_consumed).unfold(0, K_TRAIN, 1).all(1)
    return valid.nonzero(as_tuple=True)[0]


def history_batch(data: dict, anchor: Tensor, length: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    offset = torch.arange(1 - length, 1, device=anchor.device)
    indices = (anchor[:, None] + offset).clamp_min(0)
    valid = (
        (anchor[:, None] + offset >= 0)
        & data["trajectory"][indices].eq(data["trajectory"][anchor, None])
        & data["position"][indices].eq(data["position"][anchor, None] + offset)
    )
    # A gap always cuts off every earlier row even if an older index happens to match.
    valid = valid.flip(-1).long().cumprod(-1).flip(-1).bool()
    return data["z"][indices], data["layers"][indices], data["token"][indices], valid


def context_at(model: ContextROM, data: dict, anchor: Tensor, mode: str = "normal") -> Tensor:
    if not model.conditioned:
        return data["z"][anchor].to(model.base.ridge_weight)
    z, layers, token, valid = history_batch(data, anchor, model.history)
    if mode == "no-layers":
        layers = torch.zeros_like(layers)
    if mode == "no-history":
        valid[:, :-1] = False
    memory = model.encode_context(z, layers, token, valid)
    return torch.zeros_like(memory) if mode == "zero" else memory


def sample_schedule(windows: Tensor, *, updates: int, batch: int, seed: int) -> Tensor:
    source = windows.cpu()
    generator = torch.Generator().manual_seed(seed)
    total = updates * batch
    if not total:
        return source.new_empty((0, batch))
    if not len(source):
        raise ValueError("Training split has no legal four-step windows")
    draws = [torch.randperm(len(source), generator=generator) for _ in range(math.ceil(total / len(source)))]
    return source[torch.cat(draws)[:total]].reshape(updates, batch)


def fit_arm(model, data, schedule, head, inverse, args):
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not parameters or not len(schedule):
        return []
    lr = args.closure_lr if model.arm == "A0-FT" else args.lr
    if model.arm in JOINT_STARTS:
        closure = tuple(model.base.residual.parameters())
        closure_ids = {id(parameter) for parameter in closure}
        new = tuple(parameter for parameter in parameters if id(parameter) not in closure_ids)
        groups = [{"params": new}, {"params": closure, "lr": args.joint_f0_lr_scale * lr}]
    else:
        groups = [{"params": parameters}]
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)
    weight, bias, _ = head
    model.train()
    updates = []
    for step, anchor in enumerate(schedule.to(weight.device), 1):
        z = data["z"][anchor].to(weight)
        memory = context_at(model, data, anchor)
        loss = 0.0
        for k in range(1, K_TRAIN + 1):
            row = anchor + k
            z, memory = model._advance(z, memory, data["token"][row])
            target = inverse[data["winner"][row]]
            ce = F.cross_entropy(F.linear(z, weight, bias), target, ignore_index=-100, reduction="sum")
            ce = ce / target.ne(-100).sum().clamp_min(1)
            mse = F.mse_loss(z, data["z"][row].to(z))
            loss = loss + (ce + 0.15 * mse) / math.sqrt(k)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == len(schedule):
            entry = {"step": step, "loss": float(loss.detach()), "grad_norm": float(grad_norm)}
            if not all(math.isfinite(value) for value in entry.values()):
                raise FloatingPointError(f"Nonfinite fit metrics for {model.arm}: {entry}")
            updates.append(entry)
            print(json.dumps({"arm": model.arm, **entry}), flush=True)
        if step == min(len(schedule), int(0.7 * len(schedule)) + 1):
            for group in optimizer.param_groups:
                group["lr"] *= 0.35
    model.eval()
    return updates


@dataclass
class AnchorPanel:
    indices: Tensor
    rows: Tensor
    targets: Tensor
    valid: Tensor
    roots: Tensor
    records: list[dict]
    missing: dict


def make_panel(data: dict, offsets: tuple[int, ...], eos: Tensor) -> AnchorPanel:
    records = data["records"]
    all_ids = data["trajectory"].cpu().tolist()
    positions = data["position"].cpu().tolist()
    candidates, descriptions = [], []
    for idx, (trajectory, position) in enumerate(zip(all_ids, positions, strict=True)):
        record = records[trajectory]
        offset = position - int(record["prompt_length"]) + 1
        if offset in offsets:
            candidates.append(idx)
            descriptions.append({
                "trajectory": trajectory, "prompt_id": str(record["prompt_id"]),
                "domain": str(record["domain"]), "offset": offset, "position": position,
            })
    anchor = data["token"].new_tensor(candidates)
    roots = data["winner"][anchor]
    root_eos = eos_mask(roots, eos)
    steps = torch.arange(1, K_EVAL + 1, device=anchor.device)
    requested = anchor[:, None] + steps
    rows = requested.clamp_max(len(data["z"]) - 1)
    previous = rows.sub(1).clamp_min(0)
    valid = (
        (requested < len(data["z"]))
        & data["trajectory"][rows].eq(data["trajectory"][anchor, None])
        & data["position"][rows].eq(data["position"][anchor, None] + steps)
        & data["token"][rows].eq(data["winner"][previous])
        & ~eos_mask(data["winner"][previous], eos)
        & ~data["prompt"][rows]
    ).long().cumprod(dim=1).bool()
    active = valid[:, 0]
    root_stops, active_rows = root_eos.tolist(), active.tolist()
    missing = {
        str(offset): {
            "candidate_rows": sum(item["offset"] == offset for item in descriptions),
            "root_eos": sum(item["offset"] == offset and stop for item, stop in zip(descriptions, root_stops)),
            "no_verified_root_successor": sum(
                item["offset"] == offset and not stop and not usable
                for item, stop, usable in zip(descriptions, root_stops, active_rows)
            ),
        }
        for offset in offsets
    }
    if not bool(active.any()):
        raise ValueError("Development bank has no anchor that can score a predicted token")
    selection = [record for record, keep in zip(descriptions, active_rows, strict=True) if keep]
    return AnchorPanel(anchor[active], rows[active], data["winner"][rows[active]], valid[active], roots[active], selection, missing)


@torch.inference_mode()
def replay_chain(model, z, memory, roots, targets, valid, head, eos):
    """After target-supplied root, feed only the draft's own last accepted token."""
    weight, bias, shortlist = head
    alive = torch.arange(len(z), device=z.device)
    next_token = roots
    reached = torch.zeros_like(valid)
    matches = torch.zeros_like(valid)
    for k in range(valid.shape[1]):
        if not len(alive):
            break
        z, memory = model._advance(z, memory, next_token)
        chosen = shortlist[F.linear(z, weight, bias).argmax(dim=-1)]
        reached[alive, k] = True
        agrees = chosen.eq(targets[alive, k])
        matches[alive, k] = agrees
        if k + 1 < valid.shape[1]:
            keep = agrees & ~eos_mask(chosen, eos) & valid[alive, k + 1]
            z, memory, next_token, alive = z[keep], memory[keep], chosen[keep], alive[keep]
    return reached, matches


@torch.inference_mode()
def replay_teacher(model, data, z, memory, rows, targets, head):
    weight, bias, shortlist = head
    closed_top1, projection_top1, errors = [], [], []
    for k in range(rows.shape[1]):
        exact = data["z"][rows[:, k]].to(z)
        z, memory = model._advance(z, memory, data["token"][rows[:, k]])
        label = targets[:, k]
        closed_top1.append(shortlist[F.linear(z, weight, bias).argmax(-1)].eq(label))
        projection_top1.append(shortlist[F.linear(exact, weight, bias).argmax(-1)].eq(label))
        errors.append((z - exact).square().mean(-1))
    return [torch.stack(values, dim=1) for values in (closed_top1, projection_top1, errors)]


@torch.inference_mode()
def replay_tree(model, z, memory, roots, targets, valid, head, eos_ids):
    from src.beam import BeamSettings
    from src.tensor_beam import expand_tensor_tree

    # Reuse the selected worker's proposal path and crop its primary-first order to Q6.
    plans = [SimpleNamespace(tokens=[token], parents=[-1]) for token in roots.tolist()]
    if z.is_cuda:
        torch.cuda.synchronize(z.device)
    start = perf_counter()
    expand_tensor_tree(
        model, ROMState(z, memory), roots, [Q6_DEPTH] * len(roots), plans,
        settings=BeamSettings(2, Q6_DEPTH, 6.0), gate=None, eos=set(), shortlist=head[2],
        prepared_head=head, depth=Q6_DEPTH, primary_first=True,
    )
    if z.is_cuda:
        torch.cuda.synchronize(z.device)
    proposal_ms = 1000 * (perf_counter() - start)
    counts = []
    for plan, row, known in zip(plans, targets.tolist(), valid.tolist(), strict=True):
        tokens, parents = plan.tokens[:Q6_CAP], plan.parents[:Q6_CAP]
        parent, accepted = 0, 0
        for target, present in zip(row, known, strict=True):
            if not present:
                break
            child = next((i for i in range(1, len(tokens)) if parents[i] == parent and tokens[i] == target), None)
            if child is None:
                break
            accepted += 1
            if target in eos_ids:
                break
            parent = child
        counts.append((accepted, len(tokens) - 1))
    return torch.tensor(counts, dtype=torch.long), proposal_ms


def shuffled_indices(records: list[dict]) -> tuple[list[int], int]:
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[(record["domain"], record["offset"])].append(i)
    order = list(range(len(records)))
    for indices in groups.values():
        for i, row in enumerate(indices):
            for candidate in indices[i + 1:] + indices[:i]:
                if records[row]["prompt_id"] != records[candidate]["prompt_id"]:
                    order[row] = candidate
                    break
    return order, sum(i != value for i, value in enumerate(order))


@torch.inference_mode()
def evaluate(model, data, panel, head, inverse, eos, batch_size, mode="normal"):
    starts = range(0, len(panel.indices), batch_size)
    eos_ids = set(eos.tolist())
    if mode == "shuffle":
        order, shuffled = shuffled_indices(panel.records)
        order = panel.indices.new_tensor(order)
    else:
        order, shuffled = None, None
    results = defaultdict(list)
    tree_ms = []
    for j in starts:
        sl = slice(j, j + batch_size)
        anchor = panel.indices[sl]
        z = data["z"][anchor].to(head[0])
        context_src = panel.indices[order[sl]] if order is not None else anchor
        memory = context_at(model, data, context_src, mode)
        available = panel.valid[sl]
        targets, roots, rows = panel.targets[sl], panel.roots[sl], panel.rows[sl]
        reached, matches = replay_chain(model, z, memory, roots, targets, available, head, eos)
        teacher, projected, mse = replay_teacher(model, data, z, memory, rows, targets, head)
        if j == 0:
            replay_tree(model, z, memory, roots, targets, available, head, eos_ids)
        tree, duration = replay_tree(model, z, memory, roots, targets, available, head, eos_ids)
        tree_ms.append(duration)
        observations = {
            "available": available, "in_shortlist": inverse[targets].ne(-100),
            "chain_reached": reached, "chain_match": matches, "teacher_match": teacher,
            "projection_match": projected, "state_mse": mse, "q6_accepted": tree[:, 0],
            "q6_proposed_draft": tree[:, 1],
        }
        for name, values in observations.items():
            results[name].append(values.cpu())
    return {name: torch.cat(values) for name, values in results.items()}, tree_ms, shuffled


def scores(result: dict, groups: dict[str, list[int]]) -> dict:
    def with_depth(num, den):
        return [float(x / d) if d else None for x, d in zip(num.tolist(), den.tolist(), strict=True)]

    output = {}
    for group, indices in groups.items():
        rows = {key: value[indices] for key, value in result.items()}
        n = len(indices)
        available = rows["available"]
        n_available = available.sum(0)
        reached = rows["chain_reached"].sum(0)
        hits = rows["chain_match"].sum(0)
        output[group] = {
            "anchors": n,
            "available_by_depth": n_available.tolist(),
            "shortlist_coverage": with_depth((rows["in_shortlist"] & available).sum(0), n_available),
            "chain_mean_prefix": float(hits.sum() / n),
            "chain_survival": (hits / n).tolist(),
            "chain_reached_by_depth": reached.tolist(),
            "chain_top1_when_reached": with_depth(hits, reached),
            "teacher_token_top1": with_depth((rows["teacher_match"] & available).sum(0), n_available),
            "teacher_token_state_mse": with_depth(rows["state_mse"].masked_fill(~available, 0).sum(0), n_available),
            "exact_projected_top1": with_depth((rows["projection_match"] & available).sum(0), n_available),
            "q6_mean_accepted_draft": float(rows["q6_accepted"].float().mean()),
            "q6_mean_proposed_draft": float(rows["q6_proposed_draft"].float().mean()),
            "q6_physical_query_cap": Q6_CAP,
        }
    return output


def clustered_diff(left: Tensor, right: Tensor, picks: list[int], records: list[dict], seed: int, draws: int) -> dict:
    clusters = defaultdict(list)
    for i in picks:
        clusters[records[i]["prompt_id"]].append(i)
    delta = (left - right).double()
    sums = torch.stack([delta[idx].sum() for idx in clusters.values()])
    counts = torch.tensor([len(idx) for idx in clusters.values()])
    output = {"mean_delta": float(delta[picks].mean()), "prompts": len(clusters), "ci95": None}
    if len(clusters) > 1:
        rng = torch.Generator().manual_seed(seed)
        samples = torch.randint(len(clusters), (draws, len(clusters)), generator=rng)
        means = sums[samples].sum(1) / counts[samples].sum(1)
        output["ci95"] = torch.quantile(means, means.new_tensor([0.025, 0.975])).tolist()
    return output


def training_counts(data: dict, windows: Tensor, inverse: Tensor) -> dict:
    coverage, greedy = [], []
    on_path = torch.ones_like(windows, dtype=torch.bool)
    for k in range(1, K_TRAIN + 1):
        rows = windows + k
        on_path &= data["token"][rows].eq(data["winner"][rows - 1])
        greedy.append(int(on_path.sum()))
        coverage.append(int(inverse[data["winner"][rows]].ne(-100).sum()))
    return {"windows": len(windows), "greedy_edges_through_depth": greedy, "shortlist_labels_by_depth": coverage}


def restore_initial(model, args, base_hash: str, projection: dict) -> tuple[str | None, str | None]:
    if args.init_dir is not None and model.arm != "A0":
        source_arm, root = model.arm, args.init_dir
    elif args.joint_init_r1_dir is not None and model.arm in JOINT_STARTS:
        source_arm, root = JOINT_STARTS[model.arm], args.joint_init_r1_dir
    else:
        return None, None
    source = root / f"{source_arm}.pt"
    initial = torch.load(source, map_location="cpu", weights_only=True)
    if initial["version"] != 1 or initial["arm"] != source_arm or initial["base_sha256"] != base_hash:
        raise ValueError(f"Warm-start archive does not match {source_arm} and its F0")
    if model.uses_layers and (
        initial["projection"]["layer_indices"] != projection["layer_indices"]
        or any(not torch.equal(initial["projection"][key], projection[key]) for key in ("mean", "encoder"))
    ):
        raise ValueError(f"Warm-start projection for {source_arm} differs from the new bank")
    state = initial["adapter"]
    if model.arm != source_arm:
        state = {"closure": model.base.residual.state_dict(), **state}
    model.load_adapter_state(state)
    return sha256_file(source), source_arm


def model_budget(model: ContextROM) -> dict:
    parts = {
        name: sum(p.numel() for p in module.parameters())
        for name, module in model.adapter_modules().items()
    }
    context_dim = CONTEXT_DIM if model.conditioned else 0
    history_rows = model.history if model.conditioned else 0
    history_observations = history_rows * (RANK + (2 * LAYER_DIM if model.uses_layers else 0))
    return {
        "trainable_params": sum(parts.values()), "trainable_param_components": parts,
        "persistent_z_per_node_dim": RANK, "context_dim": context_dim,
        "context_shared_across_nodes": bool(context_dim),
        "history_rows": history_rows, "history_observation_scalars": history_observations,
        "history_token_ids": history_rows,
        "logical_fp32_bytes": {
            "per_node_z": 4 * RANK, "per_anchor_context": 4 * context_dim,
            "history_observations_and_int64_token_ids": 4 * history_observations + 8 * history_rows,
        },
        "initial_transition": "random" if model.transition_mlp is not None or model.gru is not None else "original F0",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=R1_ARMS)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--batch", type=int, default=224)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--closure-lr", type=float, default=8e-4)
    parser.add_argument("--joint-f0-lr-scale", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=4511)
    parser.add_argument("--data-seed", type=int, default=338202)
    parser.add_argument("--offsets", type=int, nargs="+", default=(0, 12, 32))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--init-dir", type=Path, help="Warm start from matching adapter filenames")
    parser.add_argument("--joint-init-r1-dir", type=Path, help="Initialize A2-FT and A5-FT from their V1 adapters")
    parser.add_argument("--skip-diagnostics", action="store_true")
    args = parser.parse_args()
    if (
        args.updates < 0 or min(args.batch, args.eval_batch, args.bootstrap_draws) < 1
        or min(args.lr, args.closure_lr, args.joint_f0_lr_scale) <= 0 or min(args.offsets) < 0
    ):
        parser.error("Updates and offsets must be nonnegative; batch sizes, learning rates and bootstrap draws must be positive")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Run each arm at most once")
    if args.init_dir is not None and args.joint_init_r1_dir is not None:
        parser.error("Choose either matching warm-start checkpoints or warm-starting the joint arms from R1")
    if any(directory is not None and directory.resolve() == args.out.resolve()
           for directory in (args.init_dir, args.joint_init_r1_dir)):
        parser.error("Use separate warm-start and output directories")
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    base_hash, bank_hash = sha256_file(args.rom), sha256_file(args.bank)
    raw = torch.load(args.bank, map_location="cpu", weights_only=True)
    bank_rom_hash = raw.get("metadata", {}).get("source_sha256", {}).get("rom", raw.get("rom_sha256"))
    if bank_rom_hash is not None and bank_rom_hash != base_hash:
        raise ValueError("Bank latent coordinates were generated from a different ROM")
    projection = raw["projection"]
    eos = torch.tensor(raw["eos_token_ids"], device=device, dtype=torch.long)
    base = ROMSpec.load(args.rom, device=device, dtype=torch.float32)
    original_closure = {key: value.clone() for key, value in base.residual.state_dict().items()}
    vocab = base.head_weight.shape[0]
    shortlist = base.shortlist_ids(size=SHORTLIST)
    head = base.prepare_head(shortlist)
    if len(shortlist) != SHORTLIST or len(torch.unique(shortlist)) != SHORTLIST:
        raise ValueError("The frozen shortlist must have exactly 8192 distinct token IDs")
    inverse = torch.full((vocab,), -100, device=device, dtype=torch.long)
    inverse[shortlist] = torch.arange(SHORTLIST, device=device)
    train = read_split(raw["train"], device, vocab)
    dev = read_split(raw["dev"], device, vocab)
    del raw
    windows = train_windows(train, eos)
    schedule = sample_schedule(windows, updates=args.updates, batch=args.batch, seed=args.data_seed)
    torch.save(schedule, args.out / "train_draws.pt")
    panel = make_panel(dev, tuple(args.offsets), eos)
    groups = {"all": list(range(len(panel.indices)))}
    for k in args.offsets:
        group = [i for i, row in enumerate(panel.records) if row["offset"] == k]
        if group:
            groups[str(k)] = group
    fit_provenance = {
        "bank_sha256": bank_hash, "base_sha256": base_hash, "seed": args.seed, "data_seed": args.data_seed,
        "updates": args.updates, "batch_windows": args.batch, "horizon": K_TRAIN, "lambda_z": 0.15,
        "lr": args.lr, "closure_lr": args.closure_lr, "joint_f0_lr_scale": args.joint_f0_lr_scale,
        "precision": "float32 highest",
        "train_draws_sha256": sha256_file(args.out / "train_draws.pt"),
        "unique_sampled_windows": len(schedule.unique()),
        "legal_training": training_counts(train, windows, inverse),
        "sampled_training": training_counts(train, schedule.flatten().to(device), inverse),
    }
    report = {
        "fit": fit_provenance, "models": {}, "paired": {}, "excluded_anchor_rows": panel.missing,
        "design": {
            "offsets": list(args.offsets), "greedy_horizon": K_EVAL, "fixed_shortlist": SHORTLIST,
            "q6": {"cap_including_root": Q6_CAP, "depth": Q6_DEPTH, "lanes": 2, "margin": 6.0,
                   "primary_first": True, "mode": "archived greedy replay, eager proposer timing"},
            "bootstrap_draws": args.bootstrap_draws, "cluster_key": "prompt_id",
            "prefilled_target_root_counted_as_draft": False,
        },
    }
    all_results = {}
    print(json.dumps({"event": "bank_ready", "fit": fit_provenance, "active_dev_anchors": len(panel.indices)}), flush=True)
    with (args.out / "paired_rows.jsonl").open("w", encoding="utf-8") as records_out:
        for arm in args.arms:
            torch.manual_seed(args.seed)
            base.residual.load_state_dict(original_closure)
            model = ContextROM(base, arm)
            init_hash, init_arm = restore_initial(model, args, base_hash, projection)
            trained_started = perf_counter()
            curve = fit_arm(model, train, schedule, head, inverse, args)
            training_seconds = perf_counter() - trained_started
            if arm != "A0":
                save_context_checkpoint(
                    args.out / f"{arm}.pt", model, base_hash, projection=projection,
                    metadata={**fit_provenance, "init_sha256": init_hash, "init_arm": init_arm,
                              "model_budget": model_budget(model), "curve": curve},
                )
            modes = ["normal"]
            if arm in ("A5", "A5-FT", "B3") and not args.skip_diagnostics:
                modes.extend(("zero", "shuffle", "no-layers", "no-history"))
            for mode in modes:
                name = arm if mode == "normal" else f"{arm}-{mode}"
                values, timing, shuffled = evaluate(model.eval(), dev, panel, head, inverse, eos, args.eval_batch, mode)
                all_results[name] = values
                observations = scores(values, groups)
                report["models"][name] = {
                    "metrics": observations,
                    **model_budget(model), "train_seconds": training_seconds, "train_curve": curve,
                    "init_sha256": init_hash, "init_arm": init_arm,
                    "q6_eager_draft_ms_per_batch": timing, "q6_eager_draft_ms_per_anchor": sum(timing) / len(panel.indices),
                    "different_prompt_shuffle_anchors": shuffled,
                }
                rows = {key: tensor.tolist() for key, tensor in values.items()}
                labels = panel.targets.tolist()
                for i, record in enumerate(panel.records):
                    valid_labels = [label if available else None for label, available in zip(labels[i], rows["available"][i], strict=True)]
                    metrics = {key: value[i] for key, value in rows.items()}
                    records_out.write(json.dumps({"arm": name, **record, "target_labels": valid_labels, **metrics}) + "\n")
                records_out.flush()
                print(json.dumps({"event": "evaluated", "arm": name, **observations["all"]}), flush=True)
            (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    extra_pairs = {
        "A5": ("A3", "A4"), "A5-FT": ("A2-FT", "A5"),
        "B3": ("B3-A2", "A5", "A5-FT"), "B6": ("A5", "A5-FT", "B3"),
        "B7": ("A5", "A5-FT", "B3", "B6"),
    }
    for name, values in all_results.items():
        controls = ["A0", "A0-FT", "A2"]
        controls.extend(extra_pairs.get(name, ()))
        if not name in ARMS:
            controls.append(name.rsplit("-", 1)[0])
        for control in controls:
            if control == name or control not in all_results:
                continue
            reference = all_results[control]
            report["paired"][f"{name} - {control}"] = {
                group: {
                    metric: clustered_diff(left, right, picks, panel.records, args.data_seed, args.bootstrap_draws)
                    for metric, left, right in (
                        ("chain_prefix", values["chain_match"].sum(1), reference["chain_match"].sum(1)),
                        ("q6_accepted", values["q6_accepted"], reference["q6_accepted"]),
                    )
                }
                for group, picks in groups.items()
            }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

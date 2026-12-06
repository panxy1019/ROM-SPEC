"""Replay the scaled Qwen3-8B training trajectories and fit the full-width drafter."""

import argparse
import json
import math
import sys
import sysconfig
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.final_dense_control import make_net, shard
from benchmarks.paired_rom import file_digest, save_json, sha256
from benchmarks.scale_data import make_examples
from src.rom import ROMSpec


OUT = Path("results/icml-upgrade/external")
MODEL = Path("models/Qwen3-8B")
BASE = Path("artifacts/qwen-states.pt")
BASIS = Path("artifacts/qwen-ridge.pt")
PRODUCTION = Path("artifacts/qwen-scaled.pt")
SHARDS = tuple(Path(f"artifacts/qwen-extra-{chunk}.pt") for chunk in range(4))
HIDDEN, EMBED, WIDTH, VOCAB, HORIZON = 4096, 128, 32, 8192, 4
SEED, STEPS, BATCH = 4511, 5200, 224
WINDOWS, ROWS = 533765, 554501


def read(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def save_tensor(path, value):
    partial = path.with_suffix(path.suffix + ".part")
    torch.save(value, partial)
    partial.replace(path)


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def verify_plan_sources(provenance, paths):
    for path in paths:
        if file_digest(path) != provenance["source_sha256"][str(path)]:
            raise ValueError(f"Frozen replay input changed after planning: {path}")


def window_starts(seq):
    return torch.where(seq[:-HORIZON].eq(seq[HORIZON:]))[0]


def archive_identity(base, extra):
    train = base["split"].eq(0)
    joined = {key: torch.cat([base[key][train], *[
        x[key] + 10000 if key == "seq" else x[key] for x in extra
    ]]) for key in ("token", "greedy", "seq")}
    starts = window_starts(joined["seq"])
    if len(starts) != WINDOWS or len(joined["seq"]) != ROWS:
        raise ValueError(f"Unexpected production fit cohort: {len(starts)} windows / {len(joined['seq'])} rows")
    return joined, starts


def make_replay_plan(output):
    """Rebuild the exact padded sample groups from the original token ledger."""
    begin = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = make_examples()
    if len(examples) != 4800:
        raise ValueError(f"Expected the original 4,800 examples, got {len(examples)}")
    extra = [read(path) for path in SHARDS]
    data, starts = archive_identity(read(BASE), extra)
    chunks = []
    teacher_forced = 0
    generation_config = json.loads((MODEL / "generation_config.json").read_text())
    ends = generation_config["eos_token_id"]
    ends = {ends} if isinstance(ends, int) else set(ends)
    for chunk, latent in enumerate(extra):
        offset = 1200 * chunk
        ids, sizes = torch.unique_consecutive(latent["seq"], return_counts=True)
        if ids.tolist() != list(range(offset, offset + 1200)):
            raise ValueError(f"Shard sequence order changed for {SHARDS[chunk]}")
        rows = []
        cursor = 0
        for i, size in enumerate(sizes.tolist()):
            source, prompt, reference = examples[offset + i]
            if source == "gsm-train":
                if (i % 16) % 3 == 0:
                    prompt = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}], tokenize=False,
                        add_generation_prompt=True, enable_thinking=False,
                    )
                else:
                    prompt += "\n"
            prefix = tokenizer.encode(prompt, add_special_tokens=True)[-192:]
            span = latent["token"][cursor:cursor + size].tolist()
            if not prefix or prefix[-1] != span[0]:
                raise ValueError(f"Archived boundary token differs in sequence {offset + i}")
            if i % 64 >= 16:
                expected = tokenizer.encode(reference, add_special_tokens=False)[:144]
                if expected != span[1:]:
                    raise ValueError(f"Teacher-forced continuation differs in sequence {offset + i}")
                teacher_forced += 1
            elif not 1 <= size - 1 <= 80 or (size - 1 < 80 and span[-1] not in ends):
                raise ValueError(f"Archived greedy continuation violates its stop rule in sequence {offset + i}")
            if i % 64 < 16:
                eos_positions = [index for index, token in enumerate(span[1:], start=1) if token in ends]
                if eos_positions and eos_positions != [size - 1]:
                    raise ValueError(f"Archived continuation contains a nonterminal EOS in sequence {offset + i}")
            rows.append({"tokens": prefix[:-1] + span, "span": size})
            cursor += size
        if cursor != len(latent["z"]):
            raise ValueError("Replay plan skipped archived hidden rows")
        chunks.append(rows)
    plan_path = output / "replay_plan.json"
    save_json(plan_path, {"pad_token_id": tokenizer.pad_token_id, "chunks": chunks})
    sources = [*SHARDS, BASE, BASIS, PRODUCTION, MODEL / "config.json",
               MODEL / "generation_config.json", MODEL / "tokenizer.json",
               MODEL / "model.safetensors.index.json", MODEL / ".source-manifest.json",
               Path("data/prior/raw/gsm8k_train.jsonl"), Path("benchmarks/scale_data.py"),
               Path("benchmarks/scale_fit.py"), Path("src/rom.py"), Path(__file__)]
    summary = {
        "full_state_source": "Original base BF16 activations and frozen BF16 target replay of original padded token groups",
        "python": sys.version,
        "stdlib": sysconfig.get_path("stdlib"),
        "source_sha256": {str(path): file_digest(path) for path in sources if path.exists()},
        "plan_sha256": file_digest(plan_path),
        "rows": {"base_train": ROWS - sum(len(x["seq"]) for x in extra),
                 "scaled": [len(x["seq"]) for x in extra]},
        "sequences": 5184,
        "checked_boundary_tokens": len(examples),
        "checked_teacher_forced_continuations": teacher_forced,
        "archived_greedy_continuations": len(examples) - teacher_forced,
        "exact_window_ids_sha256": sha256(torch.stack((data["seq"][starts], starts), dim=1).numpy().tobytes()),
        "windows": len(starts),
        "wall_seconds": perf_counter() - begin,
    }
    save_json(output / "replay_plan_receipt.json", summary)
    print(f"Replay plan validated {len(starts)} windows; {teacher_forced} teacher-forced sequences matched", flush=True)


@torch.inference_mode()
def replay_full_states(output, requested_chunks):
    plan_path = output / "replay_plan.json"
    if not plan_path.exists():
        make_replay_plan(output)
    plan = json.loads(plan_path.read_text())
    provenance = json.loads((output / "replay_plan_receipt.json").read_text())
    if file_digest(plan_path) != provenance["plan_sha256"]:
        raise ValueError("Replay token manifest changed since validation")
    verify_plan_sources(provenance, [BASIS, *(SHARDS[i] for i in requested_chunks), MODEL / "config.json",
                                     MODEL / "model.safetensors.index.json"])
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    load_start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True,
    ).to(device).eval()
    rom = ROMSpec.load(BASIS, device=device)
    torch.cuda.synchronize(device)
    load_seconds = perf_counter() - load_start
    for chunk in requested_chunks:
        target_path = output / f"dense_full_state_{chunk}.pt"
        receipt_path = output / f"dense_full_state_{chunk}.json"
        if target_path.exists() or receipt_path.exists():
            raise FileExistsError(f"Preserve or validate existing replay at {target_path}")
        latent = read(SHARDS[chunk])
        rows = plan["chunks"][chunk]
        states = torch.empty((len(latent["z"]), HIDDEN), dtype=torch.bfloat16)
        diff_squared = max_absolute = 0.0
        labels_equal = projected_entries_equal = projected_rows_equal = cursor = 0
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        for off in range(0, len(rows), 16):
            group = rows[off:off + 16]
            width = max(len(row["tokens"]) for row in group)
            tensor = torch.tensor([
                [plan["pad_token_id"]] * (width - len(row["tokens"])) + row["tokens"] for row in group
            ], device=device)
            mask = torch.tensor([
                [0] * (width - len(row["tokens"])) + [1] * len(row["tokens"]) for row in group
            ], device=device)
            final = model.model(input_ids=tensor, attention_mask=mask,
                                position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                                use_cache=False).last_hidden_state
            for j, row in enumerate(group):
                span = row["span"]
                actual = final[j, -span:]
                states[cursor:cursor + span] = actual.cpu()
                reencoded = rom.encode(actual).half().cpu()
                expected = latent["z"][cursor:cursor + span]
                same = reencoded.eq(expected)
                projected_entries_equal += int(same.sum())
                projected_rows_equal += int(same.all(1).sum())
                abs_delta = (reencoded.float() - expected.float()).abs()
                diff_squared += float(abs_delta.square().sum())
                max_absolute = max(max_absolute, float(abs_delta.max()))
                labels = torch.cat([model.lm_head(x).argmax(-1) for x in actual.split(32)]).cpu()
                labels_equal += int(labels.eq(latent["greedy"][cursor:cursor + span]).sum())
                cursor += span
            if off % 320 == 0:
                print(f"replay shard {chunk} sequence {off}/{len(rows)}", flush=True)
        torch.cuda.synchronize(device)
        forward_seconds = perf_counter() - start
        if cursor != len(states):
            raise ValueError("Full-state replay did not cover every archived row")
        # Verify calibration provenance before any fit sees these trajectories.
        if projected_entries_equal != latent["z"].numel() or labels_equal != len(states):
            print(f"Projection/label replay numerics differ for shard {chunk}; preserving the audit", flush=True)
        start = perf_counter()
        save_tensor(target_path, {"final": states})
        summary = {
            "chunk": chunk, "path": str(target_path), "bytes": target_path.stat().st_size,
            "archive_sha256": provenance["source_sha256"][str(SHARDS[chunk])],
            "plan_sha256": provenance["plan_sha256"], "model": str(MODEL),
            "dtype": str(states.dtype), "sdpa_backend": model.config._attn_implementation,
            "torch": str(torch.__version__), "rows": len(states), "labels_equal": labels_equal,
            "projection_rows_equal": projected_rows_equal,
            "projection_entries_equal": projected_entries_equal,
            "projection_entries": latent["z"].numel(),
            "projection_rmse": (diff_squared / latent["z"].numel()) ** .5,
            "projection_max_absolute": max_absolute,
            "frozen_target_load_seconds": load_seconds,
            "full_state_replay_seconds": forward_seconds,
            "save_seconds": perf_counter() - start,
            "max_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "sha256": file_digest(target_path),
        }
        save_json(receipt_path, summary)
        print(json.dumps(summary, sort_keys=True), flush=True)


def train(output, steps):
    """Fit on the same horizon-four windows, shortlist, updates and batch as the scaled ROM."""
    dest = output / "dense_4096.pt"
    if dest.exists():
        raise FileExistsError(f"Preserve existing checkpoint at {dest}")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    t0 = perf_counter()
    base = read(BASE)
    extra = [read(path) for path in SHARDS]
    tensors, indices = archive_identity(base, extra)
    provenance = json.loads((output / "replay_plan_receipt.json").read_text())
    verify_plan_sources(provenance, [BASE, PRODUCTION, *SHARDS])
    if sha256(torch.stack((tensors["seq"][indices], indices), dim=1).numpy().tobytes()) != provenance["exact_window_ids_sha256"]:
        raise ValueError("The fitted full-state windows differ from the replay ledger")
    replay_paths = [output / f"dense_full_state_{chunk}.pt" for chunk in range(4)]
    replay = [json.loads(path.with_suffix(".json").read_text()) for path in replay_paths]
    for receipt, path, original in zip(replay, replay_paths, SHARDS):
        if (receipt["plan_sha256"] != provenance["plan_sha256"]
                or receipt["archive_sha256"] != provenance["source_sha256"][str(original)]
                or receipt["sha256"] != file_digest(path)):
            raise ValueError(f"Full-state shard provenance failed for {path}")

    seed_states = base["final"][base["split"].eq(0)].to(device).float()
    center = seed_states.mean(0)
    scale = (seed_states - center).square().mean(0).sqrt().clamp_min(.0001)
    states = torch.empty((ROWS, HIDDEN), device=device, dtype=torch.bfloat16)
    cursor = 0
    for raw in (seed_states, *(read(path)["final"] for path in replay_paths)):
        for chunk in raw.split(4096):
            nrows = chunk.shape[0]
            states[cursor:cursor+nrows] = chunk.to(device=device, dtype=torch.bfloat16)
            cursor += nrows
    if cursor != ROWS:
        raise ValueError(f"Expected {ROWS} full-state rows, loaded {cursor}")
    del seed_states, base, extra
    shortlist = torch.tensor(read(PRODUCTION)["config"]["shortlist_ids"], device=device)
    tokens, labels = (tensors[key].to(device) for key in ("token", "greedy"))
    embedding_weight = shard("model.embed_tokens.weight")[:, :EMBED].contiguous().to(device)
    embedding_scale = embedding_weight[tokens.unique()].float().square().mean().sqrt()
    lm_weight = shard("lm_head.weight")[shortlist.cpu()].to(device).float()
    inv = torch.full((len(embedding_weight),), -100, device=device, dtype=torch.long)
    expected_shortlist = (2 * labels.bincount(minlength=len(inv)) + tokens.bincount(minlength=len(inv)))
    expected_shortlist = expected_shortlist.argsort(descending=True, stable=True)[:VOCAB]
    if not torch.equal(shortlist, expected_shortlist):
        raise ValueError("Dense and production ROM shortlist IDs differ")
    inv[shortlist] = torch.arange(len(shortlist), device=device)
    labels = inv[labels]
    head = (lm_weight * scale).bfloat16()
    bias = (lm_weight @ center).bfloat16()
    del lm_weight
    indices = indices.to(device)
    net = make_net(HIDDEN, EMBED, WIDTH).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=.0008)
    trainable = sum(p.numel() for p in net.parameters())
    torch.cuda.synchronize(device)
    preparation_seconds = perf_counter() - t0
    optimizer_start = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    losses = []
    generator = torch.Generator(device=device).manual_seed(SEED)
    complete_pass = indices[torch.randperm(len(indices), generator=generator, device=device)]
    pass_steps = math.ceil(len(indices) / BATCH)
    sampled_starts = []
    for step in range(steps):
        if step < pass_steps:
            anchor = complete_pass[step * BATCH:(step + 1) * BATCH]
        else:
            anchor = indices[torch.randint(len(indices), (BATCH,), generator=generator, device=device)]
        sampled_starts.append(anchor)
        prediction = (states[anchor].float() - center) / scale
        loss = 0.0
        for j in range(1, HORIZON + 1):
            target_rows = anchor + j
            emb = embedding_weight[tokens[target_rows]].float() / embedding_scale
            prediction = prediction + net(torch.cat((prediction, emb), dim=-1))
            target = (states[target_rows].float() - center) / scale
            logits = F.linear(prediction.bfloat16(), head, bias).float()
            y = labels[target_rows]
            ce = F.cross_entropy(logits, y, ignore_index=-100, reduction="sum") / y.ne(-100).sum().clamp_min(1)
            loss += (ce + .15 * F.mse_loss(prediction, target)) / j ** .5
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        optim.step()
        if step == int(.7 * steps):
            optim.param_groups[0]["lr"] *= .35
        if step % 400 == 0 or step == steps - 1:
            value = float(loss.detach())
            if not torch.isfinite(loss):
                raise RuntimeError(f"The dense fit diverged in update {step}")
            losses.append(dict(update=step, loss=value))
            print(f"train {step}/{steps} loss={value:.6g}", flush=True)
    torch.cuda.synchronize(device)
    optimizer_seconds = perf_counter() - optimizer_start
    checkpoint = {"net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                  "shortlist": shortlist.cpu(), "center": center.cpu(), "scale": scale.cpu(),
                  "embedding_scale": embedding_scale.cpu(), "head": head.cpu(), "bias": bias.cpu()}
    save_tensor(dest, checkpoint)
    persistent = {k: tensor_bytes(v) for k, v in checkpoint.items() if k != "net"}
    persistent["net"] = sum(tensor_bytes(v) for v in checkpoint["net"].values())
    draws = torch.cat(sampled_starts).cpu()
    summary = {
        "checkpoint_sha256": file_digest(dest), "fit_source_sha256": file_digest(__file__),
        "window_ids_sha256": provenance["exact_window_ids_sha256"],
        "plan_sha256": provenance["plan_sha256"], "full_state_receipts": replay,
        "windows": len(indices), "unique_sampled_starts": int(draws.unique().numel()),
        "draw_count": draws.numel(), "draw_sha256": sha256(draws.numpy().tobytes()),
        "sampling": "Seeded permutation for one pass, then uniform with replacement. The production ROM used replacement throughout.",
        "updates_to_cover_all_windows": pass_steps,
        "optimizer": "AdamW, initial LR 8e-4; multiply by 0.35 at 70% of updates; global gradient norm cap 2",
        "trainable_parameters": trainable,
        "hidden_width": HIDDEN, "residual_bottleneck": WIDTH, "shortlist": VOCAB,
        "seed": SEED, "updates": steps, "batch": BATCH, "horizon": HORIZON,
        "raw_target_state_dtype": "bfloat16", "shortlist_head_dtype": "bfloat16",
        "normalization_optimizer_and_dynamics_dtype": "float32",
        "embedding": "Frozen first 128 target embedding channels. Inference reuses the target embedding storage.",
        "calibration_seconds": 0.0, "loss": losses,
        "fit_preparation_seconds": preparation_seconds, "optimizer_seconds": optimizer_seconds,
        "persistent_bytes": persistent, "train_peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
    }
    save_json(output / "dense_fit.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "replay", "train"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--chunk", nargs="+", type=int, choices=range(4), default=list(range(4)))
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "plan":
        make_replay_plan(args.output)
    elif args.phase == "replay":
        replay_full_states(args.output, args.chunk)
    else:
        train(args.output, args.steps)


if __name__ == "__main__":
    main()

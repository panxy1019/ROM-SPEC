"""Collect prompt-disjoint Phase III context rows from frozen BF16 Qwen3-8B."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

SHALLOW_RANK = 32
ANCHORS = (0, 12, 32)
ARCHIVE_BATCH = 16
FROZEN_ROM_SHA256 = "51318d0ec0284750cc333cc48af744c55fdbe961b6205c80704b10d34384d269"


@dataclass
class Trajectory:
    id: int
    tokens: list[int]
    prompt_length: int
    prompt_id: str
    document_id: str
    domain: str
    prompt_text: str
    source: str
    archived_winners: torch.Tensor | None = None


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked_file(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Frozen input digest differs for {path}: {actual}")
    return actual


def token_hash(tokens):
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def normalized_hash(text):
    return sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def archive_examples(gsm_path, stdlib):
    """Rebuild Phase I scale-data prompt and document IDs from its pinned sources."""
    raw = [json.loads(line) for line in gsm_path.read_text(encoding="utf-8").splitlines()]
    shuffled = list(enumerate(raw))
    random.Random(7921).shuffle(shuffled)
    math = [(f"gsm8k/train/{i}", f"gsm8k/train/{i}", row["question"], "math")
            for i, row in shuffled[240:2640]]
    excluded = {"test", "tests", "site-packages", "dist-packages", "ensurepip"}
    code = []
    for path in sorted(stdlib.rglob("*.py")):
        if excluded.intersection(path.relative_to(stdlib).parts):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        except (UnicodeError, OSError):
            continue
        document = f"cpython/{path.relative_to(stdlib).as_posix()}"
        for i in range(10, len(lines) - 12, 31):
            answer = "".join(lines[i:i + 16])
            if answer.strip() and len(answer) > 80:
                code.append((f"{document}:{i}", document, "".join(lines[i - 10:i]), "code"))
    chooser = random.Random(75821)
    chooser.shuffle(code)
    examples = [item for pair in zip(math, code[:2400]) for item in pair]
    chooser.shuffle(examples)
    if len(examples) != 4800:
        raise ValueError(f"Expected 4800 source prompts from {stdlib}, found {len(examples)}")
    return examples


def archive_groups(plan_path, archive_root, model_path, tokenizer, eos, count, seed, include_controlled):
    plan = json.loads(plan_path.read_text())
    proof_path = plan_path.with_name("replay_plan_receipt.json")
    proof = json.loads(proof_path.read_text())
    sources = proof["source_sha256"]
    hashes = {"archive_plan": checked_file(plan_path, proof["plan_sha256"]),
              "archive_receipt": digest(proof_path)}
    for filename in ("config.json", "tokenizer.json", "generation_config.json", "model.safetensors.index.json"):
        hashes[filename] = checked_file(model_path / filename, sources[f"models/Qwen3-8B/{filename}"])
    gsm = "data/prior/raw/gsm8k_train.jsonl"
    hashes["gsm8k"] = checked_file(archive_root / gsm, sources[gsm])
    examples = archive_examples(archive_root / gsm, Path(proof["stdlib"]))
    if len(plan["chunks"]) != 4 or any(len(chunk) != 1200 for chunk in plan["chunks"]):
        raise ValueError("Unexpected frozen archive geometry")
    groups = [(chunk, start) for chunk in range(4) for start in range(0, 1200, ARCHIVE_BATCH)
              if include_controlled or start % 64 == 0]
    random.Random(seed).shuffle(groups)
    if count > len(groups) * ARCHIVE_BATCH:
        raise ValueError(f"Archive selection requests {count} rows of prompts from {len(groups) * ARCHIVE_BATCH}")
    shards = {}
    selected = []
    for chunk, start in groups[:(count + ARCHIVE_BATCH - 1) // ARCHIVE_BATCH]:
        if chunk not in shards:
            shard_path = f"artifacts/qwen-extra-{chunk}.pt"
            hashes[shard_path] = checked_file(archive_root / shard_path, sources[shard_path])
            shard = torch.load(archive_root / shard_path, mmap=True, map_location="cpu", weights_only=True)
            ids, sizes = shard["seq"].unique_consecutive(return_counts=True)
            if ids.tolist() != list(range(1200 * chunk, 1200 * (chunk + 1))):
                raise ValueError(f"Frozen archive IDs differ for shard {chunk}")
            sizes = sizes.tolist()
            if sizes != [row["span"] for row in plan["chunks"][chunk]]:
                raise ValueError(f"Frozen archive spans differ for shard {chunk}")
            shards[chunk] = (shard["token"].split(sizes), shard["greedy"].split(sizes))
        tokens, winners = shards[chunk]
        batch = []
        for i in range(start, start + ARCHIVE_BATCH):
            ordinal = 1200 * chunk + i
            prompt_id, document_id, prompt_text, domain = examples[ordinal]
            formatted = prompt_text
            if domain == "math":
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False,
                ) if (i % 16) % 3 == 0 else prompt_text + "\n"
            row = plan["chunks"][chunk][i]
            ids = row["tokens"]
            prefix_length = len(ids) - row["span"] + 1
            verified_prompt = tokenizer.encode(formatted, add_special_tokens=True)[-192:]
            if (not verified_prompt or verified_prompt != ids[:prefix_length]
                    or ids[prefix_length - 1:] != tokens[i].tolist()):
                raise ValueError(f"Frozen prompt or archived consumed span differs at sequence {ordinal}")
            eos_index = next((j for j in range(prefix_length, len(ids)) if ids[j] in eos), len(ids))
            source = "archived_greedy_candidate" if start % 64 == 0 else "archived_controlled"
            # Retain original sequence length in the model forward for the old batch geometry.
            entry = Trajectory(10000 + ordinal, ids, prefix_length, prompt_id, document_id,
                               domain, prompt_text, source, winners[i])
            batch.append((entry, eos_index))
        selected.append(batch)
    return selected, hashes, plan["pad_token_id"]


def development_panel(path, tokenizer, limit):
    panel = json.loads(path.read_text())
    rows = panel["selected"]
    if sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != panel["selection_sha256"]:
        raise ValueError("Phase II development prompt selection digest differs")
    if not 1 <= limit <= len(rows) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Invalid development selection of {limit} from {len(rows)} prompts")
    # For a reduced smoke selection, keep both domains and retain original IDs.
    if limit < len(rows):
        seen = Counter()
        domains = sorted({row["domain"] for row in rows})
        quota = {d: limit // len(domains) + (i < limit % len(domains)) for i, d in enumerate(domains)}
    else:
        quota = Counter(row["domain"] for row in rows)
        seen = Counter()
    dev = []
    for i, row in enumerate(rows):
        domain = row["domain"]
        if seen[domain] >= quota[domain]:
            continue
        seen[domain] += 1
        raw = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if token_hash(raw) != row["raw_token_sequence_sha256"]:
            raise ValueError(f"Frozen dev prompt tokenization differs for {row['id']}")
        encoded = tokenizer.encode(row["prompt"], add_special_tokens=True)
        dev.append(Trajectory(i, encoded, len(encoded), row["id"], row["id"], domain,
                              row["prompt"], "target_greedy"))
    return dev, digest(path)


def ensure_disjoint(train, dev):
    for field in ("prompt_id", "document_id"):
        overlap = {getattr(x, field) for x in train} & {getattr(x, field) for x in dev}
        if overlap:
            raise ValueError(f"Train/development overlap by {field}: {sorted(overlap)[:4]}")
    if {normalized_hash(x.prompt_text) for x in train} & {normalized_hash(x.prompt_text) for x in dev}:
        raise ValueError("Train/development normalized prompts overlap")
    train_tokens = {token_hash(x.tokens[:x.prompt_length]) for x in train}
    if train_tokens & {token_hash(x.tokens) for x in dev}:
        raise ValueError("Train/development tokenized prompts overlap")


@dataclass
class Observation:
    z: torch.Tensor
    layers: torch.Tensor                 # [rows, 2, hidden], raw BF16 until fitted/projection
    final: torch.Tensor                  # [rows, hidden], final normalized raw BF16
    positions: torch.Tensor
    tokens: torch.Tensor
    winners: torch.Tensor


class Capture:
    def __init__(self, model, rom, layer_indices):
        self.model = model
        self.rom = rom
        self.features = [None] * len(layer_indices)
        self.hooks = [model.model.layers[index].register_forward_hook(self.hook(slot))
                      for slot, index in enumerate(layer_indices)]

    def hook(self, slot):
        def capture(_block, _inputs, output):
            self.features[slot] = output[0] if isinstance(output, tuple) else output
        return capture

    def close(self):
        for hook in self.hooks:
            hook.remove()

    def forward(self, ids, mask, positions, cached, cache=None):
        self.features[:] = [None] * len(self.features)
        result = self.model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                  use_cache=cached, past_key_values=cache)
        final = result.last_hidden_state
        if final.dtype != torch.bfloat16 or any(
            row is None or row.dtype != torch.bfloat16 or row.shape != final.shape for row in self.features
        ):
            raise ValueError("Target must provide BF16 post-block and final normalized hidden states")
        return final, result.past_key_values

    def head(self, features):
        logits = self.model.lm_head(features)
        if logits.dtype != torch.bfloat16 or logits.shape[-1] != self.model.config.vocab_size:
            raise ValueError("Target winners require the original full-vocabulary BF16 LM head")
        return logits.argmax(-1)

    def rows(self, final, slot, start, finish, src_start, tokens, logits_start=None):
        def winners(block):
            return torch.cat([self.head(x) for x in block.split(32)]).cpu()

        limits = slice(start, finish)
        layers = torch.stack([layer[slot, limits] for layer in self.features], dim=1)
        z = self.rom.encode(final[slot, limits]).cpu()
        if logits_start is None:
            labels = winners(final[slot, limits])
        else:
            # Keep LM-head GEMM chunks identical to the original archive replay.
            prompt_labels = winners(final[slot, start:logits_start]) if start < logits_start else None
            archive_labels = winners(final[slot, logits_start:])[:finish - logits_start]
            labels = torch.cat((prompt_labels, archive_labels)) if prompt_labels is not None else archive_labels
        return Observation(z, layers.cpu(), final[slot, limits].cpu(),
                           torch.arange(src_start, src_start + finish - start), tokens[slot, limits].cpu(), labels)


def pad_tokens(sequences, pad, device):
    width = max(map(len, sequences))
    ids, mask = [], []
    for seq in sequences:
        padding = width - len(seq)
        ids.append([pad] * padding + seq)
        mask.append([0] * padding + [1] * len(seq))
    return torch.tensor(ids, device=device), torch.tensor(mask, device=device)


def replay(capture, batch, keep, history, pad, device):
    ids, mask = pad_tokens([row.tokens for row, _ in batch], pad, device)
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    final, _ = capture.forward(ids, mask, positions, cached=False)
    for slot, (row, eos_index) in enumerate(batch[:keep]):
        start = max(0, row.prompt_length - history)
        padding = ids.shape[1] - len(row.tokens)
        obs = capture.rows(final, slot, padding + start, padding + eos_index, start, ids,
                           logits_start=padding + row.prompt_length - 1)
        yield row, obs


def concat_observations(parts):
    return Observation(*(torch.cat([getattr(item, key) for item in parts])
                         for key in ("z", "layers", "final", "positions", "tokens", "winners")))


def generate(capture, batch, history, pad, eos, steps, device):
    ids, mask = pad_tokens([row.tokens[:row.prompt_length] for row in batch], pad, device)
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    final, cache = capture.forward(ids, mask, positions, cached=True)
    parts = []
    for slot, row in enumerate(batch):
        n = min(history, row.prompt_length)
        parts.append([capture.rows(final, slot, ids.shape[1] - n, ids.shape[1], row.prompt_length - n, ids)])
    # Evaluate the last prompt state's winner with exactly the same batched head as decode.
    next_token = capture.head(final[:, -1])
    for slot, item in enumerate(next_token.cpu()):
        parts[slot][-1].winners[-1] = item
    stop = torch.tensor(eos, device=device)
    active = torch.ones(len(batch), dtype=torch.bool, device=device)
    for step in range(1, steps + 1):
        active &= ~torch.isin(next_token, stop)
        active_slots = active.nonzero().flatten().tolist()
        if not active_slots:
            break
        ids = torch.where(active, next_token, pad).unsqueeze(1)
        mask = torch.cat((mask, active.long().unsqueeze(1)), dim=1)
        position = (mask.sum(dim=1, keepdim=True) - 1).clamp_min(0)
        final, cache = capture.forward(ids, mask, position, cached=True, cache=cache)
        next_token = capture.head(final[:, 0])
        active_gpu = torch.tensor(active_slots, device=device)
        final_rows = final[active_gpu, 0]
        z = capture.rom.encode(final_rows).cpu()
        final_rows = final_rows.cpu()
        layers = torch.stack([layer[active_gpu, 0] for layer in capture.features], dim=1).cpu()
        consumed = ids[active_gpu, 0].cpu()
        winners = next_token[active_gpu].cpu()
        for j, slot in enumerate(active_slots):
            source = torch.tensor([batch[slot].prompt_length - 1 + step])
            parts[slot].append(Observation(z[j:j+1], layers[j:j+1], final_rows[j:j+1], source,
                                           consumed[j:j+1], winners[j:j+1]))
    for row, observations in zip(batch, parts):
        yield row, concat_observations(observations)


def fit_projection(parts, max_rows, seed, device):
    all_rows = torch.cat([obs.layers for row, obs in parts], dim=0)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(all_rows), generator=generator)[:max_rows]
    if len(indices) <= SHALLOW_RANK:
        raise ValueError("PCA fitting requires more than 32 fit-only rows")
    sampled = all_rows[indices].to(device=device, dtype=torch.float32)
    means, vectors = [], []
    torch.manual_seed(seed)
    for layer in sampled.unbind(dim=1):
        mean = layer.mean(0)
        _, _, directions = torch.pca_lowrank(layer - mean, q=min(48, len(indices)), center=False, niter=3)
        directions = directions[:, :SHALLOW_RANK].contiguous()
        pivot = directions.abs().argmax(dim=0, keepdim=True)
        signs = directions.gather(0, pivot).sign()
        means.append(mean.cpu())
        vectors.append((directions * signs).cpu())
    identities = torch.cat([torch.stack((torch.full_like(obs.positions, row.id), obs.positions), dim=1)
                            for row, obs in parts], dim=0)[indices]
    return {"mean": torch.stack(means), "encoder": torch.stack(vectors), "fit_row_ids": identities}


def encode_layers(layers, mean, encoder):
    """Project raw ordered post-block observations with the stored serving formula."""
    return torch.einsum("nld,ldr->nlr", layers.float() - mean, encoder)


def row_flags(obs, prompt_length, eos, anchors=()):
    root = prompt_length - 1
    generated = obs.positions.ge(root)
    terminal = torch.isin(obs.winners, torch.tensor(eos))
    edges = torch.zeros_like(terminal)
    edges[:-1] = generated[:-1] & ~terminal[:-1] & obs.winners[:-1].eq(obs.tokens[1:])
    prefix = torch.zeros_like(edges)
    root_index = int((obs.positions < root).sum())
    prefix[root_index] = True
    prefix[root_index + 1:] = edges[root_index:-1].cumprod(dim=0).bool()
    offsets = obs.positions - root
    anchor = torch.where(torch.isin(offsets, torch.tensor(anchors, dtype=torch.long)), offsets, -1)
    return edges, prefix, terminal, anchor


def count_windows(edges, prefix, positions, root):
    counts = {"controlled": {}, "greedy": {}, "prompt_rooted_greedy": {}}
    for horizon in range(1, 9):
        if len(edges) > horizon:
            starts = positions[:-horizon].ge(root)
            local = edges[:-1].unfold(0, horizon, 1).all(dim=1) & starts
            counts["controlled"][horizon] = int(starts.sum())
            counts["greedy"][horizon] = int(local.sum())
            counts["prompt_rooted_greedy"][horizon] = int((local & prefix[:-horizon]).sum())
        else:
            for counts_for_type in counts.values():
                counts_for_type[horizon] = 0
    return counts


class Dataset:
    def __init__(self, projection, device, eos, anchors=(), raw_rows=0):
        self.eos = eos
        self.anchors = anchors
        self.records = {}
        self.columns = {key: [] for key in ("z", "layers", "token", "winner", "trajectory", "position", "prompt",
                                            "edge_greedy", "greedy_prefix", "eos_winner", "anchor")}
        self.mean = projection["mean"].to(device)
        self.encoder = projection["encoder"].to(device)
        self.windows = {name: Counter() for name in ("controlled", "greedy", "prompt_rooted_greedy")}
        self.domains = Counter()
        self.anchor_counts = Counter()
        self.label_audit = Counter()
        self.raw_left = raw_rows
        self.raw = []

    def add(self, row, obs):
        if row.id in self.records or not obs.positions.diff().eq(1).all() or int(obs.positions[-1]) < row.prompt_length - 1:
            raise ValueError(f"Invalid or duplicate trajectory {row.id}")
        if torch.isin(obs.tokens[obs.positions >= row.prompt_length], torch.tensor(self.eos)).any():
            raise ValueError(f"Trajectory {row.id} contains a consumed generation EOS")
        edges, prefix, terminal, anchor = row_flags(obs, row.prompt_length, self.eos, self.anchors)
        if row.source == "target_greedy" and not prefix[obs.positions >= row.prompt_length - 1].all():
            raise ValueError(f"Trajectory {row.id} deviates from actual greedy continuation")
        offsets = anchor[anchor >= 0].tolist()
        self.records[row.id] = {"prompt_id": row.prompt_id, "document_id": row.document_id, "domain": row.domain,
                                "source": row.source, "prompt_length": row.prompt_length, "offsets": offsets,
                                "verified_greedy_length": int(prefix.sum()) - 1,
                                "prompt_token_sha256": token_hash(row.tokens[:row.prompt_length])}
        self.domains[row.domain] += 1
        self.anchor_counts.update(offsets)
        counts = count_windows(edges, prefix, obs.positions, row.prompt_length - 1)
        for name, values in counts.items():
            self.windows[name].update(values)
        if row.archived_winners is not None:
            archive = obs.positions.ge(row.prompt_length - 1)
            labels = obs.winners[archive]
            self.label_audit.update(rows=len(labels), matching=int(labels.eq(row.archived_winners[:len(labels)]).sum()))
        if self.raw_left:
            indices = torch.tensor(sorted({0, (len(obs.positions) - 1) // 2, len(obs.positions) - 1}))[:self.raw_left]
            self.raw.append({"trajectory": torch.full_like(indices, row.id), "position": obs.positions[indices],
                             "layers": obs.layers[indices], "final": obs.final[indices]})
            self.raw_left -= len(indices)
        values = (obs.z, encode_layers(obs.layers.to(self.mean.device), self.mean, self.encoder).cpu(),
                  obs.tokens, obs.winners, torch.full_like(obs.positions, row.id), obs.positions,
                  obs.positions.lt(row.prompt_length), edges, prefix, terminal, anchor)
        for key, value in zip(self.columns, values):
            self.columns[key].append(value)

    def export(self):
        return {**{key: torch.cat(value) for key, value in self.columns.items()}, "records": self.records}

    def export_raw(self):
        return {key: torch.cat([part[key] for part in self.raw]) for key in self.raw[0]} if self.raw else {}

    def summary(self):
        return {"rows": sum(map(len, self.columns["token"])), "prompts": len(self.records),
                "domains": dict(self.domains), "anchor_counts": dict(self.anchor_counts),
                "windows": {name: dict(counts) for name, counts in self.windows.items()},
                "archived_winner_parity": dict(self.label_audit)}


def save_output(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(data, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@torch.inference_mode()
def collect(args):
    from src.rom import ROMSpec
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import __version__ as transformers_version

    started = perf_counter()
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = json.loads((args.model / "config.json").read_text())
    if (config["model_type"], config["num_hidden_layers"], config["hidden_size"]) != ("qwen3", 36, 4096):
        raise ValueError("Expected the frozen Qwen3-8B target with 36 decoder blocks and width 4096")
    layer_indices = [8, 17]
    stop = json.loads((args.model / "generation_config.json").read_text())["eos_token_id"]
    eos = [stop] if isinstance(stop, int) else stop
    groups, hashes, pad = archive_groups(args.replay_plan, args.archive_root, args.model, tokenizer, eos,
                                         args.train_trajectories, args.seed, args.include_controlled)
    dev, hashes["development_panel"] = development_panel(args.dev_panel, tokenizer, args.dev_limit)
    train = [row for group in groups for row, _ in group][:args.train_trajectories]
    supplements = []
    if args.train_generate_trajectories:
        pool, pool_hashes, pool_pad = archive_groups(
            args.replay_plan, args.archive_root, args.model, tokenizer, eos,
            4800, args.seed + 1, include_controlled=True,
        )
        if pool_pad != pad:
            raise ValueError("The supplemental prompt pool uses a different tokenizer")
        hashes.update(pool_hashes)
        used_ids = {x.prompt_id for x in (*train, *dev)}
        used_documents = {x.document_id for x in (*train, *dev)}
        used_text = {normalized_hash(x.prompt_text) for x in (*train, *dev)}
        for candidate, _ in (entry for group in pool for entry in group):
            text_key = normalized_hash(candidate.prompt_text)
            if (candidate.prompt_id in used_ids or candidate.document_id in used_documents
                    or text_key in used_text):
                continue
            supplements.append(candidate)
            used_ids.add(candidate.prompt_id)
            used_documents.add(candidate.document_id)
            used_text.add(text_key)
            if len(supplements) == args.train_generate_trajectories:
                break
        if len(supplements) != args.train_generate_trajectories:
            raise ValueError(f"Requested {args.train_generate_trajectories} additional independent fit documents, "
                             f"found {len(supplements)}")
    ensure_disjoint(train + supplements, dev)
    hashes["rom"] = checked_file(args.rom, args.rom_sha256)
    print(f"Selected {len(train)} archive train trajectories, {len(supplements)} train generation prompts, "
          f"and {len(dev)} disjoint dev prompts", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True,
                                               attn_implementation="sdpa").to(device).eval()
    model.requires_grad_(False)
    rom = ROMSpec.load(args.rom, device=device, dtype=torch.float32)
    if rom.rank != 128 or rom.hidden_size != 4096 or rom.requires_middle:
        raise ValueError("Expected the original final-only 128-D serving POD coordinates")
    capture = Capture(model, rom, layer_indices)
    raw_parts = []
    seen_rows = seen_prompts = 0
    fit = None
    try:
        for index, group in enumerate(groups):
            keep = min(len(group), args.train_trajectories - seen_prompts)
            parts = list(replay(capture, group, keep, args.history, pad, device))
            seen_prompts += keep
            if fit is None:
                raw_parts.extend(parts)
                seen_rows += sum(len(obs.positions) for _, obs in parts)
                if seen_rows < args.pca_rows and index + 1 < len(groups):
                    continue
                projection = fit_projection(raw_parts, args.pca_rows, args.seed, device)
                projection["layer_indices"] = layer_indices
                fit = Dataset(projection, device, eos, raw_rows=args.raw_audit_rows)
                parts = raw_parts
                print(f"Fitted two rank-32 projections on {len(projection['fit_row_ids'])} fit-only rows", flush=True)
            for row, obs in parts:
                fit.add(row, obs)
            if parts is raw_parts:
                raw_parts.clear()
            if index % 4 == 0 or index + 1 == len(groups):
                print(f"Archived train replay {seen_prompts}/{len(train)} prompts", flush=True)
        for start in range(0, len(supplements), args.batch_size):
            batch = [replace(row, source="target_greedy", archived_winners=None)
                     for row in supplements[start:start + args.batch_size]]
            for row, obs in generate(capture, batch, args.history, pad, eos, args.train_generate_tokens, device):
                fit.add(row, obs)
            print(f"Target greedy train {min(start + args.batch_size, len(supplements))}/{len(supplements)} prompts", flush=True)
        print(json.dumps(fit.summary(), sort_keys=True), flush=True)
        observed_windows = fit.windows["prompt_rooted_greedy"][4]
        if observed_windows < args.min_greedy_windows:
            raise ValueError(f"Only {observed_windows} prompt-rooted greedy K=4 windows; required {args.min_greedy_windows}")
        evaluate = Dataset(projection, device, eos, ANCHORS)
        for start in range(0, len(dev), args.batch_size):
            for row, obs in generate(capture, dev[start:start + args.batch_size], args.history, pad, eos,
                                     args.eval_new_tokens, device):
                evaluate.add(row, obs)
            print(f"Target greedy dev {min(start + args.batch_size, len(dev))}/{len(dev)} prompts", flush=True)
    finally:
        capture.close()
    metadata = {"schema_version": 1, "source_sha256": hashes, "seed": args.seed, "history": args.history,
                "target": str(args.model), "torch": str(torch.__version__), "transformers": transformers_version,
                "device": torch.cuda.get_device_name(device), "target_dtype": "bfloat16", "attention": "sdpa",
                "archive_batch_size": ARCHIVE_BATCH, "eval_batch_size": args.batch_size,
                "eval_max_new_tokens": args.eval_new_tokens, "train_max_new_tokens": args.train_generate_tokens,
                "elapsed_seconds": perf_counter() - started,
                "dev_protocol": "target BF16 cached argmax, original prompt format, stop before consuming generated EOS",
                "train": fit.summary(), "dev": evaluate.summary(), "collector_sha256": digest(Path(__file__)),
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)}
    data = {"train": fit.export(), "dev": evaluate.export(), "projection": projection, "raw_audit": fit.export_raw(),
            "eos_token_ids": eos, "metadata": metadata}
    save_output(args.out, data)
    receipt = {**metadata, "data_sha256": digest(args.out),
               "selected": {split: data[split]["records"] for split in ("train", "dev")}}
    args.out.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, sort_keys=True), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "rom", "replay-plan", "archive-root", "dev-panel", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--rom-sha256", default=FROZEN_ROM_SHA256)
    parser.add_argument("--train-trajectories", default=768, type=int)
    parser.add_argument("--dev-limit", default=64, type=int)
    parser.add_argument("--pca-rows", default=8192, type=int)
    parser.add_argument("--raw-audit-rows", default=32, type=int)
    parser.add_argument("--history", default=32, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--eval-new-tokens", default=40, type=int)
    parser.add_argument("--train-generate-trajectories", default=0, type=int)
    parser.add_argument("--train-generate-tokens", default=80, type=int)
    parser.add_argument("--min-greedy-windows", default=0, type=int)
    parser.add_argument("--include-controlled", action="store_true")
    parser.add_argument("--seed", default=28091, type=int)
    args = parser.parse_args()
    if (min(args.train_trajectories, args.dev_limit, args.history, args.batch_size,
            args.eval_new_tokens, args.train_generate_tokens) < 1 or args.pca_rows <= SHALLOW_RANK
            or min(args.min_greedy_windows, args.train_generate_trajectories, args.raw_audit_rows) < 0):
        parser.error("Use positive collection sizes and at least 33 fit-only PCA rows")
    if args.out.suffix != ".pt" or args.out.exists() or args.out.with_suffix(".json").exists():
        parser.error("Choose a new output ending in .pt")
    return args


if __name__ == "__main__":
    collect(parse_args())

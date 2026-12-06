"""Run capped Token Recycling and the full-width Qwen drafter with the shared verifier."""

import argparse
import json
import random
import sys
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks import paired_rom as p, upgrade_horizon as horizon
from benchmarks.final_dense_control import make_net
from benchmarks.upgrade_external_dense import EMBED, HIDDEN, OUT, WIDTH, read
from src.beam import BeamWork
from src.target_graph import TargetGraphArena
from src.tensor_beam import _place_primary_chain_first


MODEL_KEYS = ("q8", "l8", "q14")
CAP, DEPTH, TOP = 28, 6, 3
VERIFIER_DIR = OUT / "verifier"
# Keep ranks 0–2 of the published 2.2.2 tree through depth three and its
# rank-zero path through depth six. The shape is fixed before evaluation.
RECYCLING_PATHS = (
    (0,), (1,), (2,),
    (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2),
    (0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (0, 1, 2),
    (0, 2, 0), (0, 2, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (2, 0, 0),
    (0,) * 4, (0,) * 5, (0,) * 6,
)


class TokenRecycling:
    """Deterministic last-occurrence updates of a three-successor vocabulary table."""

    query_budget = CAP
    recycles = True
    needs_state = False

    def __init__(self, vocab):
        self.table = np.full((vocab, TOP), -1, dtype=np.int32)
        if self.table.nbytes >= 2 * 1024 ** 2 or len(RECYCLING_PATHS) != CAP - 1:
            raise ValueError("Unexpected recycling candidate budget or adjacency storage")
        self.updates = 0

    def reset(self):
        self.table.fill(-1)
        self.updates = 0

    def propose(self, plans, _state, remaining):
        for plan, left in zip(plans, remaining):
            if left <= 1:
                continue
            physical_nodes = {(): 0}
            for path in RECYCLING_PATHS:
                parent = physical_nodes.get(path[:-1])
                if parent is None or len(path) >= left:
                    continue
                token = int(self.table[plan.tokens[parent], path[-1]])
                if token < 0:
                    continue
                physical_nodes[path] = len(plan.tokens)
                plan.tokens.append(token)
                plan.parents.append(parent)
            _place_primary_chain_first(plan)
        return BeamWork([0] * len(plans), [0] * len(plans))

    def observe_prefill(self, tokens, logits):
        observed = torch.cat((tokens[:, None], logits.topk(TOP, dim=-1).indices), dim=1)
        for row in observed.to(torch.int32).cpu().numpy():
            self.table[row[0]] = row[1:]
            self.updates += 1

    def observe(self, plans, logits):
        top = logits.topk(TOP, dim=-1).indices
        exact = logits.argmax(dim=-1, keepdim=True)
        packet = torch.cat((exact, top), dim=-1).to(torch.int32).cpu().numpy()
        for plan, candidates in zip(plans, packet):
            for token, successors in zip(plan.tokens, candidates):
                self.table[token] = successors[1:]
                self.updates += 1
        return packet[..., 0].tolist()


class DenseTree:
    """Top-eight score beam with full-width state and a 27-candidate prefix-closed cap."""

    query_budget = CAP
    recycles = False
    needs_state = True
    beam = 8

    def __init__(self, model, path):
        device = model.model.embed_tokens.weight.device
        data = read(path)
        self.net = make_net(HIDDEN, EMBED, WIDTH).to(device).eval()
        self.net.load_state_dict(data["net"])
        for key in ("head", "bias", "shortlist", "center", "scale", "embedding_scale"):
            setattr(self, key, data[key].to(device))
        self.reference_embedding = model.model.embed_tokens.weight[:, :EMBED]
        self.device = device

    def _advance(self, state, tokens):
        embedding = self.reference_embedding[tokens].float() / self.embedding_scale
        return state + self.net(torch.cat((state, embedding), dim=1))

    def _tree(self, exact_state, anchors, widths):
        batch = exact_state.shape[0]
        state = self._advance((exact_state.float() - self.center) / self.scale, anchors)
        row = torch.arange(batch, device=state.device)[:, None]
        scores = state.new_zeros((batch, 1)).masked_fill(widths[:, None].eq(0), -torch.inf)
        parents = anchors.new_zeros((batch, 1))
        offset = 1
        tokens, links, path_scores, work = [], [], [], []
        for step in range(1, DEPTH + 1):
            work.append(scores.isfinite().sum(1))
            logits = F.linear(state.bfloat16(), self.head, self.bias).float().unflatten(0, (batch, -1))
            top, choices = logits.topk(self.beam, dim=-1)
            logp = (top - logits.logsumexp(-1, keepdim=True)).clamp_max(0)
            candidates = (scores[..., None] + logp).flatten(1)
            token = self.shortlist[choices].flatten(1)
            tokens.append(token)
            links.append(parents.repeat_interleave(self.beam, dim=1))
            path_scores.append(candidates)
            if step < DEPTH:
                scores, selection = candidates.topk(self.beam, dim=1)
                scores = scores.masked_fill(widths[:, None].le(step), -torch.inf)
                sources = (row * parents.size(1) + selection // self.beam).flatten()
                state = self._advance(state[sources], token.gather(1, selection).flatten())
                parents = offset + selection
            offset += token.size(1)

        all_scores = torch.cat(path_scores, dim=1)
        selected = all_scores.argsort(dim=1, stable=True, descending=True)[:, :CAP - 1]
        active = all_scores.gather(1, selected).isfinite()
        packed = torch.stack((selected + 1, torch.cat(tokens, 1).gather(1, selected),
                              torch.cat(links, 1).gather(1, selected), active.long()), dim=1)
        return torch.cat((packed.flatten(1), sum(work)[:, None]), dim=1)

    def capture(self, batch):
        torch.cuda.synchronize(self.device)
        begin = perf_counter()
        self.static_state = torch.zeros((batch, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self.anchors = torch.zeros(batch, dtype=torch.long, device=self.device)
        self.widths = torch.full_like(self.anchors, DEPTH)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._tree(self.static_state, self.anchors, self.widths)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.result = self._tree(self.static_state, self.anchors, self.widths)
        torch.cuda.synchronize(self.device)
        return perf_counter() - begin

    def propose(self, plans, state, remaining):
        self.static_state.copy_(state)
        self.anchors.copy_(state.new_tensor([plan.tokens[0] if plan.tokens else 0 for plan in plans], dtype=torch.long))
        self.widths.copy_(state.new_tensor([min(DEPTH, max(0, left - 1)) for left in remaining], dtype=torch.long))
        self.graph.replay()
        actual = []
        limit = CAP - 1
        for packed, plan in zip(self.result.tolist(), plans):
            physical = {0: 0}
            for node, word, parent, active in zip(packed[:limit], packed[limit:2 * limit],
                                                  packed[2 * limit:3 * limit], packed[3 * limit:4 * limit]):
                if active:
                    physical[node] = len(plan.tokens)
                    plan.tokens.append(word)
                    plan.parents.append(physical[parent])
            if plan.tokens:
                _place_primary_chain_first(plan)
            actual.append(packed[-1])
        scheduled = len(plans) * (1 + (DEPTH - 1) * self.beam)
        return BeamWork(actual, actual, DEPTH, DEPTH, scheduled, scheduled)


def pair_order(key, names, task, local_index, batch):
    orders = list(permutations(names))
    block, index = divmod(local_index, len(orders))
    seed = 45619 + 1000 * MODEL_KEYS.index(key) + 10 * batch
    if len(names) == 3 and block == (horizon.PER_TASK // batch) // len(orders):
        labels = list(names)
        random.Random(seed).shuffle(labels)
        rotate = (2 * task + index) % len(names)
        return (*labels[rotate:], *labels[:rotate])
    seed += 100 * task + block
    random.Random(seed).shuffle(orders)
    return orders[index]


def external_measure(model, decode, batch, pad, budget, graph, draft):
    ids, mask = batch
    before_updates = getattr(draft, "updates", 0)
    torch.cuda.synchronize(ids.device)
    torch.cuda.reset_peak_memory_stats(ids.device)
    base_allocated = torch.cuda.memory_allocated(ids.device)
    start = perf_counter()
    tokens, stats = decode(model, ids, mask, budget, pad_token_id=pad, target_graph=graph, draft_provider=draft)
    torch.cuda.synchronize(ids.device)
    elapsed = perf_counter() - start
    if tokens.shape != (len(ids), budget):
        raise ValueError("External decoder must deliver the fixed output budget")
    p.check_token_counts(stats, len(ids), tokens.numel())
    if stats["max_verify_queries_per_row"] > CAP:
        raise ValueError("External decoder exceeded the target query cap")
    return dict(seconds=elapsed, tokens=tokens.tolist(), peak_cuda_bytes=torch.cuda.max_memory_allocated(ids.device),
                base_cuda_bytes=base_allocated, updates=getattr(draft, "updates", 0) - before_updates, **stats)


def hf_measure(model, batch, config, graph):
    device = batch[0].device
    torch.cuda.reset_peak_memory_stats(device)
    base_allocated = torch.cuda.memory_allocated(device)
    result = horizon.measure_hf(model, batch, config, graph)
    return {**result, "base_cuda_bytes": base_allocated, "peak_cuda_bytes": torch.cuda.max_memory_allocated(device)}


def check_source(stage1):
    original = p.file_digest(Path("src/verify.py"))
    if stage1["verifier_sha256"] != original:
        raise ValueError("Stage 2 base verifier differs from the frozen Stage 1 verifier")
    if any(p.file_digest(path) != value for path, value in stage1["source_sha256"].items()):
        raise ValueError("Stage 1 runtime source has changed")
    module, digest = p.source_module("verify", VERIFIER_DIR)
    settings = stage1["rom"]
    if "stacked_kv_source_sha256" in settings:
        raise ValueError("No stacked-cache graph was configured for this paired external run")
    if "packed_stage_source_sha256" in settings:
        from src.packed_stage import stage_packed
        if p.file_digest("src/packed_stage.py") != settings["packed_stage_source_sha256"]:
            raise ValueError("The packed-stage verifier source changed")
        module._stage = stage_packed
    return module.decode, original, digest


@torch.inference_mode()
def run(key, smoke, recycling_only=False):
    rows, cohort = horizon.load_cohort()
    stage1_path = horizon.OUT / f"{key}.json"
    stage1 = json.loads(stage1_path.read_text())
    if (not (stage1["complete"] or smoke) or stage1["cohort"] != cohort or
            json.loads(horizon.COHORT_PATH.read_text()) != cohort):
        raise ValueError("A complete Stage 1 timing on the same frozen cohort is required")
    decode, base_sha, overlay_sha = check_source(stage1)
    dest = OUT / f"{key}{'-smoke' if smoke else '-recycling' if recycling_only else ''}.json"
    if dest.exists():
        raise FileExistsError(f"Preserve the existing paired result at {dest}")
    checkpoint = OUT / "dense_4096.pt"
    enable_dense = key == "q8" and not recycling_only
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    if any(p.file_digest(Path(stage1["model"]) / filename) != checksum
           for filename, checksum in stage1["model_config_sha256"].items()):
        raise ValueError("The model file manifest changed since Stage 1")
    model, tokenizer = p.load_model(stage1["model"], stage1["dtype"], device, stage1["attention_backend"])
    pad = p.pad_id_for(tokenizer, p.stop_ids(model, tokenizer))
    budget = 12 if smoke else horizon.BUDGET
    config = horizon.make_generation_config(model, pad, budget)
    ids = [p.group_prompts(tokenizer, [row], pad)[0][0].tolist() for row in rows]
    if max(map(len, ids)) + budget + CAP > horizon.CAPACITY:
        raise ValueError("The frozen cohort exceeds the shared cache capacity")
    tokens_sha256 = [p.sha256(json.dumps(tokens).encode("utf-8")) for tokens in ids]
    if tokens_sha256 != [item["token_ids_sha256"] for item in stage1["prompts"]]:
        raise ValueError("External and Stage 1 prompt token IDs differ")
    recycling = TokenRecycling(model.config.vocab_size)
    dense = DenseTree(model, checkpoint) if enable_dense else None
    methods = ("hf_graph", "recycling", "dense") if enable_dense else ("hf_graph", "recycling")
    data = dict(complete=False, key=key, cohort=cohort, model=stage1["model"], budget=budget,
                capacity=horizon.CAPACITY, dtype=stage1["dtype"], attention_backend=stage1["attention_backend"],
                environment=stage1["environment"], stage1_reference=str(stage1_path),
                stage1_sha256=p.file_digest(stage1_path), base_verifier_sha256=base_sha,
                overlay_verifier_sha256=overlay_sha, harness_sha256=p.file_digest(__file__),
                verification_graph_widths=[w for w in horizon.ROM_WIDTHS if w <= CAP],
                recycling={"k": TOP, "query_cap": CAP, "maximum_draft_depth": DEPTH,
                           "tree_paths": RECYCLING_PATHS, "adjacency_bytes": recycling.table.nbytes,
                           "topology_bytes": sys.getsizeof(RECYCLING_PATHS) + sum(map(sys.getsizeof, RECYCLING_PATHS)),
                           "paper": "https://aclanthology.org/2025.acl-long.338/",
                           "source_template": "https://github.com/Luowaterbi/TokenRecycling/blob/master/model/recycling/tree_template_.py",
                           "scope": "Empty at the first measured group of each batch-size sweep; retained across groups. Every real target query updates the last occurrence. Shared across lanes at B=4.",
                           "fit_seconds": 0, "calibration_seconds": 0},
                dense_checkpoint_sha256=p.file_digest(checkpoint) if enable_dense else None,
                smoke=smoke, methods=methods, capture={}, warmup={}, pairs=[])
    for batch in (4, 1):
        widths = data["verification_graph_widths"]
        hf_graph = TargetGraphArena(model, batch, horizon.CAPACITY, [1])
        verifier_graph = TargetGraphArena(model, batch, horizon.CAPACITY, widths)
        before_capture = torch.cuda.memory_allocated(device)
        dense_capture = dense.capture(batch) if enable_dense else None
        data["capture"][str(batch)] = dict(hf_seconds=hf_graph.capture_seconds,
                                           verifier_seconds=verifier_graph.capture_seconds,
                                           dense_proposer_seconds=dense_capture,
                                           dense_proposer_allocated_bytes=(torch.cuda.memory_allocated(device)
                                               - before_capture if enable_dense else 0))

        arms = {
            "hf_graph": lambda group: hf_measure(model, group, config, hf_graph),
            "recycling": lambda group: external_measure(model, decode, group, pad, budget, verifier_graph, recycling),
        }
        if enable_dense:
            arms["dense"] = lambda group: external_measure(model, decode, group, pad, budget, verifier_graph, dense)
        warmups = []
        for start in (0, horizon.PER_TASK):
            group = tuple(t.to(device) for t in p.padded(ids[start:start + batch], pad))
            warmup = {arm: call(group) for arm, call in arms.items()}
            warmups.append({"ids": [r["id"] for r in rows[start:start + batch]],
                            "seconds": {arm: result["seconds"] for arm, result in warmup.items()}})
            if any(a[0] != b[0] for arm in arms if arm != "hf_graph"
                   for a, b in zip(warmup[arm]["tokens"], warmup["hf_graph"]["tokens"])):
                raise ValueError("An external arm changed the shared prefill token")
        recycling.reset()
        data["warmup"][str(batch)] = warmups
        p.save_json(dest, data)

        starts = (0, horizon.PER_TASK) if smoke else range(0, len(rows), batch)
        for start in starts:
            subset = rows[start:start + batch]
            task, local_index = divmod(start, horizon.PER_TASK)
            order = pair_order(key, methods, task, local_index // batch, batch)
            group = tuple(t.to(device) for t in p.padded(ids[start:start + batch], pad))
            observations = {arm: arms[arm](group) for arm in order}
            data["pairs"].append(dict(batch=batch, group=start // batch, ids=[r["id"] for r in subset],
                                      task=subset[0]["dataset"], order=order, arms=observations))
            p.save_json(dest, data)
            if (start // batch + 1) % 4 == 0 or smoke:
                print(f"{key} B{batch} {start + batch}/{len(rows)}: {order}", flush=True)
        del arms, hf_graph, verifier_graph
        if enable_dense:
            del dense.graph, dense.result, dense.static_state, dense.anchors, dense.widths
        torch.cuda.empty_cache()
    data["complete"] = True
    p.save_json(dest, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_KEYS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--recycling-only", action="store_true")
    args = parser.parse_args()
    run(args.model, args.smoke, args.recycling_only)


if __name__ == "__main__":
    main()

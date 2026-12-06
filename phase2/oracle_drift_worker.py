"""Attach source-labeled raw logit witnesses to actual SGLang target invocations."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from benchmarks import next_sglang_rom as rom
from benchmarks.paired_rom import file_digest
from phase2.oracle_contract import digest
from phase2.oracle_report import require
from phase2.oracle_worker import OracleWorker

PROBE_ARM = "drift-q8"


def snapshot(logits, competitors, path):
    """Preserve the entire target vocabulary with an explicit dtype and top-eight summary."""
    top = logits.topk(8)
    result = dict(native_dtype=str(logits.dtype), winner=int(logits.argmax()), top_ids=top.indices.tolist(),
                  top_scores=top.values.tolist(), candidate_ids=competitors, candidate_scores=logits[competitors].tolist())
    raw = logits.float().cpu().numpy()
    np.save(path, raw, allow_pickle=False)
    require(np.array_equal(np.load(path, allow_pickle=False), raw), "The full target logit readback was altered")
    return result | dict(vector=str(path.name), vector_sha256=file_digest(path), vocab_size=len(raw))


class CohortWorker(OracleWorker):
    def emit(self, record):
        if record["phase"] == "prefill" and record["arm"] == PROBE_ARM:
            self.pending_prefill = record
        else:
            super().emit(record)

    def record_prefill(self, batch, arm):
        result = super().record_prefill(batch, arm)
        if arm != PROBE_ARM:
            return result
        event = self.pending_prefill
        self.pending_prefill = None
        anchors = []
        for row in event["rows"]:
            fixture = self.probes[arm][row["id"]]
            require(row["input_ids"] == fixture["prefix"][:-1], "Restored history differs before its anchor")
            computed = row["anchor"]
            chosen = fixture["prefix"][-1] if fixture["force_anchor"] else computed
            row.update(anchor=chosen, native_prefill_anchor=computed, anchor_fixture=fixture["force_anchor"],
                       prefix_sha256=digest([*row["input_ids"], chosen]))
            anchors.append(chosen)
        if any(row["anchor_fixture"] for row in event["rows"]):
            # This explicit setup supplies an already-recorded input anchor. It
            # changes neither the prefilling KV tokens nor any verifier outcome.
            result.next_token_ids = result.next_token_ids.new_tensor(anchors)
        super().emit(event)
        return result

    def select(self, arm, rows, key):
        if arm != PROBE_ARM or any(row["round"] != 0 for row in rows):
            return super().select(arm, rows, key)
        planned = [self.probes[arm][row["id"]] for row in rows]
        if any(p["prefix"] != r["prefix"] for p, r in zip(planned, rows, strict=True)):
            return None, None, {"kind": "probe_miss", "reason": "native prefill selected a different input anchor"}, None
        proposals = [rom._Proposal(p["tokens"], p["parents"]) for p in planned]
        return proposals, None, {"kind": "probe"}, planned

    @staticmethod
    def witness(logits, offset, probe):
        if "decision_node" not in probe:
            return None
        node = probe["decision_node"]
        path = Path(os.environ["ROM_PHASE2_DRIFT_VECTOR_DIR"]) / f"{probe['id']}_bf16.npy"
        return snapshot(logits[offset + node], probe["candidate_ids"], path) | dict(node=node)


def rom_tree_parents(spec, index, cap):
    first = spec.retrieve_next_token[index].tolist()
    sibling = spec.retrieve_next_sibling[index].tolist()
    parents = [-1] * cap
    for parent, node in enumerate(first):
        while node >= 0:
            require(node > parent and node < cap and parents[node] == -1, "Engine supplied a cyclic verification tree")
            parents[node] = parent
            node = sibling[node]
    return parents


def register_natural(manifest, output, directory, *, native_decode=False):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    fixtures = json.loads(Path(manifest).read_text())
    active = None

    def emit(record):
        with Path(output).open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    def observe_schedule(original, scheduler, batch, *args, **kwargs):
        nonlocal active
        if any(req.rid in fixtures for req in batch.reqs):
            active = batch
            try:
                return original(scheduler, batch, *args, **kwargs)
            finally:
                active = None
        return original(scheduler, batch, *args, **kwargs)

    def observe_prefill(_runner, logits, forward):
        if active is None:
            return
        if forward.forward_mode.is_extend():
            kind="prefill"
        elif native_decode and forward.forward_mode.is_decode():
            kind="native_decode"
        else:
            return
        require(len(active.reqs)==logits.next_token_logits.shape[0],"Raw sample rows differ from active batch")
        for i, req in enumerate(active.reqs):
            fixture = fixtures.get(req.rid)
            if fixture is None:
                continue
            ids = [*req.origin_input_ids, *req.output_ids]
            expected = fixture["decision_prefix"]
            if kind == "native_decode":
                if ids != expected and ids != expected[:-1]:
                    continue
                # The overlap scheduler can forward the next token before the
                # preceding decode result has reached req.output_ids.
                position = int(forward.positions[i])
                if position != len(expected) - 1:
                    continue
                consumed = int(forward.input_ids[i])
                if len(ids) == position:
                    ids.append(consumed)
                else:
                    require(len(ids) == position + 1 and ids[-1] == consumed,
                            "The Native sample row consumed a different final prefix token")
            if ids != expected:
                continue
            prefix = digest(ids)
            cache = active.req_to_token_pool.req_to_token[req.req_pool_idx, :len(ids)].tolist()
            values = snapshot(logits.next_token_logits[i], fixture["candidate_ids"],
                              Path(directory) / f"{fixture['id']}_{kind}_bf16.npy")
            emit(dict(kind=kind, id=fixture["id"], prefix_sha256=prefix, prefix=ids, cache=cache,
                      width=len(active.reqs), verify_query_slots=0, witness=values))

    def observe_verify(result, _target, batch, *args, **kwargs):
        if active is None or not kwargs.get("is_verify"):
            return
        logits = result.logits_output.next_token_logits
        width = len(active.reqs)
        cap = len(batch.input_ids) // width
        require(logits.shape[0] == width * cap, "Actual target verification returned incorrect dimensions")
        spec = batch.spec_info
        for i, req in enumerate(active.reqs):
            fixture = fixtures.get(req.rid)
            if fixture is None:
                continue
            root = [*req.origin_input_ids, *req.output_ids]
            if fixture["decision_prefix"][:len(root)] != root:
                continue
            n = int(batch.seq_lens_cpu[i])
            begin = i * cap
            end = begin + cap
            tokens = batch.input_ids[begin:end].tolist()
            require(len(root) == n + 1 and root[-1] == tokens[0],
                    "The actual target query root differs from the scheduled prefix")
            positions = spec.positions[begin:end].tolist()
            require(positions[0] == n, "The verification anchor traveled at the wrong position")
            linked = hasattr(spec, "retrieve_next_token")
            parents = rom_tree_parents(spec, i, cap) if linked else [-1, *range(cap - 1)]
            paths = [[0]]
            for node in range(1, cap):
                parent = parents[node]
                paths.append([*paths[parent], node] if parent >= 0 and paths[parent] else None)
            for node, path in enumerate(paths):
                if path is None:
                    continue
                ids = [*root, *(tokens[ancestor] for ancestor in path[1:])]
                if ids != fixture["decision_prefix"]:
                    continue
                prefix = digest(ids)
                require(positions[node] == len(ids) - 1, "The verifier decision node is at an incorrect position")
                table = active.req_to_token_pool.req_to_token[req.req_pool_idx, :n + cap].tolist()
                allocated = batch.out_cache_loc[begin:end].tolist()
                require(table[n:] == allocated and len(set(table)) == len(table),
                        "The actual target attention table does not describe the scheduled KV path")
                mask_digest = None
                if spec.custom_mask is not None:
                    start = cap * (sum(batch.seq_lens_cpu[:i].tolist()) + i * cap)
                    row_start = start + node * (n + cap)
                    mask = spec.custom_mask[row_start:row_start + n + cap].cpu().numpy().tobytes()
                    expected_mask = bytes([1]) * n + bytes(j in path for j in range(cap))
                    require(mask == expected_mask, "The actual focused query attended outside its ancestors")
                    mask_digest = hashlib.sha256(mask).hexdigest()
                values = snapshot(logits[begin + node], fixture["candidate_ids"],
                                  Path(directory) / f"{fixture['id']}_verify_bf16.npy")
                emit(dict(kind="verify", id=fixture["id"], prefix_sha256=prefix, prefix=ids, base_prefix=root,
                          cache=table[:n], width=width, graph=bool(result.can_run_cuda_graph), cap=cap, node=node,
                          node_path=path, tokens=tokens, parents=parents, positions=positions,
                          allocated=allocated, mask_sha256=mask_digest, witness=values))

    HookRegistry.register("sglang.srt.managers.scheduler.Scheduler.run_batch", observe_schedule, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.sample", observe_prefill, HookType.BEFORE)
    HookRegistry.register("sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation",
                          observe_verify, HookType.AFTER)


def register():
    manifest = os.environ.get("ROM_PHASE2_DRIFT_NATURAL")
    if manifest:
        register_natural(manifest, os.environ["ROM_PHASE2_DRIFT_NATURAL_EVENTS"],
                         os.environ["ROM_PHASE2_DRIFT_VECTOR_DIR"],
                         native_decode=os.environ.get("ROM_PHASE2_DRIFT_NATIVE_DECODE")=="1")
        return

    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class ExplicitReplayTree(CustomSpecAlgo):
        def is_ngram(self):
            return True

    @SpeculativeAlgorithm.register("ROMDRIFT", validate_server_args=rom.validate, spec_class=ExplicitReplayTree)
    def factory(_args):
        return CohortWorker

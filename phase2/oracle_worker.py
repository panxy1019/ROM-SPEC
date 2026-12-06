"""Diagnostic drafter substitution for the pinned SGLang v1 verifier."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import torch

from benchmarks import next_sglang_rom as rom
from phase2.oracle_contract import digest, request_parts, row_key

ALLOCATOR_CALLS = None
PROBE_ARMS = ("probe-recorded", "probe-tree", "probe-chain")


def observe_alloc(result, _allocator, _count):
    if ALLOCATOR_CALLS is not None:
        ALLOCATOR_CALLS["alloc"].append(result)


def observe_free(original, allocator, slots):
    result = original(allocator, slots)
    if ALLOCATOR_CALLS is not None:
        ALLOCATOR_CALLS["free"].append(slots)
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class VerifiedTree(CustomSpecAlgo):
        def is_ngram(self):
            return True

    @SpeculativeAlgorithm.register("ROMORACLE", validate_server_args=rom.validate, spec_class=VerifiedTree)
    def factory(_args):
        return OracleWorker

    allocator = "sglang.srt.mem_cache.allocator.TokenToKVPoolAllocator"
    HookRegistry.register(f"{allocator}.alloc", observe_alloc, HookType.AFTER)
    HookRegistry.register(f"{allocator}.free", observe_free, HookType.AROUND)


class OracleWorker(rom.ROMNextWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_path = Path(os.environ["ROM_PHASE2_ORACLE_EVENTS"])
        self.packed_commit = os.environ.get("ROM_PHASE2_PACKED_COMMIT") == "1"
        self.fixed = {}
        self.online = {}
        self.online_coordinates = {}
        probe_file = os.environ.get("ROM_PHASE2_ORACLE_PROBES")
        self.probes = json.loads(Path(probe_file).read_text()) if probe_file else {}

    def emit(self, event):
        with self.event_path.open("a") as output:
            output.write(json.dumps(event, separators=(",", ":")) + "\n")

    @staticmethod
    def kv_slots(batch, req, length):
        return batch.req_to_token_pool.req_to_token[req.req_pool_idx, :length].tolist()

    def record_prefill(self, batch, arm):
        started = perf_counter_ns()
        result = super().prefill(batch)
        anchors = result.next_token_ids.tolist()
        rows = []
        for req, n, anchor in zip(batch.reqs, batch.seq_lens_cpu.tolist(), anchors, strict=True):
            tokens = req.origin_input_ids
            cache = self.kv_slots(batch, req, n)
            if n != len(tokens) or req.kv_committed_len != n or req.kv_allocated_len != n:
                raise ValueError("SGLang full prefill has inconsistent logical/cache lengths")
            rows.append(dict(id=request_parts(req.rid)[1], input_ids=tokens,
                             prefix_sha256=digest([*tokens, anchor]), anchor=anchor,
                             pool_slot=req.req_pool_idx, cache=cache))
        allocated = batch.out_cache_loc.tolist()
        if allocated != [slot for row in rows for slot in row["cache"]] or len(set(allocated)) != len(allocated):
            raise ValueError("SGLang full prefill did not establish the expected request-slot mapping")
        self.emit(dict(phase="prefill", arm=arm, cap=self.cap, allocated=allocated, rows=rows,
                       observed_ns=perf_counter_ns() - started))
        return result

    def select(self, arm, rows, key):
        plans = geometry = probe = None
        outcome = {"kind": "live"}
        if arm == "replay":
            staged = self.fixed.get(key)
            if staged is not None:
                plans, geometry = staged
                outcome = {"kind": "resident"}
            else:
                outcome = {"kind": "fixed_miss", "reason": "ordered batch/prefix key absent"}
        elif arm == "online-replay":
            outcomes = []
            for coordinate in key:
                if coordinate in self.online:
                    outcomes.append("hit")
                elif coordinate[:2] in self.online_coordinates:
                    outcomes.append("prefix_mismatch")
                else:
                    outcomes.append("round_absent")
            outcome = {"kind": "online_hit" if all(x == "hit" for x in outcomes) else "online_fallback",
                       "row_match": outcomes}
            if outcome["kind"] == "online_hit":
                plans = [self.online[pos] for pos in key]
        elif arm in PROBE_ARMS and all(row["round"] == 0 for row in rows):
            candidates = [self.probes.get(arm, {}).get(row["id"]) for row in rows]
            if any(c is None or c["prefix_sha256"] != row["prefix_sha256"]
                   for c, row in zip(candidates, rows, strict=True)):
                outcome = {"kind": "probe_miss", "reason": "re-prefilled anchor or prefix differed"}
            else:
                plans = [rom._Proposal(c["tokens"], c["parents"]) for c in candidates]
                probe = candidates
                outcome = {"kind": "probe"}
        return plans, geometry, outcome, probe

    def verify_input(self, geometry):
        if self.packed_commit:
            from phase2.packed_commit import make_verify_input

            return make_verify_input(geometry, self.cap)
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        return NgramVerifyInput(*geometry, self.cap)

    @torch.inference_mode()
    def forward_batch_generation(self, batch):
        from sglang.srt.managers.scheduler import GenerationBatchResult
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
        global ALLOCATOR_CALLS

        arms = {request_parts(req.rid)[0] for req in batch.reqs}
        if arms == {None} or not batch.reqs:
            return super().forward_batch_generation(batch)
        if len(arms) != 1:
            raise ValueError("Requests from different oracle arms entered one scheduler batch")
        arm = arms.pop()
        if batch.forward_mode.is_extend():
            return self.record_prefill(batch, arm)
        if (not batch.forward_mode.is_decode() or not batch.sampling_info.is_all_greedy
                or batch.has_grammar or batch.return_logprob):
            raise ValueError("The oracle requires eager greedy decoding without custom sampling data")

        torch.cuda.current_stream(device=self.device).synchronize()
        start = perf_counter_ns()
        cpu_start = thread_time_ns()
        before = batch.seq_lens_cpu.tolist()
        rows = []
        for req, n in zip(batch.reqs, before, strict=True):
            full_prefix = [*req.origin_input_ids, *req.output_ids]
            if len(full_prefix) != n + 1 or req.kv_committed_len != n or req.kv_allocated_len != n:
                raise ValueError("The logical prefix and final emitted anchor do not match the KV prefix")
            rows.append(dict(id=request_parts(req.rid)[1], round=req.spec_verify_ct,
                             prefix=full_prefix, prefix_sha256=digest(full_prefix),
                             consumed=n, remaining=req.sampling_params.max_new_tokens - len(req.output_ids),
                             pool_slot=req.req_pool_idx))
        key = tuple(row_key(row) for row in rows)
        after_prefix = perf_counter_ns()
        plans, geometry, lookup, probe = self.select(arm, rows, key)
        after_lookup = perf_counter_ns()
        if plans is None:
            plans = self.prepare_tree(batch, before)
        after_draft = perf_counter_ns()
        if geometry is None:
            geometry = rom.tree_geometry(plans, before, self.cap, self.device)
        after_geometry = perf_counter_ns()

        # Preserve the ROMNEXT target path, including target hidden-state capture
        # and encoding for a possible live fallback. Only proposal selection varies.
        verify = self.verify_input(geometry)
        verify.capture_hidden_mode = CaptureHiddenMode.FULL
        batch.spec_info = verify
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        operations = {"alloc": [], "free": []}
        ALLOCATOR_CALLS = operations
        try:
            verify.prepare_for_verify(batch, 1)
            allocated = batch.out_cache_loc
            result = self.target_worker.forward_batch_generation(batch.get_model_worker_batch(), is_verify=True)
            output = result.logits_output
            states = output.hidden_states
            if states is None or states.shape[0] != len(rows) * self.cap:
                raise ValueError("SGLang target did not evaluate the registered physical query shape")
            witness_logits = output.next_token_logits if probe else None
            output.hidden_states = None
            output, committed, count = verify.verify(batch, output, 1)
        finally:
            ALLOCATOR_CALLS = None

        if self.packed_commit:
            if not hasattr(verify, "correct_drafts_per_req_cpu"):
                raise ValueError("An in-scope greedy boundary trial used the upstream commit fallback")
            accepted = verify.correct_drafts_per_req_cpu
            indices = verify.last_accepted_indices
        else:
            accepted = verify.num_correct_drafts.cpu().tolist()
            indices = verify.accept_indices[verify.num_accept_tokens.cumsum(0) - 1]
        counts = [value + 1 for value in accepted]
        after = batch.seq_lens_cpu.tolist()
        self.store_verified(batch.reqs, states[indices], after)
        torch.cuda.current_stream(device=self.device).synchronize()
        elapsed = dict(worker_ns=perf_counter_ns() - start, worker_cpu_ns=thread_time_ns() - cpu_start,
                       prefix_ns=after_prefix - start, lookup_ns=after_lookup - after_prefix,
                       draft_ns=after_draft - after_lookup, geometry_ns=after_geometry - after_draft)
        batch.forward_mode = ForwardMode.DECODE

        if arm == "seed":
            if key in self.fixed:
                raise ValueError("Fixed-work capture repeated a complete round key")
            self.fixed[key] = plans, geometry
        elif arm == "online-record":
            for coordinate, plan in zip(key, plans, strict=True):
                if coordinate in self.online:
                    raise ValueError("Online capture repeated a request/round/prefix key")
                self.online[coordinate] = plan
                self.online_coordinates[coordinate[:2]] = coordinate[2]

        self.record_round(batch, arm, rows, plans, verify, lookup, elapsed, result, allocated,
                          operations, counts, after, committed, probe, witness_logits)
        return GenerationBatchResult(logits_output=output, next_token_ids=committed,
                                     num_correct_drafts=count, num_correct_drafts_per_req_cpu=accepted,
                                     can_run_cuda_graph=result.can_run_cuda_graph,
                                     accept_lens=verify.num_accept_tokens)

    @staticmethod
    def witness(logits, offset, probe):
        path = probe["ideal_path"]
        if not path:
            return None
        future = probe["serial_future"][:len(path)]
        path_logits = logits[offset + logits.new_tensor(path, dtype=torch.long)]
        winners = path_logits.argmax(dim=-1).tolist()
        values, ids = path_logits.topk(2, dim=-1)
        selected = path_logits.gather(1, logits.new_tensor(future, dtype=torch.long)[:, None])
        return dict(dtype=str(logits.dtype), nodes=path, serial=future, winners=winners,
                    top_ids=ids.tolist(), top_scores=values.tolist(),
                    serial_scores=selected.flatten().tolist())

    def record_round(self, batch, arm, rows, plans, verify, lookup, elapsed, result, allocated,
                     operations, counts, after, committed, probe, logits):
        allocated = allocated.tolist()
        kept = batch.out_cache_loc.tolist()
        selected = verify.accept_indices.tolist()
        released = [slot for slots in operations["free"] for slot in slots.tolist()]
        if [t.tolist() for t in operations["alloc"]] != [allocated]:
            raise ValueError("The real SGLang allocator returned a different set of verification slots")
        if kept != [allocated[i] for i in selected] or len(set(allocated)) != len(allocated):
            raise ValueError("The physical KV slots do not agree with the verifier's selected path")
        if set(kept) & set(released) or sorted(kept + released) != sorted(allocated):
            raise ValueError("The actual allocator did not release exactly the rejected queries")

        cap = self.cap
        tokens = verify.draft_token.view(-1, cap).tolist()
        positions = verify.positions.view(-1, cap).tolist()
        first = verify.retrieve_next_token.tolist()
        sibling = verify.retrieve_next_sibling.tolist()
        retrieve = verify.retrieve_index.tolist()
        mask = verify.custom_mask.cpu().numpy().tobytes()
        committed_tokens = committed.tolist()
        offset = mask_offset = 0
        for b, (req, row, plan, n, ct) in enumerate(zip(batch.reqs, rows, plans, after, counts, strict=True)):
            query_offset = b * cap
            path = [i - query_offset for i in selected[offset:offset + ct]]
            emitted = req.output_ids[-ct:]
            cache = self.kv_slots(batch, req, n)
            mask_end = mask_offset + cap * (row["consumed"] + cap)
            layout = dict(tokens=tokens[b], positions=positions[b], first=first[b], sibling=sibling[b],
                          retrieve=retrieve[b], mask_sha256=hashlib.sha256(mask[mask_offset:mask_end]).hexdigest())
            if (cache[row["consumed"]:] != kept[offset:offset + ct]
                    or req.kv_committed_len != n or req.kv_allocated_len != n
                    or emitted != committed_tokens[offset:offset + ct]):
                raise ValueError("The real request-slot table or output disagrees with the verified path")
            row.update(tokens=plan.tokens, parents=plan.parents, layout=layout, nodes=path,
                       committed=emitted, cache=cache, cache_len=n, finished=req.finished(),
                       after_prefix_sha256=digest([*row["prefix"], *emitted]))
            if probe:
                row["serial_future"] = probe[b]["serial_future"]
                row["ideal_path"] = probe[b]["ideal_path"]
                row["witness"] = self.witness(logits, query_offset, probe[b])
            offset += ct
            mask_offset = mask_end
        if offset != len(kept) or mask_offset != len(mask):
            raise ValueError("The verifier's retained slots or mask have inconsistent lengths")
        cache_slots = [slot for row in rows for slot in row["cache"]]
        if len(set(cache_slots)) != len(cache_slots) or set(cache_slots).intersection(released):
            raise ValueError("Active request caches overlap or still refer to evicted slots")
        self.emit(dict(phase="decode", arm=arm, cap=cap, rows=rows, lookup=lookup, timings_ns=elapsed,
                       graph=bool(result.can_run_cuda_graph), packed_commit=self.packed_commit,
                       allocated=allocated, kept=kept, released=released))

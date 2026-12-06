"""Instrument the real server only in separately registered timeline runs."""

import functools
import json
import os
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import torch


class Timeline:
    def __init__(self, path):
        self.path = path
        self.active = None
        self.selected = None
        self.last_end_ns = None

    def timed(self, original, label):
        @functools.wraps(original)
        def call(*args, **kwargs):
            row = self.active
            if row is None:
                return original(*args, **kwargs)
            start = perf_counter_ns()
            with torch.profiler.record_function("phase2::" + label):
                result = original(*args, **kwargs)
            record = row["cpu_stages"].setdefault(label, [0, 0])
            record[0] += perf_counter_ns() - start
            record[1] += 1
            return result
        return call

    def select(self, original):
        @functools.wraps(original)
        def call(scheduler, *args, **kwargs):
            start = perf_counter_ns()
            with torch.profiler.record_function("phase2::schedule"):
                batch = original(scheduler, *args, **kwargs)
            self.selected = (id(batch), perf_counter_ns() - start) if batch else None
            return batch
        return call

    def start(self, original):
        @functools.wraps(original)
        def call(scheduler, batch, *args, **kwargs):
            if not any(req.rid.startswith("p2-trace-") for req in batch.reqs):
                return original(scheduler, batch, *args, **kwargs)
            if self.active is not None:
                raise ValueError("Phase II stage ledger requires non-overlap for iteration ownership")
            start_ns = perf_counter_ns()
            row = dict(
                iteration=scheduler.forward_ct + 1, mode=batch.forward_mode.name,
                active=[req.rid for req in batch.reqs], active_rows=len(batch.reqs),
                ctx=batch.seq_lens_cpu.tolist() if batch.seq_lens_cpu is not None else None,
                output_before=[len(req.output_ids) for req in batch.reqs],
                prefill_tokens=getattr(batch, "extend_num_tokens", None) if batch.forward_mode.is_extend() else 0,
                waiting_requests=len(scheduler.waiting_queue),
                batch_pick_ns=self.selected[1] if self.selected and self.selected[0] == id(batch) else None,
                run_start_ns=start_ns, outside_previous_result_ns=(
                    start_ns-self.last_end_ns if self.last_end_ns is not None else None),
                cpu_stages={}, target_calls=[], live_query_rows=None,
            )
            self.active = row
            self.target_worker = scheduler.tp_worker
            # Start/stop of Kineto can occur inside Scheduler.run_batch. Mark
            # the worker spans independently, so boundary rounds are usable.
            result = original(scheduler, batch, *args, **kwargs)
            row["run_ns"] = perf_counter_ns() - start_ns
            row["engine_accepted_drafts"] = getattr(result, "num_correct_drafts", None)
            return result
        return call

    def finish(self, original):
        @functools.wraps(original)
        def call(scheduler, batch, result, *args, **kwargs):
            row = self.active
            if row is None:
                return original(scheduler, batch, result, *args, **kwargs)
            start = perf_counter_ns()
            with torch.profiler.record_function("phase2::result"):
                output = original(scheduler, batch, result, *args, **kwargs)
            self.last_end_ns = perf_counter_ns()
            row["result_ns"] = self.last_end_ns - start
            row["output_delta"] = [
                len(req.output_ids) - n for req, n in zip(batch.reqs, row.pop("output_before"), strict=True)
            ]
            row["finished"] = [req.finished() for req in batch.reqs]
            row["peak_allocator_bytes"] = torch.cuda.max_memory_allocated()
            self.active = None
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            return output
        return call

    def target_forward(self, original):
        @functools.wraps(original)
        def call(worker, model_worker_batch=None, *args, **kwargs):
            row = self.active
            if row is None or worker is not self.target_worker:
                return original(worker, model_worker_batch, *args, **kwargs)
            batch = model_worker_batch
            tokens = int(batch.input_ids.numel()) if batch is not None else None
            start = perf_counter_ns()
            with torch.profiler.record_function("phase2::target"):
                result = original(worker, batch, *args, **kwargs)
            graph = bool(result.can_run_cuda_graph)
            bucket = int(worker.model_runner.graph_runner.bs) if graph else None
            allocated = tokens
            if graph and tokens is not None:
                allocated = tokens * bucket // row["active_rows"]
            row["target_calls"].append(dict(input_rows=tokens, executed_rows=allocated, graph=graph,
                                            graph_bucket=bucket, host_ns=perf_counter_ns()-start))
            return result
        return call

    def plans(self, original):
        @functools.wraps(original)
        def call(*args, **kwargs):
            plans = original(*args, **kwargs)
            if self.active is not None:
                self.active["live_query_rows"] = sum(len(plan.tokens) for plan in plans)
            return plans
        return call


def register():
    from benchmarks import next_sglang_rom as rom
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_info import DFlashVerifyInput
    from sglang.srt.speculative.dflash_worker import DFlashWorker
    from sglang.srt.speculative.eagle_worker import EAGLEWorker
    from sglang.srt.speculative.ngram_info import NgramVerifyInput
    from src import tensor_beam
    from src.rom import ROMSpec

    ledger = Timeline(Path(os.environ["ROM_PHASE2_ROUND_LEDGER"]))

    def wrap(owner, name, label):
        setattr(owner, name, ledger.timed(getattr(owner, name), label))

    Scheduler.get_next_batch_to_run = ledger.select(Scheduler.get_next_batch_to_run)
    Scheduler.run_batch = ledger.start(Scheduler.run_batch)
    Scheduler.process_batch_result = ledger.finish(Scheduler.process_batch_result)
    TpModelWorker.forward_batch_generation = ledger.target_forward(TpModelWorker.forward_batch_generation)
    rom.ROMNextWorker.prepare_tree = ledger.plans(rom.ROMNextWorker.prepare_tree)

    for owner, method, stage in (
        (rom.ROMNextWorker, "prepare_tree", "rom.propose"),
        (rom, "tree_geometry", "rom.layout"),
        (rom.ROMNextWorker, "store_verified", "rom.encode_verified"),
        (ROMSpec, "_advance", "rom.transition"),
        (NgramVerifyInput, "prepare_for_verify", "rom.prepare_verify"),
        (NgramVerifyInput, "_greedy_verify", "rom.argmax_and_tree"),
        (NgramVerifyInput, "_free_cache", "rom.kv_commit"),
        (NgramVerifyInput, "verify", "rom.verify_and_commit"),
        (EAGLEWorker, "draft", "eagle.propose"),
        (EAGLEWorker, "draft_forward", "eagle.forward"),
        (EAGLEWorker, "verify", "eagle.verify"),
        (EAGLEWorker, "forward_draft_extend_after_decode", "eagle.refresh"),
        (DFlashWorker, "_prepare_for_speculative_decoding", "dflash.propose"),
        (DFlashWorker, "_greedy_sample_from_vocab_parallel_head", "dflash.head"),
        (DFlashWorker, "_append_target_hidden_to_draft_kv", "dflash.feature_to_kv"),
        (DFlashVerifyInput, "verify", "dflash.verify_and_commit"),
        (LogitsProcessor, "_get_hidden_states_to_store", "features"),
        (LogitsProcessor, "_compute_lm_head", "lm_head"),
        (TritonAttnBackend, "forward_extend", "attention.extend"),
        (TritonAttnBackend, "forward_decode", "attention.decode"),
        (ModelRunner, "sample", "sample"),
        (TokenToKVPoolAllocator, "alloc", "allocator.alloc"),
        (TokenToKVPoolAllocator, "free", "allocator.free"),
    ):
        wrap(owner, method, stage)

    # Scope the eager shortlist marker to the project's own beam head.
    functional = tensor_beam.F
    tensor_beam.F = SimpleNamespace(linear=ledger.timed(functional.linear, "rom.shortlist"), pad=functional.pad)

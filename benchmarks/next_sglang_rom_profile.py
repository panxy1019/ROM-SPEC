"""Instrument selected fixed-cap decode iterations outside the timed serving study."""
import json
import os
from functools import wraps
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch


STAGES = ("propose", "geometry", "allocate_and_prepare", "target", "verify_and_commit", "encode_verified")


def register():
    from benchmarks import next_sglang_rom as adapter
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative.ngram_info import NgramVerifyInput

    output = Path(os.environ["ROM_NEXT_SERVING_PROFILE"])
    active = None

    def timed(original, label):
        @wraps(original)
        def run(*args, **kwargs):
            if active is None:
                return original(*args, **kwargs)
            torch.cuda.synchronize()
            start = perf_counter_ns()
            result = original(*args, **kwargs)
            torch.cuda.synchronize()
            active["milliseconds"][label] = (perf_counter_ns() - start) / 1e6
            return result
        return run

    worker = adapter.ROMNextWorker
    worker.prepare_tree = timed(worker.prepare_tree, "propose")
    adapter.tree_geometry = timed(adapter.tree_geometry, "geometry")
    NgramVerifyInput.prepare_for_verify = timed(NgramVerifyInput.prepare_for_verify, "allocate_and_prepare")
    TpModelWorker.forward_batch_generation = timed(TpModelWorker.forward_batch_generation, "target")
    NgramVerifyInput.verify = timed(NgramVerifyInput.verify, "verify_and_commit")
    worker.store_verified = timed(worker.store_verified, "encode_verified")
    original = worker.forward_batch_generation

    @wraps(original)
    def run_iteration(self, batch):
        nonlocal active
        if not batch.forward_mode.is_decode() or not any(r.rid.startswith("smoke-") for r in batch.reqs):
            return original(self, batch)
        active = dict(requests=[r.rid for r in batch.reqs], width=len(batch.reqs),
                      query_slots=self.cap * len(batch.reqs), milliseconds={})
        torch.cuda.synchronize()
        start = perf_counter_ns()
        try:
            result = original(self, batch)
            torch.cuda.synchronize()
            active["total_ms"] = (perf_counter_ns() - start) / 1e6
            active["graph"] = bool(result.can_run_cuda_graph)
            processed_width = self.model_runner.graph_runner.bs if active["graph"] else active["width"]
            if processed_width < active["width"]:
                raise ValueError("Recorded target graph bucket is narrower than live request occupancy")
            active["processed_width"] = processed_width
            active["target_query_rows"] = processed_width * self.cap
            with output.open("a") as stream:
                stream.write(json.dumps(active, separators=(",", ":")) + "\n")
            return result
        finally:
            active = None

    worker.forward_batch_generation = run_iteration


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) < 10 or any(set(row["milliseconds"]) != set(STAGES) for row in rows):
        raise ValueError("The synchronized ROM profile must contain every stage in each measured decode")
    cells = []
    for low, high in ((1, 1), (2, 4), (5, 16)):
        shape = [row for row in rows if low <= row["width"] <= high]
        if not shape:
            continue
        times = lambda stage: float(np.median([row["milliseconds"][stage] for row in shape]))
        cells.append(dict(min_width=low, max_width=high, passes=len(shape),
                          stage_median_ms={k: times(k) for k in STAGES},
                          total_median_ms=float(np.median([r["total_ms"] for r in shape])),
                          graph_passes=sum(r["graph"] for r in shape),
                          allocator_query_slots=sum(r["query_slots"] for r in shape),
                          target_query_rows=sum(r["target_query_rows"] for r in shape)))
    return dict(cells=cells, passes=len(rows),
                graph_passes=sum(r["graph"] for r in rows),
                scope="separate six-request diagnostic; synchronizes each stage and excludes cold startup")

"""Bounded diagnostic on the actual Phase II Q6 and Phase III contextual workers."""

from __future__ import annotations

import argparse
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

import torch


PREFIX = "p3-profile-"
REQUIRED = frozenset(("tree_layout", "prepare_target_kv", "target_forward", "packed_verify_commit", "final_pod"))
CONTEXT = frozenset(("context_read_encode", "selected_projection_history_commit"))
SCOPE = {
    "rom_cache_read": "Gather the request-scoped verified K/V for the current active slots.",
    "context_read_encode": "Load verified tape and encode fixed c once per draft round.",
    "draft_graph": "Static feed copies and real CUDA graph replay of transition, projected head, top-k and beam scoring.",
    "tree_layout": "Actual resident Triton order, cap and ancestry layout.",
    "prepare_target_kv": "Existing verification input allocation and KV staging.",
    "target_forward": "Actual eager BF16 target verification, including the selected-layer capture when enabled.",
    "packed_verify_commit": "Existing packed greedy match, metadata transfer and accepted KV commit.",
    "final_pod": "Original verified final-state projection and anchor write.",
    "selected_projection_history_commit": "Gather the accepted hidden rows, project selected layers and update verified history.",
}


class Round:
    def __init__(self, stream):
        self.stream = stream
        self.stages = {}
        self.draft_bucket = None
        self.cold_draft_capture = False
        self.packed_commit_observed = False

    def event(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event


def install(worker, output: Path, max_rounds: int):
    """Attach to the configured worker after existing plugins installed the real backend."""
    from phase2 import device_geometry, packed_commit
    from phase2.proposer import DrafterGraphs
    from phase3.context_runtime import ContextRuntime
    from phase4.latent_kv import CommittedRing
    from phase4.serving_runtime import Replay, Runtime
    from src import tensor_beam

    worker_type = type(worker)
    if getattr(worker_type, "_phase3_profile_installed", False):
        return
    runtime = getattr(worker,"v3_runtime",None)
    if (
        (runtime is None and (worker.cap != 6 or worker.settings.depth != 4 or worker.settings.width != 2))
        or not worker.packed_commit or worker.trace_path
        or os.environ.get("ROM_PHASE2_DEVICE_GEOMETRY") != "1"
        or not isinstance(tensor_beam._roll, DrafterGraphs)
    ):
        raise ValueError("Phase III profiling expects the selected Q6, resident layout, packed commit and draft CUDA graph")

    active = ContextVar("phase3_profile_round", default=None)
    observed = 0

    def timed(original, name, after=None):
        @wraps(original)
        def timed_call(*args, **kwargs):
            frame = active.get()
            if frame is None:
                return original(*args, **kwargs)
            start = frame.event()
            cpu_begin = perf_counter_ns()
            result = original(*args, **kwargs)
            cpu_ms = (perf_counter_ns() - cpu_begin) / 1e6
            end = frame.event()
            frame.stages.setdefault(name, []).append((start, end, cpu_ms))
            if after is not None:
                after(frame, args)
            return result

        return timed_call

    graphs = tensor_beam._roll
    timed_graph = timed(graphs, "draft_graph")

    @wraps(graphs)
    def graph_call(*args, **kwargs):
        frame = active.get()
        if frame is None:
            return graphs(*args, **kwargs)
        saved_captures = len(graphs.cache)
        old_replays = graphs.replays.copy()
        result = timed_graph(*args, **kwargs)
        frame.cold_draft_capture = len(graphs.cache) != saved_captures
        replayed = [key[1] for key, count in graphs.replays.items() if count > old_replays.get(key, 0)]
        if len(replayed) == 1:
            frame.draft_bucket = replayed[0]
        return result

    def packed_observed(frame, args):
        frame.packed_commit_observed = hasattr(args[0], "last_accepted_indices")

    tensor_beam._roll = graph_call
    if runtime is not None:
        replay = Replay.__call__
        measure_replay=timed(replay,"draft_graph")

        @wraps(replay)
        def track_replay(graphs,z,*args,**kwargs):
            frame=active.get()
            if frame is None:
                return replay(graphs,z,*args,**kwargs)
            saved=len(graphs.cache)
            output=measure_replay(graphs,z,*args,**kwargs)
            frame.cold_draft_capture=len(graphs.cache)!=saved
            frame.draft_bucket=next(i for i in (1,2,4,8,16) if len(z)<=i)
            return output

        Replay.__call__ = track_replay
        if runtime.ring is not None:
            CommittedRing.read=timed(CommittedRing.read,"rom_cache_read")
            Runtime.commit=timed(Runtime.commit,"selected_projection_history_commit")
    device_geometry.geometry = timed(device_geometry.geometry, "tree_layout")
    packed_type = packed_commit.input_type()
    packed_type.prepare_for_verify = timed(packed_type.prepare_for_verify, "prepare_target_kv")
    packed_type.verify = timed(packed_type.verify, "packed_verify_commit", packed_observed)
    target_type = type(worker.target_worker)
    target_type.forward_batch_generation = timed(target_type.forward_batch_generation, "target_forward")
    worker_type.store_verified = timed(worker_type.store_verified, "final_pod")
    ContextRuntime.proposal_context = timed(ContextRuntime.proposal_context, "context_read_encode")
    ContextRuntime.commit = timed(ContextRuntime.commit, "selected_projection_history_commit")
    original = worker_type.forward_batch_generation

    @wraps(original)
    def forward(self, batch):
        nonlocal observed
        if observed >= max_rounds or not batch.forward_mode.is_decode() or not 1 <= len(batch.reqs) <= 16:
            return original(self, batch)
        requests = [req.rid for req in batch.reqs]
        if not all(isinstance(rid, str) and rid.startswith(PREFIX) for rid in requests):
            return original(self, batch)
        observed += 1
        frame = Round(torch.cuda.current_stream(self.device))
        token = active.set(frame)
        try:
            first = frame.event()
            cpu_begin = perf_counter_ns()
            result = original(self, batch)
            cpu_end = perf_counter_ns()
            last = frame.event()
        finally:
            active.reset(token)

        # One post-round event wait, outside timed host call. No waits at stage boundaries.
        last.synchronize()
        drained = perf_counter_ns()
        phases = {
            name: {"host_ms": sum(host for _, _, host in spans),
                   "stream_ms": sum(begin.elapsed_time(end) for begin, end, _ in spans),
                   "calls": len(spans)}
            for name, spans in frame.stages.items()
        }
        host = (cpu_end - cpu_begin) / 1e6
        stream = first.elapsed_time(last)
        row = {
            "round": observed, "arm": runtime.arm if runtime is not None else (
                self.context_runtime.model.arm if self.context_runtime is not None else "A0"),
            "request_ids": requests, "active": len(requests), "query_rows": self.cap * len(requests),
            "draft_bucket": frame.draft_bucket, "cold_draft_capture": frame.cold_draft_capture,
            "packed_commit_observed": frame.packed_commit_observed, "target_graph": bool(result.can_run_cuda_graph),
            "accepted_draft": int(result.num_correct_drafts), "host_call_ms": host, "stream_round_ms": stream,
            "host_residual_ms": host - sum(phase["host_ms"] for phase in phases.values()),
            "stream_residual_ms": stream - sum(phase["stream_ms"] for phase in phases.values()),
            "instrumented_host_until_drain_ms": (drained - cpu_begin) / 1e6, "phases": phases,
        }
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        return result

    worker_type.forward_batch_generation = forward
    worker_type._phase3_profile_installed = True


def register():
    raw_path = os.environ.get("ROM_PHASE3_PROFILE_OUTPUT")
    if not raw_path:
        return
    from benchmarks.next_sglang_rom import ROMNextWorker

    output = Path(raw_path)
    cap = int(os.environ.get("ROM_PHASE3_PROFILE_MAX_ROUNDS", "80"))
    if not 1 <= cap <= 128:
        raise ValueError("Profiling is limited to at most 128 decode rounds per server")
    original = ROMNextWorker.__init__

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        install(self, output, cap)

    ROMNextWorker.__init__ = initialize


def summarize(rows: list[dict], widths: list[int], expected_arm: str, *, v3=None) -> dict:
    if not rows or any(row["arm"] != expected_arm for row in rows):
        raise ValueError(f"Expected measured {expected_arm} rounds")
    for row in rows:
        phases = row["phases"]
        expected = set(REQUIRED)
        if v3 is not None:
            if v3["architecture"]["kind"]!="base":
                expected.update(("rom_cache_read","selected_projection_history_commit"))
                if "draft_graph" not in phases:
                    expected.discard("rom_cache_read")
        elif expected_arm != "A0":
            expected.update(CONTEXT if "draft_graph" in phases else ("selected_projection_history_commit",))
        if "draft_graph" in phases:
            expected.add("draft_graph")
        if set(phases) != expected or any(value["calls"] != 1 for value in phases.values()):
            raise ValueError(f"Unexpected round stage coverage on round {row['round']}: {sorted(phases)}")
        if (not row["packed_commit_observed"] or row["target_graph"]
                or row["query_rows"] != (v3["physical_width"] if v3 else 6) * row["active"]
                or ("draft_graph" in phases and row["draft_bucket"] is None)
                or min(row["host_residual_ms"], row["stream_residual_ms"]) < -0.05):
            raise ValueError(f"The optimized path or disjoint timing did not hold on round {row['round']}")

    cells = {}
    for width in widths:
        # Censor width changes after a B4 lane completes and report their counts below.
        family = [row for row in rows if all(rid.startswith(f"{PREFIX}b{width}-") for rid in row["request_ids"])]
        steady = [row for row in family if row["active"] == width and row["draft_bucket"] == width
                  and not row["cold_draft_capture"]]
        if len(steady) < 3:
            raise ValueError(f"Too few steady drafting rounds at actual B{width}: {len(steady)}")
        phases = steady[0]["phases"]
        cells[f"B{width}"] = {
            "steady_rounds": len(steady), "all_group_rounds": len(family),
            "cold_draft_captures": sum(row["cold_draft_capture"] for row in family),
            "accepted_draft_per_active_request": sum(row["accepted_draft"] for row in steady) / (width * len(steady)),
            "host_round_median_ms": median(row["host_call_ms"] for row in steady),
            "stream_round_median_ms": median(row["stream_round_ms"] for row in steady),
            "host_residual_median_ms": median(row["host_residual_ms"] for row in steady),
            "stream_residual_median_ms": median(row["stream_residual_ms"] for row in steady),
            "phases": {
                phase: {clock: median(row["phases"][phase][clock] for row in steady)
                        for clock in ("host_ms", "stream_ms")}
                for phase in phases
            },
        }
    return {"arm": expected_arm, "cells": cells, "stage_scopes": {**SCOPE}, "clock_contract": {
        "host_ms": "Host elapsed includes Python dispatch and synchronization already done by the worker.",
        "stream_ms": "Same-stream CUDA-event elapsed includes queue gaps and waits. Target capture lives inside target forward.",
        "aggregation": "Disjoint stages on each clock; host and stream overlap. Residuals are per round before aggregation.",
        "overhead": "Diagnostic samples add event recording and one post-round wait. Use regular serving runs for throughput.",
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="B3 checkpoint; omit for frozen Q6")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--widths", nargs="+", type=int, choices=(1, 4, 16), default=[1, 4])
    parser.add_argument("--new-tokens", type=int, choices=range(16, 49), default=32, metavar="[16-48]")
    parser.add_argument("--overlay", type=Path)
    from phase4.deployment import add_flags, configure, finish_audit

    add_flags(parser)
    args = parser.parse_args()
    if args.v3_checkpoint and args.checkpoint:
        parser.error("Load only one of the two experimental adapters")

    from benchmarks import next_sglang_smoke as engine
    from benchmarks.paired_rom import file_digest, save_json
    from phase2.oracle_driver import completion
    from phase3.serving_deployment import configured

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "rounds.jsonl"
    if any((out / file).exists() for file in (ledger.name, "server.log", "profile_summary.json")):
        raise FileExistsError(f"Profiling requires a new run directory: {out}")
    port = engine.port_number()
    argv, env, deployment = configured("rom", port, out, checkpoint=args.checkpoint, overlay=args.overlay)
    configure(argv,env,deployment,args,out)
    if "--disable-cuda-graph" not in argv or "--disable-overlap-schedule" not in argv:
        raise ValueError("Profile the exact selected eager target and v1 Q6 scheduling contract")
    if any(env.get(key) != "1" for key in ("ROM_PHASE2_DRAFT_GRAPH", "ROM_PHASE2_DEVICE_GEOMETRY", "ROM_PHASE2_PACKED_COMMIT")):
        raise ValueError("The selected deployment is missing the Q6 optimizations")
    env["ROM_PHASE2_PLUGINS"] += ",rom_phase3_profile"
    env["ROM_PHASE3_PROFILE_OUTPUT"] = str(ledger)
    env["ROM_PHASE3_PROFILE_MAX_ROUNDS"] = "96"

    def cases(width, tag, count):
        return [dict(id=f"{tag}b{width}-{i}", input_ids=row["input_ids"], output_length=count)
                for i, row in enumerate(prompts[:width])]

    widths = sorted(set(args.widths))
    prompts = json.loads(engine.INPUTS.read_text(encoding="utf-8"))["prompts"]
    protocol = dict(deployment=deployment, argv=argv, input_sha256=file_digest(engine.INPUTS),
                    widths=widths, new_tokens=args.new_tokens, request_prefix=PREFIX)
    save_json(out / "profile_protocol.json", protocol)
    with (out / "server.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            protocol["ready_s"] = engine.wait_ready(proc, port, 480)
            for width in (1, 2, 4, 8, 16):
                completion(port, cases(width, "p3-warm-", 12))
            sample = {f"B{width}": completion(port, cases(width, PREFIX, args.new_tokens)) for width in widths}
            save_json(out / "served.json", sample)
        finally:
            engine.stop_server(proc)
            finish_audit(env,out)

    raw = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    v3=deployment.get("v3")
    summary = summarize(raw,widths,expected_arm=v3["arm"] if v3 else ("B3" if args.checkpoint else "A0"),v3=v3)
    save_json(out / "profile_summary.json", {**summary, "protocol": protocol, "raw_sha256": file_digest(ledger)})
    print(json.dumps(summary["cells"], indent=2), flush=True)


if __name__ == "__main__":
    main()

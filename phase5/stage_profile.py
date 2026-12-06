"""Bounded live stage attribution kept separate from deployment throughput."""

from collections import Counter, defaultdict
from functools import wraps
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase3.serving_profile import Round


KEYS = ("target", "draft_prepare", "draft_model", "draft_head", "target_kv_setup",
        "verify_commit", "draft_cache_build", "draft_cache_commit", "draft_seed", "scheduler_other")
MAX_ROUNDS = 2048


def configure(argv, env, out):
    if "--disable-overlap-schedule" not in argv:
        argv.append("--disable-overlap-schedule")
    env["ROM_PHASE2_PLUGINS"] = ",".join(filter(None, (env.get("ROM_PHASE2_PLUGINS"), "rom_p5_stage_profile")))
    env["ROM_P5_STAGE_PROFILE"] = str(out / "stage_rounds.jsonl")


class Frame(Round):
    def __init__(self, mode):
        super().__init__(torch.cuda.current_stream())
        self.mode = mode
        self.spans = []
        self.parent = None
        self.target_calls = []

    def time(self, label, fn, *args, **kwargs):
        index = len(self.spans)
        parent = self.parent
        first = self.event()
        begin = perf_counter_ns()
        self.spans.append(None)
        self.parent = index
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed = (perf_counter_ns() - begin) / 1e6
            self.spans[index] = (label, parent, first, self.event(), elapsed)
            self.parent = parent

    def breakdown(self):
        self.spans[0][3].synchronize()
        measures = [dict(stream_ms=start.elapsed_time(end), host_ms=cpu)
                    for _, _, start, end, cpu in self.spans]
        children = defaultdict(list)
        for index, (_, parent, *_rest) in enumerate(self.spans):
            if parent is not None:
                children[parent].append(index)
        result = defaultdict(lambda: dict(stream_ms=0., host_ms=0., calls=0))
        for i, (label, *_rest) in enumerate(self.spans):
            row = result[label]
            row["calls"] += 1
            for clock in ("stream_ms", "host_ms"):
                row[clock] += measures[i][clock] - sum(measures[c][clock] for c in children[i])
        return dict(result)


class Recorder:
    def __init__(self, path):
        self.path = path
        self.active = None
        self.rounds = 0
        self.worker = None

    def wrap(self, owner, name, label, observe=None):
        original = getattr(owner, name)

        @wraps(original)
        def call(*args, **kwargs):
            frame = self.active
            if frame is None:
                return original(*args, **kwargs)
            stage = label(frame) if callable(label) else label
            result = frame.time(stage, original, *args, **kwargs)
            if observe is not None:
                observe(frame, result, args, kwargs)
            return result

        setattr(owner, name, call)

    def attach(self, scheduler):
        from benchmarks.next_sglang_rom import ROMNextWorker
        from phase2 import packed_commit
        from sglang.srt.speculative import dflash_worker
        from sglang.srt.speculative.eagle_worker import EAGLEWorker

        if scheduler.enable_overlap:
            raise ValueError("The stage clock uses the non-overlapped scheduler")
        target = scheduler.tp_worker
        worker = scheduler.model_worker
        self.worker = worker

        def target_rows(frame, result, args, kwargs):
            batch = args[0] if args else kwargs["model_worker_batch"]
            ran_graph = bool(result.can_run_cuda_graph)
            graph_runner = getattr(target.model_runner, "graph_runner", None)
            bucket = getattr(graph_runner, "bs", None) if ran_graph else None
            frame.target_calls.append(dict(rows=batch.input_ids.numel(), graph=ran_graph, graph_bucket=bucket))

        self.wrap(target, "forward_batch_generation", "target", target_rows)
        cache = lambda frame: "draft_cache_build" if frame.mode == "prefill" else "draft_cache_commit"
        if worker is target:
            return
        if isinstance(worker, ROMNextWorker):
            self.wrap(worker, "prepare_tree", "draft_prepare")
            self.wrap(worker, "store_verified", "draft_seed")
            self.wrap(packed_commit.input_type(), "prepare_for_verify", "target_kv_setup")
            self.wrap(packed_commit.input_type(), "verify", "verify_commit")
            runtime = worker.v3_runtime or worker.context_runtime
            if runtime is not None:
                self.wrap(runtime, "prefill", "draft_cache_build")
                self.wrap(runtime, "commit", "draft_cache_commit")
        elif isinstance(worker, dflash_worker.DFlashWorker):
            self.wrap(worker, "_prepare_for_speculative_decoding", "draft_prepare")
            self.wrap(worker.draft_model_runner, "forward", "draft_model")
            self.wrap(worker, "_sample_draft_block", "draft_head")
            self.wrap(worker, "_append_target_hidden_to_draft_kv", cache)
            self.wrap(dflash_worker.DFlashVerifyInput, "prepare_for_verify", "target_kv_setup")
            self.wrap(dflash_worker.DFlashVerifyInput, "verify", "verify_commit")
        elif isinstance(worker, EAGLEWorker):
            self.wrap(worker, "draft", "draft_prepare")
            self.wrap(worker, "draft_forward", "draft_model")
            self.wrap(worker, "verify", "verify_commit")
            self.wrap(worker, "forward_draft_extend", "draft_cache_build")
            self.wrap(worker, "forward_draft_extend_after_decode", "draft_cache_commit")
        else:
            raise ValueError(f"No stage timing contract for {type(worker).__name__}")

    def wrap_scheduler(self, original):
        @wraps(original)
        def call(scheduler, batch, *args, **kwargs):
            ids = [req.rid for req in batch.reqs]
            if not ids or not all(isinstance(req, str) and req.startswith("p3-h") and "-warm" not in req for req in ids):
                return original(scheduler, batch, *args, **kwargs)
            if self.worker is None:
                self.attach(scheduler)
            if self.active is not None or self.rounds >= MAX_ROUNDS:
                raise ValueError("Unexpected overlap or profile round count")
            mode = "prefill" if batch.forward_mode.is_extend() else "decode"
            frame = self.active = Frame(mode)
            try:
                result = frame.time("scheduler_other", original, scheduler, batch, *args, **kwargs)
            finally:
                self.active = None
            self.rounds += 1
            row = dict(mode=mode, request_ids=ids, stages=frame.breakdown(), target=frame.target_calls,
                       accepted_draft=int(getattr(result, "num_correct_drafts", 0) or 0),
                       worker=type(self.worker).__name__)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            return result

        return call


def register():
    raw = os.environ.get("ROM_P5_STAGE_PROFILE")
    if not raw:
        return
    from sglang.srt.managers.scheduler import Scheduler

    recorder = Recorder(Path(raw))
    Scheduler.run_batch = recorder.wrap_scheduler(Scheduler.run_batch)


def total(rows, clock):
    numbers = dict.fromkeys(KEYS, 0.)
    for row in rows:
        for name, measure in row["stages"].items():
            numbers[name] += measure[clock]
    return numbers


def summarize(rows, cases):
    links = {}
    groups = {}
    for i, case in enumerate(cases):
        ids = [row["meta_info"]["id"] for row in case["rows"]]
        if set(ids) & links.keys():
            raise ValueError("A profiled request occurs in more than one group")
        links.update(dict.fromkeys(ids, i))
        groups[i] = dict(width=case["width"], context=case.get("controlled_context"),
                         horizon=case["horizon"], prefill=[], decode=[])
    for row in rows:
        belongs = {links.get(rid) for rid in row["request_ids"]}
        if None in belongs or len(belongs) != 1 or len(row["target"]) != 1:
            raise ValueError("A stage record did not match one expected request group and target call")
        groups[belongs.pop()][row["mode"]].append(row)

    cases_by_panel = defaultdict(list)
    for item in groups.values():
        prefill, decode = item["prefill"], item["decode"]
        width = item["width"]
        if not prefill or not decode or any("target" not in row["stages"] for row in (*prefill, *decode)):
            raise ValueError("A request group's prefill or decode stage was not observed")
        steady = [row for row in decode if len(row["request_ids"]) == width]
        physical = Counter(row["target"][0]["rows"] for row in steady)
        for metric in ("stream_ms", "host_ms"):
            item[f"prefill_total_{metric}"] = total(prefill, metric)
            item[f"decode_mean_{metric}"] = ({key: val / len(steady) for key, val in total(steady, metric).items()}
                                              if steady else None)
            item[f"all_decode_mean_{metric}"] = {key: val / len(decode) for key, val in total(decode, metric).items()}
        item["prefill_rounds"] = len(prefill)
        item["observed_prefill_rows"] = sum(row["target"][0]["rows"] for row in prefill)
        item["decode_active_batches"] = dict(Counter(len(row["request_ids"]) for row in decode))
        item["decode_steady_rounds"] = len(steady)
        item["decode_tail_rounds"] = len(decode) - len(steady)
        item["decode_target_graph_rounds"] = sum(row["target"][0]["graph"] for row in steady)
        item["target_rows_histogram"] = dict(physical)
        item["accepted_per_slot"] = (sum(row["accepted_draft"] for row in steady) / (len(steady) * width)
                                     if steady else None)
        del item["prefill"], item["decode"]
        cases_by_panel[(item["context"], width, item["horizon"])].append(item)

    cells = []
    for (context, width, horizon), measured in cases_by_panel.items():
        result = dict(input_tokens=context, batch=width, output_tokens=horizon, independent_groups=len(measured),
                      full_width_decode_groups=sum(group["decode_steady_rounds"] > 0 for group in measured),
                      measured_groups=measured)
        for metric in ("prefill_total_stream_ms", "prefill_total_host_ms", "decode_mean_stream_ms",
                       "decode_mean_host_ms", "all_decode_mean_stream_ms", "all_decode_mean_host_ms"):
            providers = [group[metric] for group in measured if group[metric] is not None]
            result[metric] = {key: median(row[key] for row in providers) for key in KEYS} if providers else None
        cells.append(result)
    return cells


def finalize(out, protocol, cases):
    path = out / "stage_rounds.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    cells = summarize(rows, cases)
    save_json(out / "stage_profile.json",
              dict(protocol=protocol, cells=cells, raw_sha256=file_digest(path),
                   scope="Instrumented scheduler calls. Exclusive host and same-stream CUDA-event times are "
                         "measured independently and may overlap each other. CUDA Graph work stays inside its "
                         "invoking span. Prefill totals sum actual rounds per request group. Decode statistics "
                         "use rounds at the full active width and report the censored tail. A post-round "
                         "synchronization sits outside all measured spans."))
    print("Profiled", len(rows), "live scheduler calls across", len(cells), "context and batch cells", flush=True)

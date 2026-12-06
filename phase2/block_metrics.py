"""Free-draft development scores and separate A40 timing and profiling passes."""

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from time import perf_counter

import numpy as np
import torch

from benchmarks.next_output_metric import resampling
from phase2.block_model import CONTROLS


def encode(initial, basis, dtype):
    return ((initial.float() - basis.center) @ basis.encoder).to(dtype)


@torch.inference_mode()
def evaluate(model, basis, panels, head):
    result = {}
    for offset, panel in panels.items():
        initial = encode(panel.initial, basis, model.embedding.dtype)
        target = panel.targets[:, :model.horizon]
        draft = model(initial, panel.anchor)
        hits = draft.tokens.eq(target)
        prefix = hits.int().cumprod(dim=1)
        exact = encode(panel.exact[:, :model.horizon], basis, model.embedding.dtype)
        if not model.learned_readout:
            oracle = model.score(exact, phase=nullcontext).tokens.eq(target)
        else:
            oracle = None
        rows = [
            dict(problem=problem, domain=domain, target=gold, proposal=guess,
                 prefix=int(survived), shortlist_covered=covered)
            for problem, domain, gold, guess, survived, covered in zip(
                panel.problems, panel.domains, target.tolist(), draft.tokens.tolist(),
                prefix.sum(dim=1).tolist(),
                torch.isin(target, model.shortlist).tolist() if head == "shortlist" else
                [[True] * model.horizon for _ in panel.problems], strict=True,
            )
        ]
        result[str(offset)] = dict(
            prompts=len(rows),
            proposals=model.horizon,
            known_anchors_per_round=1,
            verifier_query_slots_per_round_if_integrated=1 + model.horizon,
            mean_free_prefix=float(prefix.sum(dim=1).float().mean()),
            accuracy_by_horizon=hits.float().mean(dim=0).tolist(),
            prefix_survival=prefix.float().mean(dim=0).tolist(),
            shortlist_coverage_by_horizon=np.mean([row["shortlist_covered"] for row in rows], axis=0).tolist(),
            ideal_coordinate_accuracy_by_horizon=None if oracle is None else oracle.float().mean(dim=0).tolist(),
            archived_fp32_vs_bf16_disagreements_by_horizon=(
                panel.fp32_readout_targets[:, :model.horizon].ne(target).sum(dim=0).tolist()
            ),
            rows=rows,
        )
    return result


class PhaseEvents:
    def __init__(self):
        self.segments = []

    @contextmanager
    def measure(self, name):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.segments.append((name, start, end))

    def elapsed_us(self):
        groups = Counter()
        for name, start, end in self.segments:
            groups[name] += 1000 * start.elapsed_time(end)
        return dict(groups)


def cuda_launches(operate, inputs):
    launches = Counter()
    device_kernels = Counter()
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            for args in inputs:
                operate(*args)
            torch.cuda.synchronize()
        for event in profile.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                if not event.name.startswith(("[memory]", "Memcpy", "Memset")):
                    device_kernels[event.name] += 1
            elif event.name.startswith(("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch")):
                launches[event.name] += 1
    except (RuntimeError, AssertionError) as exc:
        return dict(status="unavailable", reason=str(exc), cuda_kernel_activities_per_round=None,
                    cuda_launch_api_calls_per_round=None)
    if not device_kernels:
        return dict(status="unavailable", reason="CUPTI recorded no CUDA kernel activities",
                    cuda_kernel_activities_per_round=None, cuda_launch_api_calls_per_round=None)
    return dict(
        status="measured",
        rounds=len(inputs),
        cuda_kernel_activities_per_round=sum(device_kernels.values()) / len(inputs),
        cuda_launch_api_calls_per_round=sum(launches.values()) / len(inputs) if launches else None,
        kernels=dict(device_kernels),
        launch_api_events=dict(launches),
    )


@torch.inference_mode()
def timing(model, basis, panel, batches, rounds, repeats=5, profile_launches=True):
    def operate(initial, anchor, phase=None):
        if phase is None:
            return model(encode(initial, basis, model.embedding.dtype), anchor)
        with phase("input_projection"):
            codes = encode(initial, basis, model.embedding.dtype)
        return model(codes, anchor, phase=phase)

    records = {}
    for batch in batches:
        max_inputs = len(panel.anchor) // batch
        if not max_inputs:
            raise ValueError("A benchmark batch is larger than the development panel")
        inputs = [(panel.initial[i:i + batch], panel.anchor[i:i + batch])
                  for i in range(0, max_inputs * batch, batch)]
        for i in range(40):
            operate(*inputs[i % len(inputs)])
        torch.cuda.synchronize()
        gpu, host = [], []
        for repeat in range(repeats):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start_wall = perf_counter()
            begin.record()
            for i in range(rounds):
                operate(*inputs[(i + repeat) % len(inputs)])
            end.record()
            end.synchronize()
            host.append(1e6 * (perf_counter() - start_wall) / rounds)
            gpu.append(1000 * begin.elapsed_time(end) / rounds)

        # Time individual stages with extra events outside the contiguous draft timing above.
        stage_rounds = []
        for i in range(12):
            events = PhaseEvents()
            operate(*inputs[i % len(inputs)], phase=events.measure)
            torch.cuda.synchronize()
            stage_rounds.append(events.elapsed_us())
        names = stage_rounds[0]
        launches = (
            cuda_launches(operate, [inputs[i % len(inputs)] for i in range(5)])
            if profile_launches and batch in (1, 8)
            else dict(status="not_measured", reason="Launch profiling restricted to declared batch sizes 1 and 8",
                      cuda_kernel_activities_per_round=None, cuda_launch_api_calls_per_round=None)
        )
        records[str(batch)] = dict(
            batch=batch, warmup_rounds=40, rounds_per_repeat=rounds,
            gpu_us=tuple(gpu), host_us=tuple(host),
            median_gpu_us=float(np.median(gpu)), median_host_us=float(np.median(host)),
            stage_us_raw=stage_rounds,
            stage_us={key: float(np.median([s[key] for s in stage_rounds])) for key in names},
            launches=launches,
        )
    return records


def paired_results(records):
    groups = defaultdict(dict)
    for record in records:
        groups[record["rank"], record["horizon"]].setdefault(record["arm"], {})[record["seed"]] = record
    comparison = []
    for (rank, horizon), methods in groups.items():
        for control in CONTROLS:
            if control not in methods:
                continue
            for arm, fits in methods.items():
                if arm in CONTROLS:
                    continue
                if control != "B0-phase1" and arm.endswith("-warm") != control.endswith("-warm"):
                    continue
                seeds = sorted(fits.keys() & methods[control].keys())
                if not seeds:
                    continue
                first_rows = fits[seeds[0]]["shortlist"]["0"]["rows"]
                boot = resampling([r["domain"] for r in first_rows], 74293 + 10 * rank + horizon)
                trial, reference = [], []
                for offset in ("0", "12"):
                    a, b = [], []
                    for seed in seeds:
                        candidate = fits[seed]["shortlist"][offset]["rows"]
                        baseline = methods[control][seed]["shortlist"][offset]["rows"]
                        ids = [r["problem"] for r in first_rows]
                        if ids != [r["problem"] for r in candidate] or ids != [r["problem"] for r in baseline]:
                            raise ValueError("Cannot pair records from different development panels")
                        a.append([r["prefix"] for r in candidate])
                        b.append([r["prefix"] for r in baseline])
                    trial.append(np.asarray(a, dtype=float))
                    reference.append(np.asarray(b, dtype=float))

                for offset, a, b in zip(
                    ("0", "12", "paired_anchors"), (*trial, np.mean(trial, axis=0)),
                    (*reference, np.mean(reference, axis=0)), strict=True,
                ):
                    diff = a - b
                    observations = diff.mean(axis=0)[boot].mean(axis=1)
                    ci = np.quantile(observations, (.025, .975))
                    timing_savings = {}
                    for key in fits[seeds[0]].get("timing", {}):
                        savings = []
                        for seed in seeds:
                            sample = fits[seed]["timing"][key]["median_gpu_us"]
                            base = methods[control][seed]["timing"][key]["median_gpu_us"]
                            savings.append(1 - sample / base)
                        timing_savings[key] = float(np.median(savings))
                    control_mean = float(b.mean())
                    ratio = None if control_mean == 0 else float(diff.mean()) / control_mean
                    dev_g1 = ratio is not None and ratio >= .10 and ci[0] > 0
                    relevant = [timing_savings[k] for k in ("1", "8") if k in timing_savings]
                    cost_path = len(relevant) == 2 and ci[0] >= -.10 and min(relevant) >= .20
                    g1_with_cost = len(relevant) == 2 and dev_g1 and min(relevant) >= -.05
                    comparison.append(dict(
                        rank=rank, proposals=horizon, arm=arm, control=control, anchor=offset,
                        training_seeds=seeds, paired_prompts=len(first_rows), candidate_mean=float(a.mean()),
                        control_mean=control_mean, mean_paired_delta=float(diff.mean()), relative_delta=ratio,
                        prompt_stratified_ci95_conditional_on_fit_seeds=ci.tolist(),
                        paired_delta_by_seed=diff.mean(axis=1).tolist(),
                        draft_only_gpu_latency_fraction_saved=timing_savings,
                        development_g1_prefix=bool(dev_g1),
                        development_cost_path=bool(cost_path),
                        development_integration_screen=bool(g1_with_cost or cost_path),
                    ))
    return comparison

"""Join the independently confirmed route reports on their original paired workloads."""

from itertools import combinations
import json
from math import isclose
from pathlib import Path

from phase2.variants_report import strongest_bootstrap
from phase4.horizon_report import align, index, median_ci, runtime
from phase5.round_cost import slot_ratios


def paired_ratio(left, right):
    pairs = list(zip(left, right, strict=True))
    supported = [a / b for a, b in pairs if a is not None and b is not None and b > 0]
    result = median_ci(supported) or dict(paired_groups=0, median=None, iqr=None, ci95=None)
    result["undefined_groups"] = len(pairs) - len(supported)
    if result["undefined_groups"]:
        result["ci95"] = None
    return result


def pair_routes(cohorts, read):
    return [
        dict(candidate=left, reference=right, effect=paired_ratio(read(a), read(b)))
        for (left, a), (right, b) in combinations(cohorts.items(), 2)
    ]


def cells(report, continuous):
    rows = report["rates"] if continuous else report["cells"]
    def key(row):
        if continuous:
            return row["rate"], tuple(row["trace_ids"])
        return row["batch"], row["output_tokens_each"], row.get("input_tokens_each")
    by_key = {key(row): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("Repeated workload cells in a confirmed serving report")
    return by_key


def reference_arms(reports, continuous):
    base = None
    path = "result_sha256" if continuous else "result_digest"
    for report in reports.values():
        actual = {arm: receipt[path] for arm, receipt in report["receipts"].items() if arm != report["candidate"]}
        if base is not None and actual != base:
            raise ValueError("The independently confirmed routes must use the same measured baseline artifacts")
        base = actual
    return base


def reference_quality(names, ifeval, public):
    """A control qualifies jointly only with evidence from all three independent tasks."""
    results = {"ifeval": ifeval}
    for task in ("gsm8k", "humaneval"):
        results[task] = {arm: comparators["native"] for arm, comparators in public.get(task, {}).items()}
    evidence = {}
    for name in sorted(names):
        endpoints = {
            task: arms[name]["meets_bounded_endpoint"] if name in arms else None
            for task, arms in results.items()
        }
        measured = tuple(endpoints.values())
        if name == "native":
            state = "native_quality_anchor"
        elif False in measured:
            state = "noninferiority_not_established"
        elif None in measured:
            state = "incomplete"
        else:
            state = "noninferior_all_three"
        evidence[name] = dict(status=state, noninferiority_by_task=endpoints)
    return evidence


def openloop_traces(reports):
    paths = {arm: Path(receipt["path"]) for report in reports.values()
             for arm, receipt in report["receipts"].items()}
    return {arm: {trace["trace"]: trace for trace in json.loads(path.read_text())["traces"]}
            for arm, path in paths.items()}


def goodput_attribution(candidate, reference, trace_ids):
    """Use reference lengths as fixed work weights on the measured request latencies."""
    from phase2.serving_holdout_report import alignment

    paired = []
    for key in trace_ids:
        left, right = candidate[key], reference[key]
        matched = alignment(left, right)
        rows = {row["id"]: row for row in right["rows"]}
        eligible = [row for row in left["rows"] if row["slo"]]
        emitted = sum(len(row["output_ids"]) for row in eligible)
        same_work = sum(len(rows[row["id"]]["output_ids"]) for row in eligible)
        baseline = sum(len(row["output_ids"]) for row in rows.values() if row["slo"])
        left_s, right_s = left["stats"]["seconds"], right["stats"]["seconds"]
        if not (isclose(emitted / left_s, left["stats"]["slo_tokens_s"])
                and isclose(baseline / right_s, right["stats"]["slo_tokens_s"])):
            raise ValueError(f"SLO work for {key} differs from the measured trace throughput")
        paired.append(dict(
            trace=key, wall_seconds=(left_s, right_s), slo_token_counts=(emitted, same_work, baseline),
            observed_ratio=(emitted / left_s) / (baseline / right_s) if baseline else None,
            common_work_goodput_ratio=(same_work / left_s) / (baseline / right_s) if baseline else None,
            emitted_length_ratio=emitted / same_work if same_work else None,
            slo_covered_reference_tokens_ratio=same_work / baseline if baseline else None,
            elapsed_speedup=right_s / left_s, output_alignment=matched,
        ))
    fields = ("observed_ratio", "common_work_goodput_ratio", "emitted_length_ratio",
              "slo_covered_reference_tokens_ratio", "elapsed_speedup")
    return dict(by_trace=paired, **{
        key: median_ci([row[key] for row in paired]) if all(row[key] is not None for row in paired) else None
        for key in fields
    })


def join_continuous(key, reports, by_route, ifeval_references, full_references, traces):
    rate, trace_ids = key
    arms = merged_arms(by_route)
    candidates = {route: by_route[route]["arms"][r["candidate"]] for route, r in reports.items()}
    controls = set(arms) - {r["candidate"] for r in reports.values()}
    if any(len(row["by_trace"]) != len(trace_ids) for row in arms.values()):
        raise ValueError("Each arm is required on every measured arrival block")

    def goodput(row):
        return [point["slo_tokens_s"] for point in row["by_trace"]]

    def best(names):
        return max(sorted(names), key=lambda name: arms[name]["median"]["slo_tokens_s"])

    def compare(eligible):
        strongest = best(eligible)
        estimates = {
            route: dict(
                **paired_ratio(goodput(row), goodput(arms[strongest])),
                selection_adjusted_ci95=strongest_bootstrap(
                    goodput(row), [goodput(arms[arm]) for arm in sorted(eligible)], 193327
                ),
            )
            for route, row in candidates.items()
        }
        return strongest, estimates

    ifeval = controls & ifeval_references
    full = controls & full_references
    if not full or not ifeval:
        raise ValueError("Expected a common native quality anchor")
    observed, observed_estimates = compare(controls)
    qualified, ifeval_estimates = compare(ifeval)
    joint, joint_estimates = compare(full) if full != ifeval else (qualified, ifeval_estimates)
    return dict(
        rate=rate, trace_ids=trace_ids,
        arms={arm: {key: value for key, value in row.items() if key != "by_trace"} for arm, row in arms.items()},
        strongest_observed_control=observed,
        strongest_ifeval_qualified_control=qualified, strongest_all_task_qualified_control=joint,
        route_pairs=pair_routes(candidates, goodput),
        route_vs_strongest_observed=observed_estimates,
        elapsed_and_slo_work_vs_strongest_observed={
            route: goodput_attribution(traces[report["candidate"]], traces[observed], trace_ids)
            for route, report in reports.items()
        },
        route_vs_strongest_ifeval_qualified=ifeval_estimates,
        route_vs_strongest_all_task_qualified=joint_estimates,
    )


def merged_arms(by_route):
    arms = {}
    for row in by_route.values():
        for name, values in row["arms"].items():
            if arms.setdefault(name, values) != values:
                raise ValueError(f"Conflicting measured reference statistics for {name}")
    return arms


def horizon_groups(reports):
    result = {}
    anchor = None
    protocol = None
    for route, report in reports.items():
        arm = report["candidate"]
        spec, measured, _ = index(Path(report["receipts"][arm]["path"]))
        if anchor is not None:
            if runtime(spec) != protocol or measured.keys() != anchor.keys():
                raise ValueError("The independently confirmed horizon routes do not pair")
            for key, case in measured.items():
                align(case, anchor[key])
        anchor, protocol = measured, runtime(spec)
        result[route] = measured
    return result


def horizon_slot_cost(candidate, control, keys):
    """Amortize whole-request wall time across the observed verifier slots."""
    pairs = [(candidate[key], control[key]) for key in keys]
    if any(not case["verification_row_passes"] for pair in pairs for case in pair):
        return None
    ratios = []
    for measured, baseline in pairs:
        align(measured, baseline)
        ratios.append(slot_ratios(measured, baseline))
    return {name: median_ci([row[name] for row in ratios])
            for name in ("new_tokens_per_slot_ratio", "wall_cost_ratio")}


def join_horizon(key, reports, by_route, groups, full_references, controls_by_name):
    batch, horizon, context = key
    arms = merged_arms(by_route)
    anchor = next(iter(groups.values()))
    keys = sorted(k for k in anchor if (k[0], k[1], k[4] if len(k) > 4 else None) == key)
    if not keys:
        raise ValueError("Missing independent raw groups for a horizon cell")
    for route, report in reports.items():
        arm = report["candidate"]
        if by_route[route]["arms"][arm]["throughput"]["paired_groups"] != len(keys):
            raise ValueError("The summarized and original horizon group counts differ")
    controls = set(arms) - {r["candidate"] for r in reports.values()}
    def best(names):
        return max(sorted(names), key=lambda arm: arms[arm]["throughput"]["median"])

    observed = best(controls)
    joint = best(controls & full_references)
    if observed not in controls_by_name:
        receipt = next(iter(reports.values()))["receipts"][observed]
        _, control, _ = index(Path(receipt["path"]))
        if control.keys() != anchor.keys():
            raise ValueError("The strongest observed horizon control has different request groups")
        controls_by_name[observed] = control
    control = controls_by_name[observed]
    return dict(
        batch=batch, output_tokens_each=horizon, input_context=context, independent_groups=len(keys),
        arms=arms, route_pairs=pair_routes(groups, lambda group: [group[k]["raw_tokens_s"] for k in keys]),
        strongest_observed_control=observed, strongest_all_task_qualified_control=joint,
        route_vs_strongest_observed={
            route: dict(**row["paired_speedup"][observed],
                        selection_adjusted_ci95=row["strongest_selection_adjusted_ci95"])
            for route, row in by_route.items()
        },
        route_vs_strongest_all_task_qualified={route: row["paired_speedup"][joint] for route, row in by_route.items()},
        verifier_slot_cost_vs_strongest_observed={
            route: horizon_slot_cost(candidate, control, keys) for route, candidate in groups.items()
        },
    )


def combined(panels, quality, public_quality):
    """Base full control qualification on the IFEval, GSM8K and HumanEval contracts."""
    ifeval_references = {"native", *(name for name, item in quality.items() if item["meets_bounded_endpoint"])}
    baseline_names = {
        name for reports in panels.values() for report in reports.values()
        for name in report["receipts"] if name != report["candidate"]
    }
    coverage = reference_quality(baseline_names, quality, public_quality)
    full_references = {
        arm for arm, record in coverage.items() if record["status"] in ("native_quality_anchor", "noninferior_all_three")
    }
    result = {}
    for panel, reports in panels.items():
        continuous = panel in ("natural", "mixed")
        if len({report["candidate"] for report in reports.values()}) != len(reports):
            raise ValueError("Expected distinct selected route deployments")
        checked_references = reference_arms(reports, continuous)
        indexed = {route: cells(report, continuous) for route, report in reports.items()}
        order = next(iter(indexed.values()))
        if any(rows.keys() != order.keys() for rows in indexed.values()):
            raise ValueError("The selected candidates used different measured workload cells")
        groups = None if continuous else horizon_groups(reports)
        traces = openloop_traces(reports) if continuous else None
        controls_by_name = {}
        united = []
        for key in order:
            reports_at_key = {route: per_route[key] for route, per_route in indexed.items()}
            if continuous:
                united.append(join_continuous(key, reports, reports_at_key, ifeval_references, full_references,
                                              traces))
            else:
                united.append(join_horizon(key, reports, reports_at_key, groups, full_references, controls_by_name))
        result[panel] = dict(candidates={route: report["candidate"] for route, report in reports.items()},
                             reference_sha256=checked_references, cells=united)
    return dict(
        panels=result, strict_ifeval_noninferior_references=sorted(ifeval_references),
        all_task_qualified_references=sorted(full_references), control_quality_evidence=coverage,
        scope="Cross-route pairs use the original matching request group or arrival trace. "
              "Joint control eligibility requires the previously declared noninferiority bound "
              "on IFEval, GSM8K and HumanEval. Native supplies the quality anchor. "
              "All measured control timings remain in the report. The continuous-work diagnostic "
              "holds output-length weights at the strongest observed control's measured lengths per request "
              "and reuses the actual SLO decisions and elapsed times. Horizon slot ratios amortize "
              "prefill, decode and drain over observed active-sequence verifier passes.",
    )

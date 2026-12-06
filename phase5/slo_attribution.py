"""Attribute measured SLO misses on matched natural arrival blocks."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from benchmarks.paired_rom import save_json
from phase2.serving_holdout_report import alignment
from phase3.serve_compare import SLO
from phase4.horizon_report import median_ci


REASONS = ("met", "ttft_only", "tpot_only", "ttft_and_tpot", "failed")


def reason(row, thresholds):
    if row["failure"] is not None:
        return "failed"
    ttft, tpot = thresholds
    late_ttft = row["ttft_s"] > ttft
    late_tpot = row["tpot_s"] > tpot
    if late_ttft and late_tpot:
        return "ttft_and_tpot"
    if late_ttft:
        return "ttft_only"
    if late_tpot:
        return "tpot_only"
    return "met"


def summarize(observed, reference, trace_ids, thresholds, domains=None):
    """Use the same reference output length as a work weight on both arms."""
    arms = {}
    for name, cases in observed.items():
        requests, weighted = Counter(), Counter()
        per_domain = defaultdict(Counter)
        blocks = []
        for key in trace_ids:
            case, baseline = cases[key], observed[reference][key]
            alignment(case, baseline)
            weights = {row["id"]: len(row["output_ids"]) for row in baseline["rows"]}
            denom = sum(weights.values())
            counts, work = Counter(), Counter()
            for row in case["rows"]:
                actual = reason(row, thresholds)
                if row["slo"] != (actual == "met"):
                    raise ValueError(f"Recorded SLO decision differs for {name}/{row['id']}")
                counts[actual] += 1
                work[actual] += weights[row["id"]]
                if domains is not None:
                    per_domain[domains[row["problem"]]][actual] += 1
            if (sum(work.values()) != denom or counts["met"] != case["stats"]["slo_requests"]
                    or sum(counts.values()) != case["stats"]["offered"]):
                raise ValueError(f"SLO accounting does not match the measured arrival block {name}/{key}")
            requests.update(counts)
            weighted.update(work)
            blocks.append(dict(trace=key, requests={k: counts[k] for k in REASONS},
                               reference_weighted_fraction={k: work[k] / denom if denom else None for k in REASONS}))
        arms[name] = dict(requests={k: requests[k] for k in REASONS},
                          reference_output_tokens={k: weighted[k] for k in REASONS}, by_trace=blocks)
        if domains is not None:
            arms[name]["requests_by_domain"] = {tag: {k: counts[k] for k in REASONS}
                                                for tag, counts in sorted(per_domain.items())}

    contrasts = {}
    baseline = arms[reference]["by_trace"]
    for name, arm in arms.items():
        if name == reference:
            continue
        pairs = [(left["reference_weighted_fraction"], right["reference_weighted_fraction"])
                 for left, right in zip(arm["by_trace"], baseline, strict=True)]
        contrasts[name] = {
            key: median_ci([left[key] - right[key] for left, right in pairs])
            if all(left[key] is not None and right[key] is not None for left, right in pairs) else None
            for key in REASONS
        }
    return dict(reference=reference, arms=arms, paired_reference_weighted_fraction_delta=contrasts)


def d20():
    from phase5.evidence_bundle import checked_artifact, read

    release, release_receipt = read("P5-R5-complete-evidence-001", "phase5_evidence.json")
    mixed, mixed_receipt = read("P5-R2-mixed-panel-001", "mixed_arrivals.json")
    domains = {row["id"]: row["domain"] for row in mixed["selection"]}
    reports = {}
    for workload in ("mixed", "natural"):
        panel = release["comparative_serving"]["panels"][workload]
        names = set(panel["candidates"].values()) | {"dspark"}
        names.update(cell["strongest_observed_control"] for cell in panel["cells"])
        receipts = {}
        for result in release["routes"].values():
            for name in names.intersection(result["results"][workload]["raw"]):
                item = result["results"][workload]["raw"][name]
                if receipts.setdefault(name, item) != item:
                    raise ValueError(f"The paired deployment receipts disagree for {name}")
        if set(receipts) != names:
            raise ValueError(f"Missing a sealed {workload} receipt")

        observed, digest = {}, None
        for name, receipt in receipts.items():
            path = Path(receipt["path"])
            checked_artifact(path, receipt["sha256"])
            packet = json.loads(path.read_text())
            proto = packet["protocol"]
            if (proto["workload"] != workload or proto["ignore_eos"] or proto["smoke"]
                    or (proto["ttft_slo_s"], proto["tpot_slo_s"]) != SLO
                    or (digest is not None and proto["trace_sha256"] != digest)):
                raise ValueError(f"Unpaired natural workload for {name}")
            digest = proto["trace_sha256"]
            observed[name] = {row["trace"]: row for row in packet["traces"]}
        if workload == "mixed" and digest != mixed_receipt["sha256"]:
            raise ValueError("Mixed workload domains must come from the measured arrival manifest")
        workloads = [
            dict(rate=cell["rate"], trace_ids=cell["trace_ids"],
                 **summarize(observed, cell["strongest_observed_control"], cell["trace_ids"], SLO,
                             domains=domains if workload == "mixed" else None))
            for cell in panel["cells"]
        ]
        reports[workload] = dict(arrival_sha256=digest, raw=receipts, rates=workloads)

    return dict(release=release_receipt, mixed_domains=mixed_receipt,
                ttft_slo_s=SLO[0], tpot_slo_s=SLO[1], panels=reports,
                scope="Request counts come from observed client TTFT and TPOT. Paired work shares use the same "
                      "reference output length for each request and resample whole arrival blocks. "
                      "TTFT includes prefill and scheduler wait.")


if __name__ == "__main__":
    report = d20()
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "slo_attribution.json", report)
    print("Verified both SLO thresholds on the original paired mixed and instruction-only requests", flush=True)

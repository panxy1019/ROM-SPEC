"""Freeze one real serving recipe per research route using development timing only."""

import argparse
import json
import os
from pathlib import Path
import shlex
from statistics import geometric_mean, median

from benchmarks.paired_rom import file_digest, save_json
from phase4.horizon_report import align, index, runtime


RAW=Path("results/raw")
REFERENCE="P5-R1-geometry-native-001"
ROUTES={
    "independent": ("P5-R2-live-C2Local-001","P5-R2-live-C2G-001","P5-R3-dev-C2Local-001",
                    "P5-R3-dev-C2G-001","P5-R3-adaptive-dev-001","P5-R3-adaptive-dev-002",
                    "P5-R3-dev-C2-targetgraph-001",
                    "P5-R4-D20-dev-shared-late-C2Local-001","P5-R4-D20-dev-shared-late-C2G-001",
                    "P5-R4-D20-dev-shared-late-c2-graph-001", "P5-R4-full-d20-dev-c2local-001",
                    "P5-R4-full-d20-dev-c2g-001", "P5-R4-full-d20-dev-c2-q6-chain-001"),
    "parallel": ("P5-R2-dspark-live-head-001","P5-R2-dspark-live-context-001","P5-R2-dspark-pilot-live-001",
                 "P5-R3-dev-dspark-r2048-001","P5-R3-dev-dspark-r2048-q4-001",
                 "P5-R3-dspark-shortlist-live-001",
                 "P5-R3-dspark-shortlist-pod-live-001","P5-R3-dspark-indexed-live-001",
                 "P5-R4-D20-dspark-continuation-dev-001", "P5-R4-full-d20-dev-dspark-q8-001", "P5-R4-full-d20-dev-dspark-q4-001"),
    "recursive": ("P5-R2-live-EAGLE-chain-001","P5-R2-live-EAGLE-tree-001","P5-R2-eagle-official-projected-002",
                  *[f"P5-R3-dev-{kind}-{tree}-001" for kind in ("eagle","eagle_shifted") for tree in ("314","516","426")],
                  "P5-R4-D20-dev-shared-late-eagle-314-001","P5-R4-D20-dev-shared-late-eagle-516-001",
                  "P5-R4-D20-dev-eagle-targetgraph-001", "P5-R4-D20-dev-shared-late-eagle-graph-001",
                  "P5-R4-full-d20-dev-eagle-eager-001", "P5-R4-full-d20-dev-eagle-graph-001",
                  "P5-R4-full-d20-dev-eagle-graph-516-001", "P5-R4-full-d20-dev-eagle-graph-426-001"),
    "official_eagle":tuple(f"P5-R2-eagle-official-{tree}-002" for tree in ("314","516","426")),
}
CONTEXT_ROUTES = {"parallel": "dspark", "recursive": "eagle"}
CONTEXT_DECISION = "P5-R4-joint-context-promotion-001"
CONTEXT_CALIBRATION = "P5-R4-joint-context-calibration-001"
SHAPES={"--v3-tree":3,"--phase5-eagle-tree":3,"--phase5-official-eagle-tree":3}
SINGLES=frozenset(("--v3-checkpoint","--v3-basis","--v3-dtype","--phase5-policy","--phase5-dspark-student",
                  "--phase5-dspark-head-rank","--phase5-dspark-context-rank","--phase5-dspark-basis","--phase5-dspark-shortlist",
                  "--phase5-dspark-verify-width",
                  "--phase5-eagle-student","--phase5-eagle-basis","--phase5-eagle-official",
                  "--phase5-official-eagle-head-rank","--phase5-official-eagle-head-basis"))


def candidate_runs(route, raw=RAW):
    """Include only context arms eligible from the same pre-confirmation decision."""
    base = ROUTES[route]
    family = CONTEXT_ROUTES.get(route)
    if family is None:
        return base, None
    folder = raw / CONTEXT_DECISION
    path = folder / "context_promotion.json"
    if (folder / "status").read_text().strip() != "passed":
        raise ValueError("Wait for the shared-context development decision before freezing this route")
    evidence = json.loads(path.read_text())
    calibration = raw / CONTEXT_CALIBRATION / "shared_context_calibration.json"
    if evidence["calibration_sha256"] != file_digest(calibration):
        raise ValueError("The context candidate decision must refer to the completed A40 calibration")
    decision = evidence["routes"][family]
    if decision["promote"]:
        base = (*base, *(f"P5-R4-context-{family}-{method}-dev-001" for method in ("pod512", "joint512")))
    return base, dict(sha256=file_digest(path), **decision)


def flags(path):
    args=shlex.split((path/"command.txt").read_text(encoding="utf-8"))
    selected=[]
    i=4
    while i<len(args):
        key=args[i]
        if key in ("--phase5-dspark-indexed-shortlist","--phase5-target-graph"):
            selected.append(key)
        count=1 if key in SINGLES else SHAPES.get(key)
        if count:
            selected.extend(args[i:i+count+1])
            i+=count
        i+=1
    if args[2]!="phase3.serving_horizon":
        raise ValueError("The development candidate must be a measured SGLang horizon run")
    return args[3],selected


def alias(family,options):
    if "--phase5-dspark-shortlist" in options and family=="dspark":
        return "dspark_shortlist"
    if "--phase5-eagle-official" in options and family=="eagle3":
        return "eagle3_projected" if "--phase5-official-eagle-head-rank" in options else "eagle3_official"
    cases={"--phase5-policy":"v4_c2_adapt","--phase5-eagle-student":"pod_eagle",
           "--phase5-dspark-student":"pod_dspark","--phase5-dspark-head-rank":"dspark_head",
           "--phase5-dspark-context-rank":"dspark_context",
           "--v3-checkpoint":"v4_c2"}
    matches=[name for option,name in cases.items() if option in options]
    if matches==["v4_c2_adapt","v4_c2"]:
        return matches[0]
    if len(matches)==1:
        return matches[0]
    raise ValueError(f"Unknown measured research route for {family} {options}")


def choose(route,runs,ref,paired):
    options=[]
    exclusions={}
    for tag in runs:
        directory=RAW/tag
        state=directory/"status"
        if not state.is_file():
            raise FileNotFoundError(f"Development run {tag} has not been attempted")
        status=state.read_text().strip()
        if status!="passed":
            if status.startswith(("failed_","invalid")):
                exclusions[tag]=status
                continue
            raise ValueError(f"Development run {tag} still has state {status}")
        receipt,cases,packet=index(directory)
        if (runtime(receipt)!=runtime(ref) or cases.keys()!=paired.keys()
            or receipt.get("workload_role")!="development"):
            raise ValueError(f"Selection cannot use a weaker or confirmed test panel: {tag}")
        if receipt["graph"] and "True" not in packet["sampled_target_graph"]:
            raise ValueError("Candidate requires the declared graph to have actually replayed")
        for k in cases:
            align(cases[k],paired[k])
        width_score={str(n):median(cases[k]["raw_tokens_s"]/paired[k]["raw_tokens_s"] for k in cases if k[0]==n)
                     for n in (1,4,16)}
        family,recipe=flags(directory)
        options.append(dict(run=tag,family=family,arm=alias(family,recipe),flags=recipe,
                            by_width_relative_native=width_score,score=geometric_mean(width_score.values()),
                            measured_sha256=file_digest(directory/"horizon_results.json")))
    if not options:
        raise ValueError(f"No qualified serving deployment to confirm for {route}")
    options.sort(key=lambda x:(-x["score"],x["run"]))
    return dict(winner=options[0],alternatives=options,excluded=exclusions)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("route",choices=tuple(ROUTES)+("all",))
    cli.add_argument("--replace",action="append",default=[],metavar="REGISTERED_ORIGINAL=ATTEMPTED_RETRY")
    args=cli.parse_args()
    replacements=dict(spec.split("=",1) for spec in args.replace)
    selected = tuple(ROUTES) if args.route == "all" else (args.route,)
    ref,paired,_=index(RAW/REFERENCE)
    result={}
    for route in selected:
        runs, context = candidate_runs(route)
        result[route]=choose(route,[replacements.get(run,run) for run in runs],ref,paired)
        if context is not None:
            result[route]["context_development_decision"] = context
    out=Path(os.environ["ROM_NEXT_RUN"])/"selected.json"
    save_json(out,dict(selection=result,reference=REFERENCE,reference_sha256=file_digest(RAW/REFERENCE/"horizon_results.json"),
              criterion="Equal geometric mean of paired median development throughput ratios at ingress B1/B4/B16. "
                        "Only the measured preliminary configurations are eligible. Confirmation is not consulted."))
    for route,item in result.items():
        print(route,item["winner"],flush=True)


if __name__=="__main__":
    main()

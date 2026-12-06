"""Freeze each family's fastest eligible development deployment before seeing held-out outcomes."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase2.serving_repro import measure
from phase2.variants_report import load


ROOT = Path("results/raw")
A40 = .60
CAPACITY = 16
CONTEXT = 1024
FIRST_SEED = "90281"
FAMILIES = ("native","dflash","eagle3","rom")


def source_fingerprints(path):
    """Identify the timed deployment and every executable recipe that can change it."""
    names=("load_protocol.json","load_results.json","variant_protocol.json","variant_qualification.json")
    return {name:file_digest(path/name) if (path/name).is_file() else None for name in names}


def check_frozen_source(reference, selection):
    families=[name for name,source in selection["selected"].items() if source==reference]
    if len(families)!=1:
        raise ValueError(f"{reference} is not one of the unique frozen family configurations")
    expected=selection["deployment_fingerprints"][families[0]]
    if source_fingerprints(ROOT/reference)!=expected:
        raise ValueError(f"Frozen deployment files changed at {reference}")
    return expected


def parse_runs(path):
    config=json.loads(path.read_text())
    if tuple(config)!=FAMILIES:
        raise ValueError("The tuning record needs the four declared serving families")
    for family, entries in config.items():
        if not entries or len(set(entries))!=len(entries):
            raise ValueError(f"Empty or repeated profiles for {family}")
    return config


def resource_readback(run, family):
    path=ROOT/run/"load_protocol.json"
    record=json.loads(path.read_text())
    args=record["argv"]
    port=lambda flag:args[args.index(flag)+1]
    if (float(port("--mem-fraction-static")),int(port("--max-running-requests")),int(port("--context-length")),
            port("--dtype"),port("--sampling-backend"))!=(A40,CAPACITY,CONTEXT,"bfloat16","pytorch"):
        raise ValueError(f"Resource/precision contract differs for {run}")
    mode=record["mode"]
    if ("rom" if mode.startswith("rom") else mode)!=family:
        raise ValueError(f"Unexpected deployment family for {run}")
    return dict(receipt_sha256=file_digest(path),attention_backend=port("--attention-backend"),argv=args)


def qualify(run, settings):
    """Require measured runtime prerequisites for every enabled experimental switch."""
    mode=settings["mode"]
    expected={}
    if mode.startswith("rom"):
        expected.update({
            "P2-R1-oracle-g0-001":"g0_summary.json",
            "P2-R1-oracle-g0-fp32-002":"g0_fp32_summary.json",
            "P2-R2-g0-lifecycle-rom8-001":"lifecycle_summary.json",
        })
        if settings.get("target_graph"):
            expected["P2-R1-oracle-g0-graph-001"]="g0_graph_summary.json"
        if settings.get("packed_commit"):
            option="graph" if settings.get("target_graph") else "eager"
            expected[f"P2-R2-oracle-packed-{option}-001"]=("g0_packed_graph_summary.json" if option=="graph" else "g0_packed_summary.json")
        if settings.get("draft_graph") or settings.get("compact_layout"):
            arm="narrow-proof" if settings.get("q") in (4,6) else "proof"
            expected[f"P2-R2-proposer-{arm}-gpu-001"]="proposer_proof.json"
        if settings.get("device_geometry"):
            version="001" if run=="P2-R2-rom8-device-geometry-n1-001" else "002"
            expected[f"P2-R2-device-geometry-proof-{version}"]="device_geometry_real.json"
        if settings.get("fused_transition"):
            expected["P2-R2-fused-transition-001"]="fusion_proof.json"
        if settings.get("q") in (4,6):
            expected[f"P2-R2-surface-rom{settings['q']}-001"]="surface_results.json"
    proof_files={}
    missing=[]
    for prerequisite,receipt in expected.items():
        path=ROOT/prerequisite
        status=path/"status"
        artifact=path/receipt
        if status.is_file() and status.read_text().strip()=="passed" and artifact.is_file():
            proof_files[prerequisite]=dict(file=receipt,sha256=file_digest(artifact))
        else:
            missing.append(prerequisite)
    return dict(eligible=not missing,prerequisites=proof_files,missing=missing,
                loaded_implementation="pinned upstream" if not mode.startswith("rom") else "measured ROM path",
                further_checks="Selected exact deployment receives a lifecycle audit and independent natural quality tests.")


def recorded_omission(record):
    if not isinstance(record,dict) or not record.get("reason") or not record.get("run"):
        raise ValueError("An omission needs a concrete reason and a terminal evidence run")
    path=ROOT/record["run"]/"status"
    state=path.read_text().strip()
    if state!="passed" and not state.startswith(("failed_","blocked_")):
        raise ValueError(f"Omission has no measured terminal basis: {record['run']}")
    return dict(**record,terminal_state=state,status_sha256=file_digest(path))


def development_matrix(path, omissions=None):
    options=parse_runs(path)
    omissions=omissions or {}
    observations=[]
    parents=set()
    order=None
    for family,entries in options.items():
        for run in entries:
            raw=ROOT/run
            state=(raw/"status").read_text().strip() if (raw/"status").exists() else "not_run"
            if state=="not_run" and run not in omissions:
                raise ValueError(f"Cannot freeze selection while a registered configuration is untested: {run}")
            if state not in ("passed","not_run","not_promoted") and not state.startswith(("blocked_","failed_")):
                raise ValueError(f"Tuning is still live: {run} ({state})")
            metric=None
            exclusion=recorded_omission(omissions[run]) if state=="not_run" else None
            if state=="passed":
                account,_=load(run)
                parents.add(account["parent"])
                points={float(x["requested_rate"]):measure(x) for k,x in account["rows"].items() if k.split("-")[0]==FIRST_SEED}
                rates=sorted(points)
                if len(rates)!=3 or (order is not None and rates!=order):
                    raise ValueError(f"The development rates differ for {run}")
                order=rates
                metric=dict(qualification=qualify(run,account["settings"]),
                            resources=resource_readback(run,family), points=points,
                            receipt=account["receipt"],settings=account["settings"])
                if account["settings"].get("target_graph") and not account["receipt"]["sampled_graph_hits"]:
                    raise ValueError(f"Target graph was requested without actual sampled replays: {run}")
            observations.append(dict(run=run,family=family,state=state,measurement=metric,omission=exclusion))
    if len(parents)!=1:
        raise ValueError("The matched first-seed comparisons do not share original arrival bytes")

    def select(candidates):
        # Give equal weight to the highest two offered loads; the lowest rate
        # nearly saturates the finite offered workload for all strong arms.
        def objective(row):
            points=row["measurement"]["points"]
            need=order[-2:]
            service=sum(points[r]["slo_tokens_s"] for r in need)
            raw=sum(points[r]["raw_tokens_s"] for r in need)
            delay=sum(points[r]["ttft_p95_s"] + points[r]["tpot_p95_s"] for r in need)
            return (service,raw,-delay)
        return max(candidates,key=objective)

    selected={}
    for family in FAMILIES:
        eligible=[x for x in observations if x["family"]==family and x["measurement"] is not None
                  and x["measurement"]["qualification"]["eligible"]]
        if not eligible:
            raise ValueError(f"No valid matched timing for {family}")
        selected[family]=select(eligible)["run"]
    rows={x["run"]:x for x in observations}
    best={}
    for rate in order:
        ranked=[]
        for family in ("native","dflash","eagle3"):
            name=selected[family]
            ranked.append((rows[name]["measurement"]["points"][rate]["slo_tokens_s"],name))
        best[rate]=max(ranked)[1]
    fingerprints={family:source_fingerprints(ROOT/run) for family,run in selected.items()}
    return dict(deployment_fingerprints=fingerprints,
                comparison_policy="Per-family configuration selected by sum of SLO goodput at the two highest original loads. "
                "Raw throughput then summed P95 time break exact ties. One frozen original arrival seed; all families retain "
                "the same A40 resources, target precision, SLO and prompt IDs. State reflects measured development eligibility.",
                source_arrivals_sha256=next(iter(parents)),runs_sha256=file_digest(path),selection_seed=FIRST_SEED,
                rates=order,selected=selected,best_baseline_on_development=best,observations=observations)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("--omissions",type=Path,help="Explicit receipts for physically unqualified unstarted options")
    args=p.parse_args()
    omissions=json.loads(args.omissions.read_text()) if args.omissions else None
    answer=development_matrix(args.runs,omissions)
    answer["omissions_sha256"]=file_digest(args.omissions) if args.omissions else None
    root=Path(os.environ["ROM_NEXT_RUN"])
    save_json(root/"serving_selection.json",answer)
    print(json.dumps(answer["selected"],sort_keys=True),flush=True)


if __name__=="__main__":
    main()

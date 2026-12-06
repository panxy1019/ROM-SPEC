"""Paired real-engine long-output results, with independent group accounting."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from benchmarks.paired_rom import file_digest, save_json
from phase2.variants_report import strongest_bootstrap


def index(path):
    packet=json.loads((path/"horizon_results.json").read_text())
    receipt=packet["protocol"]
    if file_digest(path/"server.log")!=packet["server_log_sha256"]:
        raise ValueError(f"Measured engine log does not match its receipt at {path}")
    cases={}
    for case in packet["cases"]:
        key=(case["width"],case["horizon"],case["repetition"],case["group"])
        if "controlled_context" in case:
            key+=(case["controlled_context"],)
        cases[key]=case
    if len(cases)!=len(packet["cases"]):
        raise ValueError(f"Repeated qualification cells in {path}")
    return receipt,cases,packet


def runtime(p):
    argv=p["argv"]
    flags=("--model-path","--dtype","--context-length","--mem-fraction-static","--max-running-requests")
    return tuple(argv[argv.index(x)+1] for x in flags),p["source_overlay"],p["inputs_sha256"]


def align(left,right):
    if left["input_and_length"]!=right["input_and_length"]:
        raise ValueError("Input IDs, request ID, order or requested horizon changed")
    pairs=list(zip(left["rows"],right["rows"],strict=True))
    if any(a["meta_info"]["id"]!=b["meta_info"]["id"] for a,b in pairs):
        raise ValueError("Engine response IDs do not pair")
    return sum(a["output_ids"]==b["output_ids"] for a,b in pairs),len(pairs)


def median_ci(vec,seed=479961):
    a=np.asarray(vec,dtype=float)
    if not len(a):
        return None
    result=dict(paired_groups=len(a),median=float(np.median(a)),iqr=None,ci95=None)
    if len(a)>1:
        result["iqr"]=np.quantile(a,[.25,.75]).tolist()
        draw=np.random.default_rng(seed).integers(0,len(a),(6000,len(a)))
        result["ci95"]=np.quantile(np.median(a[draw],axis=-1),[.025,.975]).tolist()
    return result


def scaling_offsets(path, reference, cases):
    from phase5.scaling_panel import OFFSETS, PROMPTS_PER_CELL, DOMAINS, load

    if reference["workload_role"] != "development-scaling" or reference["inputs_sha256"] != file_digest(path):
        raise ValueError("Scale-stratified timing needs the exact frozen development input manifest")
    selected = {row["id"]: row for row in load(path)}
    groups, identities = {}, {}
    for key, case in cases.items():
        offset_group = set()
        ids = []
        for observed in case["input_and_length"]:
            row = selected[observed["problem"]]
            if observed["input_ids"] != row["input_ids"]:
                raise ValueError("Measured context differs from its sealed Native prefix")
            offset_group.add(row["continuation_offset"])
            ids.append(row["id"])
        if len(offset_group) != 1 or len(ids) != key[0]:
            raise ValueError("Each independent timing group must use one continuation offset")
        offset, = offset_group
        groups[key] = offset
        repeats = identities.setdefault((key[0], key[1], offset), [])
        repeats.extend(ids)
    expected_axes = {(width, horizon, offset) for width, horizon, *_ in cases for offset in OFFSETS}
    if identities.keys() != expected_axes:
        raise ValueError("Each horizon and batch width needs both continuation strata")
    for (width, horizon, offset), ids in identities.items():
        expected = {name for name, row in selected.items() if row["continuation_offset"] == offset}
        if len(ids) != len(DOMAINS) * PROMPTS_PER_CELL or set(ids) != expected:
            raise ValueError(f"Coverage changed at batch {width}, horizon {horizon}, offset {offset}")
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",metavar="ARM=DIRECTORY")
    p.add_argument("--candidate",required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--scaling-panel", type=Path, help="Stratify the sealed EAGLE scaling panel by continuation offset")
    args=p.parse_args()
    arms={k:Path(x) for k,x in (x.split("=",1) for x in args.runs)}
    if len(arms)!=len(args.runs) or not {"native",args.candidate}<=arms.keys():
        p.error("Need the candidate, unique comparisons and Native")
    known={k:index(x) for k,x in arms.items()}
    native,base,_=known["native"]
    respect_eos = bool(native.get("respect_eos"))
    if any(runtime(p)!=runtime(native) or p["repetitions"]!=1 or x.keys()!=base.keys()
           or bool(p.get("respect_eos")) != respect_eos for p,x,_ in known.values()):
        raise ValueError("Match runtime resources, requests, stopping rules and independent paired metric cells")
    offsets = scaling_offsets(args.scaling_panel, native, base) if args.scaling_panel else {}

    def coordinate(key):
        return key[0], key[1], key[4] if len(key)>4 else None, offsets.get(key)
    phases=sorted({coordinate(k) for k in base})
    results=dict(candidate=args.candidate,independent_bootstrap_unit="atomic request group at fixed B/horizon",
                 receipts={},cells=[])
    if respect_eos:
        results["output_contract"] = "Natural EOS up to the stated cap"
    for k,(p,_,raw) in known.items():
        if p["graph"] and "True" not in raw["sampled_target_graph"]:
            raise ValueError(f"No measured target graph for {k}")
        if p["family"]=="rom" and not raw["draft_graph_replay_shapes"]:
            raise ValueError(f"No measured proposal graph for {k}")
        results["receipts"][k]=dict(path=str(arms[k]),args=p,target_graph=p["graph"],
                                  proposal_graph_shapes=raw["draft_graph_replay_shapes"],
                                  result_digest=file_digest(arms[k]/"horizon_results.json"))
    model=Path(native["argv"][native["argv"].index("--model-path")+1])
    generation=model/"generation_config.json"
    eos=json.loads(generation.read_text()).get("eos_token_id",[]) if generation.is_file() else []
    eos=set(eos if isinstance(eos,list) else [eos])
    results["published_eos_ids"]=sorted(t for t in eos if t is not None)
    for B,h,context,offset in phases:
        keys=[k for k in base if coordinate(k)==(B,h,context,offset)]
        cells={}
        for arm,(p,x,_) in known.items():
            rows=[x[k] for k in keys]
            pairs=[align(r,base[k]) for r,k in zip(rows,keys,strict=True)]
            slots=sum(r["verification_row_passes"] for r in rows)
            accepted=sum(r["accepted_drafts"] or 0 for r in rows)
            generated=sum(r["output_tokens"] for r in rows)
            after_eos=[]
            for case in rows:
                for row in case["rows"]:
                    tokens=row["output_ids"]
                    after_eos.append(next((len(tokens)-j-1 for j,t in enumerate(tokens) if t in eos),0))
            if respect_eos and any(after_eos):
                raise ValueError(f"{arm} emitted tokens after the published target EOS")
            scored=[value for r in rows for value in r.get("reference_exact_match",[])]
            adaptive="phase5_policy" in p
            cells[arm]=dict(throughput=median_ci([r["raw_tokens_s"] for r in rows]),
                  gpu_seconds_per_k_generated=median_ci([1000/r["raw_tokens_s"] for r in rows]),
                  peak_nvml_bytes=max((r["peak_nvml_bytes"] or 0 for r in rows),default=0),
                  accepted_per_active_slot=accepted/slots if slots else None,
                  nominal_tau=1+accepted/slots if slots else None,
                  realized_u=(generated-sum(b for _,b in pairs))/slots if slots else None,
                  exact_sequences_vs_native=sum(a for a,_ in pairs),sequences=sum(b for _,b in pairs),
                  total_verify_slots=slots,total_generated=generated,
                  output_tokens_after_first_eos=sum(after_eos) if eos else None,
                  output_fraction_after_first_eos=sum(after_eos)/generated if eos else None,
                  total_measured_wall_seconds=sum(r["seconds"] for r in rows),
                  wall_ms_per_verifier_pass=(1000*sum(r["seconds"] for r in rows)/slots if B==1 and slots else None),
                  nominal_physical_query_rows=sum(r["nominal_target_query_rows"] or 0 for r in rows),
                  physical_width=None if adaptive else p["cap"],
                  reference_correct=sum(scored) if scored else None,
                  reference_cases=len(scored) if scored else None)
            if adaptive:
                shapes=Counter()
                for row in rows:
                    shapes.update(row["actual_verifier_shape_row_passes"])
                if sum(shapes.values())!=slots:
                    raise ValueError("Adaptive geometry counts differ from verifier sequence-slot passes")
                cells[arm].update(physical_width_max=p["cap"],verifier_shape_slot_passes=dict(shapes))
        strongest=max((a for a in cells if a!=args.candidate),key=lambda a:cells[a]["throughput"]["median"])
        cp=known[args.candidate][1]
        effects={ctrl:median_ci([cp[k]["raw_tokens_s"]/x[k]["raw_tokens_s"] for k in keys])
                 for ctrl,(_,x,_) in known.items() if ctrl!=args.candidate}
        joint_ci=strongest_bootstrap([cp[k]["raw_tokens_s"] for k in keys],
                 [[x[k]["raw_tokens_s"] for k in keys] for ctrl,(_,x,_) in known.items() if ctrl!=args.candidate],
                 803112+B*9+h)
        cell=dict(batch=B,output_tokens_each=h,arms=cells,paired_speedup=effects,
                  strongest_control_by_median=strongest,strongest_selection_adjusted_ci95=joint_ci)
        if context is not None:
            cell["input_tokens_each"]=context
        if offset is not None:
            cell["continuation_offset"]=offset
        if respect_eos:
            cell["paired_elapsed_speedup"] = {
                control: median_ci([cases[key]["seconds"] / cp[key]["seconds"] for key in keys])
                for control, (_, cases, _) in known.items() if control != args.candidate
            }
            if native.get("workload_role") == "independent-native-long-confirmation":
                def lengths(case):
                    return [len(row["output_ids"]) for row in case["rows"]]

                cell["same_length_elapsed_speedup"] = {
                    control: median_ci([cases[key]["seconds"] / cp[key]["seconds"] for key in keys
                                        if lengths(cases[key]) == lengths(cp[key])])
                    for control, (_, cases, _) in known.items() if control != args.candidate
                }
            for arm, (_, cases, _) in known.items():
                cell["arms"][arm]["elapsed_ms"] = median_ci([1000 * cases[key]["seconds"] for key in keys])
        results["cells"].append(cell)
    if native.get("workload_role") == "independent-native-long-confirmation":
        from phase5.long_output_evidence import confirm

        results["long_output_confirmation"] = confirm(results, known)
    out=args.output or Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"paired_horizons.json",results)
    for r in results["cells"]:
        cell=r["arms"][args.candidate]
        s=r["strongest_control_by_median"]
        print(r["batch"],r["output_tokens_each"],round(cell["throughput"]["median"],2),s,
              round(r["paired_speedup"][s]["median"],3),flush=True)


if __name__=="__main__":
    main()

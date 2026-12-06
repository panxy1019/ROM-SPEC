"""Freeze and summarize the original Q8 companion on exactly the existing Phase II workloads."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import file_digest, save_json
from phase2.serving_selection import ROOT, source_fingerprints
from phase2.serving_holdout_report import alignment, read
from phase2.variants_report import align, bootstrap, load
from phase2.serving_repro import measure


ORIG="P2-R1-eager-rom8-001"
SELECTION=ROOT/"P2-R3-serving-selection-001"/"serving_selection.json"
NATURAL=ROOT/"P2-R3-holdout-arrivals-003"/"holdout_natural.json"
COMPANION=ROOT/"P2-R4-q8-companion-001"/"companion_selection.json"


def plan():
    before,state=load(ORIG)
    chosen=json.loads(SELECTION.read_text())
    if state!="passed" or len(before["rows"])!=9 or before["parent"]!=chosen["source_arrivals_sha256"]:
        raise ValueError("The original Q8 must have the actual frozen nine fixed-output runs")
    if before["settings"]["target_graph"]:
        raise ValueError("This companion keeps the original Q8 eager target")
    return dict(selected={"rom_v0":ORIG},deployment_fingerprints={"rom_v0":source_fingerprints(ROOT/ORIG)},
                source_selection_sha256=file_digest(SELECTION),heldout_sha256=file_digest(NATURAL),
                role="Historical ROM companion with exact frozen eager recipe and fixed arrivals. Its independent "
                     "natural outcome is not used to reselect or change the original four qualified deployments.")


def paired(fixed_base,fixed_new,base_nat,new_nat):
    if fixed_base["rows"].keys()!=fixed_new["rows"].keys() or fixed_base["parent"]!=fixed_new["parent"]:
        raise ValueError("Fixed confirmation differs from the original Q8 arrivals")
    result={"fixed":[],"natural":[]}
    for name,old,new in (("fixed",fixed_base["rows"],fixed_new["rows"]),("natural",base_nat,new_nat)):
        if old.keys()!=new.keys():
            raise ValueError("Candidate and historical comparator lack the same trace set")
        for rate in sorted({r["requested_rate"] for r in old.values()}):
            keys=sorted(k for k,r in old.items() if r["requested_rate"]==rate)
            traces=[]
            for key in keys:
                a,b=new[key],old[key]
                if name=="fixed":
                    matches,count=align(a,b)
                    record=dict(exact_sequences=matches,requests=count)
                    aa,bb=measure(a),measure(b)
                else:
                    record=alignment(a,b)
                    aa,bb=a["stats"],b["stats"]
                t=lambda row: row["slo_tokens_s"]
                ahead=t(aa)/t(bb) if t(bb)>0 else None
                traces.append(dict(trace=key,quality=record,paired_goodput_ratio=ahead,
                                   orig_slo=t(bb),candidate_slo=t(aa), candidate_finished=len(a["rows"])))
            paired_ratios=[x["paired_goodput_ratio"] for x in traces if x["paired_goodput_ratio"] is not None]
            result[name].append(dict(rate=rate,trace_count=len(keys),pairs=traces,
                              candidate_goodput=median(x["candidate_slo"] for x in traces),
                              v0_goodput=median(x["orig_slo"] for x in traces),
                              ratio=median(paired_ratios) if len(paired_ratios)==len(traces) else None,
                              ci=bootstrap(paired_ratios,84712) if len(paired_ratios)==len(traces) else None))
    return result


def companion_quality(companion, q6_meta):
    # Evaluate the extra Q8 arm under the already fixed IFEval contract.
    from collections import Counter
    from tokenizers import Tokenizer
    from benchmarks.next_sglang_inputs import MODEL
    from benchmarks.paired_rom import sha256
    from phase2.ifeval_score import SOURCE, evaluator, lower, predictions

    official = ROOT / "P2-R3-ifeval-score-001"
    source = official / "ifeval_paired_natural.json"
    control = json.loads(source.read_text())
    if ((official / "status").read_text().strip() != "passed"
            or control["frozen_selection_sha256"] != file_digest(SELECTION)
            or control["trace_sha256"] != file_digest(NATURAL)
            or control["rom"]["raw_sha256"] != q6_meta["sha256"]):
        raise ValueError("The independent strict scores do not match the selected Q6 output")
    module, receipt = evaluator()
    cohort = json.loads(NATURAL.read_text())
    chosen = {x["source_key"]: x for x in cohort["selection"]}
    prompts = {item.key: item for item in module.read_prompt_list(SOURCE) if item.key in chosen}
    if (receipt != control["evaluator"] or control["offered_rate"] != cohort["quality_rate"]
            or prompts.keys() != chosen.keys()
            or any(sha256(item.prompt.encode()) != chosen[k]["text_sha256"] for k, item in prompts.items())):
        raise ValueError("Q8 scorer would grade a different released version or set of prompts")
    q8, raw = predictions("P2-R4-natural-rom-v0-001", prompts, Tokenizer.from_file(str(MODEL / "tokenizer.json")),
                          module, NATURAL, cohort["quality_rate"], companion, file_digest(COMPANION), "rom_v0")
    q6 = {int(k): v for k, v in control["per_example"][control["rom"]["run"]].items()}
    if (q6.keys() != q8.keys() or len(q6) != 256
            or sum(row["passed"] for row in q6.values()) != control["comparisons"][0]["rom_passed"]):
        raise ValueError("Q8 and Q6 quality comparisons must use the same complete prompt IDs")
    table = Counter((q8[k]["passed"], q6[k]["passed"]) for k in q8)
    n = len(q8)
    gain, loss = table[False, True], table[True, False]
    return dict(n=n, q6_passed=table[True, True] + gain, q8_passed=table[True, True] + loss,
                gains=gain, losses=loss, delta=(gain-loss)/n, one_sided_95_lower=lower(n, gain, loss, 1),
                q8_source=raw, q8_per_example=q8, selected_ifeval_sha256=file_digest(source),
                scope="Ancillary Q6-versus-Q8 comparison using the same independently sealed IFEval prompts and exact outputs.")



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd",choices=("plan","report"))
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    if args.cmd=="plan":
        save_json(out/"companion_selection.json",plan())
        print("Confirmed nine original fixed Q8 traces and sealed the companion natural Q8 execution.",flush=True)
        return
    companion=json.loads(COMPANION.read_text())
    expected=file_digest(NATURAL)
    v0,v0_meta=read("P2-R4-natural-rom-v0-001",expected)
    q6,q6_meta=read("P2-R3-natural-rom-001",expected)
    if v0_meta["source"]!=ORIG or v0_meta["frozen_selection_sha256"]!=file_digest(COMPANION):
        raise ValueError("The original Q8 natural run differs from the companion deployment")
    if q6_meta["frozen_selection_sha256"]!=companion["source_selection_sha256"]:
        raise ValueError("The primary selected ROM natural result differs from the study selection")
    base,_=load(ORIG)
    current,_=load("P2-R3-fixed-rom-001")
    data=paired(base,current,v0,q6)
    quality=companion_quality(companion,q6_meta)
    save_json(out/"original_q8_comparison.json",dict(sources=[base["receipt"],current["receipt"],v0_meta,q6_meta],
                                                   primary_selection_sha256=file_digest(SELECTION),
                                                   companion_selection_sha256=file_digest(COMPANION),
                                                   results=data, independent_ifeval_companion=quality))
    lines=["# Original Q8 companion comparison","",
           "| Workload | Offered req/s | Q6 goodput | Original Q8 goodput | Paired median Q6/Q8 | 95% paired interval |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,arms in data.items():
        for a in arms:
            ratio=f"{a['ratio']:.3f}" if a["ratio"] is not None else "NA"
            env=f"[{a['ci'][0]:.3f}, {a['ci'][1]:.3f}]" if a["ci"] is not None else "NA"
            lines.append(f"| {name} | {a['rate']:.3f} | {a['candidate_goodput']:.2f} | {a['v0_goodput']:.2f} | {ratio} | {env} |")
    lines.extend(["","Fixed pairs use the same original prompts and arrival times. Natural pairs use the identical sealed panels "
                  "and ignore the extra quality-only trace for performance. The original Q8 configuration is an independent "
                  "companion control for the optimization and does not enter the final choice of the strongest peer engine.", ""])
    lines.extend(["## Strict IFEval companion", "",
                  f"Q6 passes {quality['q6_passed']}/{quality['n']} and original Q8 passes "
                  f"{quality['q8_passed']}/{quality['n']}. Q6 gains/losses "
                  f"{quality['gains']}/{quality['losses']} on the same independent requests. The paired point difference "
                  f"is {100*quality['delta']:+.2f} pp and the ancillary one-sided 95% lower bound is "
                  f"{100*quality['one_sided_95_lower']:+.2f} pp. The primary four-arm G4 analysis is unchanged.", ""])
    (out/"original_q8_companion_report.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()

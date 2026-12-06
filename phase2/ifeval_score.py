"""Audit strict public IFEval scores for bounded natural service completions."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys

from scipy.special import betaincinv
from tokenizers import Tokenizer

from benchmarks.next_sglang_inputs import MODEL
from benchmarks.paired_rom import file_digest, save_json, sha256
from phase2.independent_workload import PUBLIC_SHA256, SOURCE, REVISION


ROOT=Path("assets/phase2_data/ifeval-eval")
MARGIN=.02
ALPHA=.05
RUNS=Path("results/raw")


def evaluator():
    import langdetect
    import nltk
    code=ROOT/"instruction_following_eval"
    src=ROOT/"source_receipt.json"
    receipt=json.loads(src.read_text())
    if receipt["revision"]!=REVISION or file_digest(SOURCE)!=PUBLIC_SHA256:
        raise ValueError("The IFEval release differs from the original held-out manifest")
    for name,expected in receipt["sha256"].items():
        if file_digest(code/name)!=expected:
            raise ValueError(f"The public evaluator file differs at {name}")
    data=ROOT/"nltk_data"
    punkt=json.loads((data/"punkt_receipt.json").read_text())
    for name,expected in punkt["english"].items():
        if file_digest(data/"tokenizers"/"punkt_tab"/"english"/name)!=expected:
            raise ValueError(f"NLTK sentence data differs at {name}")
    nltk.data.path.insert(0,str(data.resolve()))
    langdetect.DetectorFactory.seed=0
    sys.path.insert(0,str(ROOT.resolve()))
    from instruction_following_eval import evaluation_main as module
    return module,dict(code=receipt,code_receipt_sha256=file_digest(src),
                       punkt=punkt,packages={p:version(p) for p in ("nltk","langdetect","immutabledict","absl-py")})


def grade(module, inp, response):
    random.seed(707311+inp.key)
    answer=module.test_instruction_following_strict(inp,{inp.prompt:response})
    return bool(answer.follow_all_instructions),[bool(a) for a in answer.follow_instruction_list]


def lower(n,gain,loss,comparisons):
    a=ALPHA/(2*comparisons)
    lo=betaincinv(gain,n-gain+1,a) if gain else 0.
    hi=betaincinv(loss+1,n-loss,1-a) if loss<n else 1.
    return float(lo-hi)


def predictions(run,by_key,tokenizer,module,trace_file,key_rate,freeze,selection_sha,family):
    path=RUNS/run/"natural_results.json"
    log=RUNS/run/"server.log"
    raw=json.loads(path.read_text())
    if (RUNS/run/"status").read_text().strip()!="passed" or file_digest(log)!=raw["server_log_sha256"]:
        raise ValueError(f"Incomplete or altered engine output: {run}")
    protocol=raw["protocol"]
    if (protocol.get("frozen_selection_sha256")!=selection_sha or protocol["source"]!=freeze["selected"][family]
            or protocol.get("source_fingerprints")!=freeze["deployment_fingerprints"][family]):
        raise ValueError(f"Quality arm {family} changes the frozen timed deployment")
    if file_digest(trace_file)!=protocol["trace_sha256"]:
        raise ValueError("Timing was collected on a different frozen arrival trace")
    scores={}
    traces=[t for t in raw["traces"] if t["requested_rate"]==key_rate]
    expected_panel_count=len(by_key)//64
    if len(traces)!=expected_panel_count:
        raise ValueError("All independent panels must be scored once at the frozen moderate load")
    for measured in traces:
        for row in measured["rows"]:
            key=int(row["problem"].split("/",1)[1])
            if key in scores or key not in by_key:
                raise ValueError(f"Unexpected or repeated prompt {key}")
            text=tokenizer.decode(row["output_ids"],skip_special_tokens=True) if row["failure"] is None else ""
            passed, per=grade(module,by_key[key],text)
            scores[key]=dict(passed=passed,per_instruction=per,output_tokens=len(row["output_ids"]),
                             failure=row["failure"],response_sha256=sha256(text.encode()))
    if set(scores)!=set(by_key):
        raise ValueError("At least one preregistered independent prompt is missing")
    return scores,dict(run=run,deployment=raw["protocol"]["source"],raw_sha256=file_digest(path))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom",nargs="?")
    p.add_argument("controls",nargs="*")
    p.add_argument("--trace",type=Path,default=RUNS/"P2-R3-holdout-arrivals-003"/"holdout_natural.json")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--selection",type=Path,default=RUNS/"P2-R3-serving-selection-001"/"serving_selection.json")
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    module,receipt=evaluator()
    cohort=json.loads(args.trace.read_text())
    chosen={x["source_key"]:x for x in cohort["selection"]}
    examples={e.key:e for e in module.read_prompt_list(SOURCE) if e.key in chosen}
    if set(examples)!=set(chosen):
        raise ValueError("The sealed panels and official scoring inputs differ")
    for key,e in examples.items():
        if sha256(e.prompt.encode())!=chosen[key]["text_sha256"]:
            raise ValueError(f"Official prompt changed at {key}")

    if args.preflight:
        exemplar="This is one English sentence. This sentence uses ten words today."
        results1={k:grade(module,e,exemplar) for k,e in examples.items()}
        results2={k:grade(module,e,exemplar) for k,e in examples.items()}
        if results1!=results2 or len(results1)!=len(chosen):
            raise ValueError("Pinned evaluator did not score all independent examples deterministically")
        save_json(out/"ifeval_preflight.json",dict(examples=len(examples),stable=True,receipt=receipt))
        print(f"Verified strict scoring and deterministic RNG for {len(examples)} sealed prompt IDs.",flush=True)
        return

    families=("native","dflash","eagle3")
    if (not args.rom or len(args.controls)!=len(families) or len(set([args.rom,*args.controls]))!=4):
        p.error("Supply the ROM run and distinct control runs in native, DFlash, EAGLE-3 order")
    freeze=json.loads(args.selection.read_text())
    selection_sha=file_digest(args.selection)
    tok=Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    rate=cohort["quality_rate"]
    rom,rom_receipt=predictions(args.rom,examples,tok,module,args.trace,rate,freeze,selection_sha,"rom")
    comparisons=[]
    answers={args.rom:rom}
    for family,run in zip(families,args.controls,strict=True):
        other,control=predictions(run,examples,tok,module,args.trace,rate,freeze,selection_sha,family)
        answers[run]=other
        c=Counter((other[k]["passed"],rom[k]["passed"]) for k in rom)
        n=len(rom)
        gain,loss=c[(False,True)],c[(True,False)]
        lo=lower(n,gain,loss,len(args.controls))
        comparisons.append(dict(control=control,family=family,panels=n//64,examples=n,rom_passed=c[(True,True)]+gain,
                                control_passed=c[(True,True)]+loss,gains=gain,losses=loss,delta=(gain-loss)/n,
                                familywise_one_sided_95_lower=lo,nominal_margin=MARGIN,
                                meets_bounded_endpoint=lo>=-MARGIN))
    save_json(out/"ifeval_paired_natural.json",
              dict(evaluator=receipt,source_sha256=PUBLIC_SHA256,trace_sha256=file_digest(args.trace),
                   offered_rate=rate,rom=rom_receipt,comparisons=comparisons,per_example=answers,
                   frozen_selection_sha256=selection_sha,
                   scope="Bounded service-embedded IFEval. Each distinct prompt is scored once at the "
                         "predeclared medium rate. Actual task score under the shared natural caps. "
                         "Strict prompt-level outcome; deterministic official source and seeded language detection. "
                         "One-sided familywise bound subtracts exact paired discordance marginal limits."))
    print(json.dumps(comparisons),flush=True)


if __name__=="__main__":
    main()

"""Use the pinned public IFEval scorer on an enlarged, matched natural-EOS panel."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json, sha256
from phase2.ifeval_score import MARGIN, PUBLIC_SHA256, SOURCE, evaluator, grade, lower
from phase3.ifeval_score import paired_scores
from phase3.openloop import CAPS, PHASE2_RATES, build_traces, resolve_model


VERSION="ROM-Spec-phase5-ifeval-expanded-v1"
PREVIOUS=Path("results/raw/P3-R3-holdout-002/phase3_natural_arrivals.json")
SEEDS=(508001,508013,508021,508033,508039,508049)
QUALITY_RATE=PHASE2_RATES[2]


def load(path):
    data=json.loads(path.read_text(encoding="utf-8"))
    selection=data["selection"]
    if (data["version"]!=VERSION or data["source_sha256"]!=PUBLIC_SHA256 or
        len(selection)!=384 or len({row["source_key"] for row in selection})!=384 or
        tuple(data["seeds"])!=SEEDS or data["rates"]!=[QUALITY_RATE] or
        data["traces"]!=build_traces(selection,[QUALITY_RATE],SEEDS)):
        raise ValueError("The matched 384-case strict IFEval panel changed")
    return data


def freeze(out):
    from transformers import AutoTokenizer
    from benchmarks.next_development_split import Exclusions

    if file_digest(SOURCE)!=PUBLIC_SHA256:
        raise ValueError("Pinned official quality inputs changed")
    published=[json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    original=json.loads(PREVIOUS.read_text(encoding="utf-8"))
    model=resolve_model()
    checksum=file_digest(model/"tokenizer.json")
    if checksum!=original["tokenizer_sha256"]:
        raise ValueError("Quality tokenization differs from the previous exact model")
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    dedup=Exclusions(tokenizer,())
    selected=[]
    rejected=Counter()
    for row in sorted(published,key=lambda r:sha256(f"{VERSION}/{r['key']}".encode())):
        raw=row["prompt"]
        reason=dedup.detect(raw)
        if reason:
            rejected[reason]+=1
            continue
        ids=tokenizer.apply_chat_template([dict(role="user",content=raw)],tokenize=True,
                                          add_generation_prompt=True,enable_thinking=False,return_dict=False)
        if len(ids)+max(CAPS)>1024:
            rejected["context_budget"]+=1
            continue
        key=row["key"]
        selected.append(dict(id=f"ifeval/{key}",source_key=key,input_ids=ids,text_sha256=sha256(raw.encode())))
        dedup.add(raw)
        if len(selected)==384:
            break
    result=dict(version=VERSION,source_sha256=PUBLIC_SHA256,tokenizer_sha256=checksum,previous_split_sha256=file_digest(PREVIOUS),
                seeds=SEEDS,rates=[QUALITY_RATE],quality_rate=QUALITY_RATE,context_cap=1024,obey_eos=True,smoke=False,
                ttft_slo_s=1.,tpot_slo_s=.080,selection=selected,rejected=rejected,
                prior_public_evaluation_count=len({r["source_key"] for r in original["selection"]}&
                                                  {r["source_key"] for r in selected}),
                scope="Expanded public quality endpoint, defined before candidate confirmation. Includes prior public "
                      "test cases but no prompt was eligible for the current trajectory training. "
                      "All 384 prompts occur exactly once under the middle offered rate and natural stops.")
    result["traces"]=build_traces(selected,[QUALITY_RATE],SEEDS)
    path=out/"ifeval384_arrivals.json"
    save_json(path,result)
    load(path)
    print(f"Sealed {len(selected)} matched IFEval tasks, SHA-256 {file_digest(path)}",flush=True)


def score(out,traces,runs,candidate=None,reference=None):
    from tokenizers import Tokenizer
    from phase3.serve_compare import aligned_result

    data=load(traces)
    tok_path=resolve_model()/"tokenizer.json"
    if file_digest(tok_path)!=data["tokenizer_sha256"]:
        raise ValueError("The evaluation tokenizer does not match the generation panel")
    tokenizer=Tokenizer.from_file(str(tok_path))
    grader,grade_receipt=evaluator()
    original={r.key:r for r in grader.read_prompt_list(SOURCE)}
    eligible={r["source_key"]:r for r in data["selection"]}
    results,receipts={},{}
    for spec in runs:
        arm,path=spec.split("=",1)
        if arm in results:
            raise ValueError(f"Repeated quality arm {arm}")
        path = Path(path)
        if (path.parent / "status").read_text().strip() != "passed":
            raise ValueError(f"Unfinished strict quality generation for {arm}")
        records,receipts[arm]=aligned_result(path,arm,data["traces"],file_digest(traces),"natural")
        values={}
        for trace in records.values():
            for row in trace["rows"]:
                key=int(row["problem"].split("/")[1])
                task=original[key]
                if key in values or eligible[key]["text_sha256"]!=sha256(task.prompt.encode()):
                    raise ValueError("A scored instruction does not match the frozen source row")
                output=tokenizer.decode(row["output_ids"],skip_special_tokens=True) if not row["failure"] else ""
                passed,detail=grade(grader,task,output)
                values[key]=dict(passed=passed,instructions=detail,output_sha256=sha256(output.encode()),
                                 failed_generation=row["failure"] is not None)
        if values.keys()!=eligible.keys():
            raise ValueError("Incomplete strict quality run")
        results[arm]=values
    if candidate:
        orientation = {"candidate": candidate}
        comparisons = {arm: paired_scores(results[candidate], values, MARGIN, lower, len(results)-1)
                       for arm, values in results.items() if arm != candidate}
    else:
        orientation = {"reference": reference}
        comparisons = {arm: paired_scores(values, results[reference], MARGIN, lower, len(results)-1)
                       for arm, values in results.items() if arm != reference}
    if not comparisons or len({json.dumps(r["runtime"],sort_keys=True) for r in receipts.values()})!=1:
        raise ValueError("Quality comparisons must use the same engine, target, precision and context budget")
    save_json(out/"ifeval_paired.json",dict(**orientation,scope=data["scope"],endpoints=comparisons,
            grader=grade_receipt,receipts=receipts,per_example=results,trace_sha256=file_digest(traces)))
    print(json.dumps(comparisons),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("freeze")
    scorer=sub.add_parser("score")
    scorer.add_argument("--traces",required=True,type=Path)
    orientation = scorer.add_mutually_exclusive_group(required=True)
    orientation.add_argument("--candidate")
    orientation.add_argument("--reference")
    scorer.add_argument("runs",nargs="+")
    args=parser.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    if args.command=="freeze":
        freeze(out)
    else:
        score(out,args.traces,args.runs,args.candidate,args.reference)


if __name__=="__main__":
    main()

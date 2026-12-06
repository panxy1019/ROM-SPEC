"""Run the full public GSM8K and HumanEval quality suites through the frozen SGLang deployment."""

import argparse
import gzip
import http.client
import json
import os
from pathlib import Path
import subprocess

from benchmarks.downstream import (DATASETS, SOURCES, answer_number, prompts_only, solution_source,
                                   source_rows, task_id)
from benchmarks.paired_rom import file_digest, save_json


OVERLAY=Path("external/sglang-v0.5.12-dspark")
BATCH=16
OUTPUT=1024
CONTEXT=4096
VERSION="ROM-Spec-phase5-public-benchmarks-v1"


def complete(port,requests,maximum=OUTPUT):
    payload=dict(input_ids=[row["input_ids"] for row in requests],rid=[row["id"] for row in requests],
                 stream=False,sampling_params=dict(temperature=0.,ignore_eos=False,max_new_tokens=maximum))
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=180)
    try:
        conn.request("POST","/generate",body=json.dumps(payload),headers={"Content-Type":"application/json"})
        reply=conn.getresponse()
        result=reply.read()
        if reply.status!=200:
            raise ValueError(f"Public benchmark generation returned HTTP {reply.status}: {result[:500]!r}")
    finally:
        conn.close()
    rows=json.loads(result)
    for raw,expected in zip(rows,requests,strict=True):
        info=raw["meta_info"]
        if (info["id"]!=expected["id"] or not 1<=len(raw["output_ids"])<=maximum or
            info["finish_reason"]["type"] not in ("stop","length")):
            raise ValueError("The server changed the exact public evaluation input or output contract")
    return rows


def generate(args,out):
    from transformers import AutoTokenizer
    from benchmarks import next_sglang_smoke as engine
    from phase3.serving_deployment import configured, set_option
    from phase4 import deployment
    from phase4.corpus import TARGET
    from phase5 import adaptive, dspark_deployment, eagle_official, eagle_serving, target_graph

    port=engine.port_number()
    argv,env,receipt=configured(args.family,port,out,checkpoint=args.checkpoint,overlay=OVERLAY)
    deployment.configure(argv,env,receipt,args,out)
    for adapter in (dspark_deployment,eagle_official,eagle_serving):
        adapter.configure(args.family,argv,env,receipt,args)
    adaptive.configure(args.family,argv,env,receipt,args)
    target_graph.configure(args.family,argv,env,receipt,args)
    set_option(argv,"--context-length",CONTEXT)
    tokenizer=AutoTokenizer.from_pretrained(TARGET,local_files_only=True)
    cohorts={}
    for data in DATASETS:
        tasks=prompts_only(data,SOURCES[data][1])
        ids=tokenizer.apply_chat_template([[dict(role="user",content=text)] for _,text in tasks],tokenize=True,
                                          add_generation_prompt=True,enable_thinking=False,return_dict=False)
        if any(len(x)+OUTPUT>CONTEXT for x in ids):
            raise ValueError("A full public task exceeds the uniform natural-EOS context cap")
        cohorts[data]=[dict(id=key,input_ids=encoded) for (key,_),encoded in zip(tasks,ids,strict=True)]
    run_protocol=dict(version=VERSION,datasets=DATASETS,batch=BATCH,output=OUTPUT,context=CONTEXT,scope="greedy-natural-eos",
                      evaluator_source_sha256={name:SOURCES[name][2] for name in DATASETS},
                      tokenization_sha256=file_digest(TARGET/"tokenizer.json"),family=args.family,argv=argv,
                      checkpoint=receipt)
    save_json(out/"quality_protocol.json",run_protocol)
    log=out/"server.log"
    output=out/"quality_completions.jsonl.gz"
    with log.open("x") as serverlog, gzip.open(output,"xt",encoding="utf-8") as raw:
        process=subprocess.Popen(argv,env=env,stdout=serverlog,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            engine.wait_ready(process,port,480)
            for width in (1,2,4,8,16):
                warm=[{**r,"id":f"p5-warm-{width}-{i}"} for i,r in enumerate(cohorts["gsm8k"][:width])]
                complete(port,warm,12)
            for name in cohorts:
                rows=cohorts[name]
                for start in range(0,len(rows),BATCH):
                    batch=rows[start:start+BATCH]
                    responses=complete(port,batch)
                    for request,item in zip(batch,responses,strict=True):
                        raw.write(json.dumps(dict(dataset=name,id=request["id"],finish=item["meta_info"]["finish_reason"],
                                                  output_ids=item["output_ids"],prompt_tokens=len(request["input_ids"])),
                                               separators=(",",":"))+"\n")
                    if start % (BATCH*8)==0:
                        raw.flush()
                        print(f"{name} {min(start+BATCH,len(rows))}/{len(rows)} completed",flush=True)
        finally:
            engine.stop_server(process)
            deployment.finish_audit(env,out)
            adaptive.finish(env,out)
    save_json(out/"quality_generation.json",dict(artifacts={path.name:file_digest(path) for path in
              (output,log,out/"quality_protocol.json")},cases={name:len(rows) for name,rows in cohorts.items()}))


def isolated_code():
    from benchmarks.downstream import HumanEvalScorer
    import sys

    rows=json.load(sys.stdin)
    official={r["task_id"]:r for r in source_rows("humaneval")}
    sandbox=HumanEvalScorer()
    result={}
    for i,(key,solutions) in enumerate(rows.items()):
        result[key]=[sandbox.evaluate(official[key],source) for source in solutions]
        if (i+1)%16==0:
            print(f"{i+1} public code tasks scored in the existing pinned WASI runner",file=sys.stderr,flush=True)
    json.dump(result,sys.stdout)


def quality_runtime(protocol):
    argv = protocol["argv"]
    flags = ("--model-path", "--dtype", "--context-length", "--mem-fraction-static",
             "--max-running-requests", "--attention-backend", "--sampling-backend")
    return protocol["checkpoint"]["source_overlay"], tuple(argv[argv.index(flag) + 1] for flag in flags)


def grade_runs(runs,scorer):
    from tokenizers import Tokenizer
    from phase4.corpus import TARGET

    tokenizer=Tokenizer.from_file(str(TARGET/"tokenizer.json"))
    original={name:{task_id(name,index,row):row for index,row in enumerate(source_rows(name))} for name in DATASETS}
    result,receipts={},{}
    code={}
    for spec in runs:
        arm,location=spec.split("=",1)
        path=Path(location)
        if arm in result or (path/"status").read_text().strip()!="passed":
            raise ValueError("Supply unique completed official public quality runs")
        run=json.loads((path/"quality_generation.json").read_text())
        if any(file_digest(path/file)!=sha for file,sha in run["artifacts"].items()):
            raise ValueError(f"Altered test artifact for {arm}")
        protocol=json.loads((path/"quality_protocol.json").read_text())
        if (protocol["version"],protocol["batch"],protocol["context"],protocol["output"],
            protocol["tokenization_sha256"])!=(VERSION,BATCH,CONTEXT,OUTPUT,file_digest(TARGET/"tokenizer.json")):
            raise ValueError("Incompatible official task scoring protocol")
        if protocol["evaluator_source_sha256"] != {name: SOURCES[name][2] for name in DATASETS}:
            raise ValueError("Changed pinned public quality tasks")
        receipts[arm]=protocol
        entry=dict(gsm8k={},humaneval={})
        with gzip.open(path/"quality_completions.jsonl.gz","rt",encoding="utf-8") as stream:
            for row in map(json.loads,stream):
                name,key=row["dataset"],row["id"]
                task=original[name][key]
                response=tokenizer.decode(row["output_ids"],skip_special_tokens=True)
                if key in entry[name]:
                    raise ValueError(f"Duplicate outcome {key} in {arm}")
                if name=="gsm8k":
                    expect=answer_number(task["answer"])
                    if expect is None:
                        raise ValueError("Missing official reference number")
                    entry[name][key]=dict(passed=answer_number(response)==expect,tokens=len(row["output_ids"]))
                else:
                    solutions=code.setdefault(key,[])
                    source=solution_source(response)
                    if source not in solutions:
                        solutions.append(source)
                    entry[name][key]=dict(index=solutions.index(source),tokens=len(row["output_ids"]))
        if any(entry[name].keys()!=original[name].keys() for name in DATASETS):
            raise ValueError("All official rows must receive a completion")
        result[arm]=entry
    if len({quality_runtime(receipt) for receipt in receipts.values()}) != 1:
        raise ValueError("Public quality comparisons require the same frozen target, runtime and resource limits")
    executable=scorer.absolute()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    # Execute the virtual-environment entry point so its isolated WASI dependencies stay available.
    process=subprocess.run([str(executable),"-m","phase5.task_quality","code"],
                           input=json.dumps(code),text=True,stdout=subprocess.PIPE,check=True)
    graded=json.loads(process.stdout)
    for arm,entry in result.items():
        for key,row in entry["humaneval"].items():
            exact=graded[key][row.pop("index")]
            row.update(status=exact,passed=exact=="passed")
    return result,receipts


def score(args,out):
    from phase2.ifeval_score import MARGIN, lower
    from phase3.ifeval_score import paired_scores

    result,receipts=grade_runs(args.runs,args.scorer)
    family=2*(len(result)-1)
    comparison={name:{arm:paired_scores(result[args.candidate][name],scores[name],MARGIN,lower,family)
                 for arm,scores in result.items() if arm!=args.candidate} for name in DATASETS}
    if not family:
        raise ValueError("At least one strong comparison is required for quality")
    save_json(out/"public_quality_paired.json",dict(candidate=args.candidate,scope="full pinned GSM8K/HumanEval",
              scoring="Published strict GSM numeric marker and official HumanEval pass@1 via PyEryx WASI",
              results=comparison,receipts=receipts,outcomes=result))
    print(json.dumps(comparison),flush=True)


def reference(args,out):
    result,receipts=grade_runs([args.run],args.scorer)
    arm,outcomes=next(iter(result.items()))
    totals={name:dict(correct=sum(row["passed"] for row in rows.values()),cases=len(rows))
            for name,rows in outcomes.items()}
    save_json(out/"public_quality_reference.json",
              dict(arm=arm,totals=totals,scope="absolute baseline scores on the full pinned GSM8K and HumanEval",
                   receipt=receipts[arm],outcomes=outcomes))
    print(arm,totals,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("code")
    run=sub.add_parser("run")
    run.add_argument("family",choices=("native","rom","dflash","eagle3","dspark"))
    run.add_argument("--checkpoint",type=Path)
    from phase4.deployment import add_flags
    from phase5 import adaptive, dspark_deployment, eagle_official, eagle_serving, target_graph

    add_flags(run)
    for module in (adaptive,dspark_deployment,eagle_official,eagle_serving,target_graph):
        module.add_flags(run)
    qualified=sub.add_parser("score")
    qualified.add_argument("--candidate",required=True)
    qualified.add_argument("--scorer",required=True,type=Path)
    qualified.add_argument("runs",nargs="+")
    baseline=sub.add_parser("reference")
    baseline.add_argument("--scorer",required=True,type=Path)
    baseline.add_argument("run",metavar="ARM=DIRECTORY")
    args=parser.parse_args()
    if args.command=="code":
        isolated_code()
    elif args.command=="run":
        generate(args,Path(os.environ["ROM_NEXT_RUN"]))
    elif args.command=="reference":
        reference(args,Path(os.environ["ROM_NEXT_RUN"]))
    else:
        score(args,Path(os.environ["ROM_NEXT_RUN"]))


if __name__=="__main__":
    if os.sys.argv[1:]==["code"]:
        isolated_code()
    else:
        main()

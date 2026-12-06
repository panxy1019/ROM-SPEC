"""Exercise natural EOS, explicit stop token and output limit on the trained SGLang worker."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from tokenizers import Tokenizer

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_g0 import EOS_QUESTIONS, completion, request
from phase3.serving_deployment import configured
from phase4.deployment import add_flags, configure, finish_audit


def row_for(port,r):
    return completion(port,[r])["rows"][0]


def stop_case(port,tokenizer,eos):
    examined=[]
    for j,query in enumerate(EOS_QUESTIONS):
        template=(f"<|im_start|>user\n{query}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids=tokenizer.encode(template,add_special_tokens=False).ids
        original=row_for(port,request(f"v3-eos-discover-{j}",ids,32))
        emitted=original["output_ids"]
        i=next((i for i,t in enumerate(emitted) if t in eos),None)
        examined.append(dict(query=query,input_ids=ids,uncut=original,next_eos=i))
        if i is None or i<1:
            continue
        final=row_for(port,request(f"v3-eos-actual-{j}",ids,32,expect_eos=True))
        reason=final["meta_info"]["finish_reason"]
        if final["output_ids"]==emitted[:i+1] and reason==dict(type="stop",matched=emitted[i]):
            if final["meta_info"]["spec_verify_ct"]<1:
                continue
            return dict(case="eos",reference=original,observed=final,examined=examined)
    raise ValueError("Same-prefix natural EOS and its terminal token were not both witnessed")


def boundary(port,ids,eos):
    original=row_for(port,request("v3-length-discover",ids,32))
    tokens=original["output_ids"]
    target=next((i for i,v in enumerate(tokens[1:24],1) if v not in eos and v not in tokens[:i]),None)
    if target is None or any(v in eos for v in tokens[:target+1]):
        raise ValueError("The ordinary development prompt cannot reliably exercise decode-time stop")
    limited=row_for(port,request("v3-limit-actual",ids,3))
    terminal=limited["meta_info"]["finish_reason"]
    if terminal.get("type")!="length" or limited["output_ids"]!=tokens[:3]:
        raise ValueError("Output cap differs from the exact same verified prefix")
    requested=request("v3-stop-actual",ids,32,stop=tokens[target])
    stopped=row_for(port,requested)
    reason=stopped["meta_info"]["finish_reason"]
    if stopped["output_ids"]!=tokens[:target+1] or reason!=dict(type="stop",matched=tokens[target]):
        raise ValueError("Actual stop retained the wrong terminal token")
    if min(limited["meta_info"]["spec_verify_ct"],stopped["meta_info"]["spec_verify_ct"])<1:
        raise ValueError("The boundary did not exercise decode-time target commit")
    return dict(reference=original,max_tokens=limited,requested_stop=requested,explicit_stop=stopped)


def cache_qualification(audit):
    active={}
    count=Counter()
    for line in audit.open():
        x=json.loads(line)
        event=x["event"]
        key=x["slot"],x["generation"]
        count[event]+=1
        if event=="prefill":
            if key in active:
                raise ValueError("Duplicated live cache lease")
            active[key]=x["rid"]
        elif event=="commit":
            if x["rid"]!=active[key]:
                raise ValueError("Stop check leaked a committed row across owners")
        elif event=="free":
            if x["rid"]!=active.pop(key):
                raise ValueError("A stop released the wrong cache")
    if active or count["prefill"]!=count["free"] or count["commit"]<1:
        raise ValueError("Boundary cases did not drain request-owned caches")
    return dict(count)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overlay",type=Path,required=True)
    add_flags(p)
    args=p.parse_args()
    if not args.v3_checkpoint:
        p.error("Use the selected fully trained checkpoint")
    args.v3_audit=True
    out=Path(os.environ["ROM_NEXT_RUN"])
    port=engine.port_number()
    argv,env,receipt=configured("rom",port,out,overlay=args.overlay)
    configure(argv,env,receipt,args,out)
    tokenizer=Tokenizer.from_file(str(engine.MODEL/"tokenizer.json"))
    eos=set(json.loads((engine.MODEL/"generation_config.json").read_text())["eos_token_id"])
    prompt=json.loads(engine.INPUTS.read_text())["prompts"][0]["input_ids"]
    with (out/"server.log").open("x") as handle:
        proc=subprocess.Popen(argv,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            engine.wait_ready(proc,port,480)
            checked=dict(natural_eos=stop_case(port,tokenizer,eos),explicit=boundary(port,prompt,eos))
        finally:
            engine.stop_server(proc)
            finish_audit(env,out)
    checked.update(deployment=receipt,cache=cache_qualification(out/"rom_v3_cache.jsonl"),
                   scope="Trained BF16 drafter, actual full-verifier EOS and explicit token stop. Audit is enabled.")
    log=out/"drafter_graph.jsonl"
    if '"first_replay"' not in log.read_text():
        raise ValueError("The trained proposal graph did not participate in the boundary check")
    checked["server_log_sha256"]=file_digest(out/"server.log")
    save_json(out/"stopping.json",checked)
    print("Qualified natural EOS, explicit stop and output length",checked["cache"],flush=True)


if __name__=="__main__":
    main()

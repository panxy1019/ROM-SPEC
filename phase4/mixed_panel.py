"""Seal natural-EOS traffic drawn from four prompt-disjoint confirmation domains."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase3.openloop import PHASE2_RATES, build_traces


VERSION="ROM-Spec-phase4-mixed-natural-v1"
CORPUS=Path("results/raw/P4-R0-D1-corpus-001/corpus.jsonl")
DOMAINS=("math","code","qa","instruction")
RATES=tuple(PHASE2_RATES[i] for i in (0,2,4))
SEEDS=(420119,420167,420221)
PER_DOMAIN_BLOCK=8


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def freeze(source):
    received=file_digest(source)
    seal=json.loads((source.parent/"corpus_receipt.json").read_text(encoding="utf-8"))
    if received!=seal["corpus_sha256"]:
        raise ValueError("Mixed tasks must come from the original frozen prompt corpus")
    corpus=rows(source)
    seen={x["document"] for x in corpus if x["split"]!="confirm"}
    selected=[]
    for i,_ in enumerate(SEEDS):
        for domain in DOMAINS:
            remaining=sorted((x for x in corpus if x["split"]=="confirm" and x["domain"]==domain),
                key=lambda x:sha256(f"{VERSION}/{i}/{domain}/{x['id']}".encode()).digest())
            started=len(selected)
            for row in remaining:
                if row["document"] in seen or len(row["input_ids"])+512>1024:
                    continue
                selected.append(dict(id=f"p4-mix/{domain}/{row['id']}",domain=domain,
                                     document=row["document"],source_id=row["id"],input_ids=row["input_ids"]))
                seen.add(row["document"])
                if len(selected)-started==PER_DOMAIN_BLOCK:
                    break
            if len(selected)-started!=PER_DOMAIN_BLOCK:
                raise ValueError(f"Not enough independent {domain} tasks in block {i}")
    return dict(version=VERSION,smoke=False,source_path=str(source),corpus_sha256=received,
                tokenizer_sha256=seal["tokenizer_sha256"],selection=selected,
                seeds=list(SEEDS),rates=list(RATES),context_cap=1024,obey_eos=True,
                ttft_slo_s=1.,tpot_slo_s=.080,traces=build_traces(selected,RATES,SEEDS),
                scope="Three independent 32-task blocks. Each has eight math, code, QA and instruction prompts. Natural EOS with fixed per-prompt caps.")


def load(path):
    data=json.loads(path.read_text(encoding="utf-8"))
    if data!=freeze(Path(data["source_path"])):
        raise ValueError("Mixed arrivals differ from the sealed independent panel")
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=CORPUS)
    args=p.parse_args()
    path=Path(os.environ["ROM_NEXT_RUN"])/"mixed_arrivals.json"
    save_json(path,freeze(args.corpus))
    print(f"Sealed {len(load(path)['selection'])} mixed prompts and SHA-256 {file_digest(path)}",flush=True)


if __name__=="__main__":
    main()

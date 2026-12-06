"""Freeze real long-range function-signature tasks from held-out source documents."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from benchmarks.paired_rom import file_digest, save_json
from phase4.context_panel import CONTEXT_CAP, LENGTHS
from phase4.corpus import TARGET


VERSION="ROM-Spec-v4-source-dependency-v1"
CORPUS=Path("results/raw/P5-R0-D20-corpus-002/corpus.jsonl")
MARKER="ROM_SOURCE_SLOT_916221"


def validate(data):
    if (data["version"],data["context_limit"],list(data["lengths"]))!=(VERSION,CONTEXT_CAP,list(LENGTHS)):
        raise ValueError("Unexpected source-dependency protocol")
    rows=data["selection"]
    if len({r["document"] for r in rows})!=len(rows):
        raise ValueError("Each long-range task needs an independent parent file")
    for row in rows:
        if (set(row["contexts"])!={str(n) for n in LENGTHS} or
            any(len(row["contexts"][str(n)])!=n for n in LENGTHS) or
            not 0 < row["signature_end"] < LENGTHS[0]):
            raise ValueError(f"Long-range dependency is outside the expected prompt for {row['id']}")
    return data


def load(path):
    return validate(json.loads(path.read_text(encoding="utf-8")))


def tasks(documents,sources,tokenizer,split):
    observed=sorted(documents,key=lambda x:sha256(f"{VERSION}/{split}/{x}".encode()).digest())
    for document in observed:
        origin,relative=document.split("/",1)
        if origin not in sources:
            continue
        record=sources[origin]
        path=Path(record["root"])/relative
        digest=record["sources"].get(relative)
        if not digest or file_digest(path)!=digest:
            raise ValueError(f"Source digest differs from the shared corpus for {document}")
        source=path.read_text(encoding="utf-8")
        module=ast.parse(source,filename=str(path))
        lines=source.splitlines(keepends=True)
        functions=[node for node in module.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))]
        for node in functions:
            params=(node.args.posonlyargs+node.args.args+node.args.kwonlyargs)
            answer=[x.arg for x in params]
            if (len(answer)<2 or len(answer)>9 or len(lines)-node.lineno<450 or len(node.body)==0
                or node.args.vararg or node.args.kwarg or node.body[0].lineno>node.lineno+20):
                continue
            query=("Python source excerpt:\n"
                   f"{MARKER}\n\n"
                   f"Read the signature of {node.name} near the start of the excerpt. "
                   "Return exactly a JSON array of its parameter names in declaration order. "
                   "Omit default values and annotations. Use the signature in the excerpt.")
            rendered=tokenizer.apply_chat_template([dict(role="user",content=query)],tokenize=False,
                                                   enable_thinking=False,add_generation_prompt=True)
            prefix,suffix=(tokenizer.encode(x,add_special_tokens=False) for x in rendered.split(MARKER))
            # The reference starts at the real declaration. All intervening tokens are original source.
            excerpt="".join(lines[node.lineno-1:])
            original=tokenizer.encode(excerpt,add_special_tokens=False)
            header="".join(lines[node.lineno-1:node.body[0].lineno-1])
            signature_end=len(prefix)+len(tokenizer.encode(header,add_special_tokens=False))
            keep=max(LENGTHS)-len(prefix)-len(suffix)
            if len(original)<keep or signature_end>280 or set(tokenizer.all_special_ids).intersection(original[:keep]):
                continue
            contexts={str(n):prefix+original[:n-len(prefix)-len(suffix)]+suffix for n in LENGTHS}
            yield dict(id=f"p5-reference/{document}:{node.lineno}",document=document,source_sha256=digest,
                       domain="code",function=node.name,answer=answer,signature_end=signature_end,contexts=contexts)
            break


def exact_answer(text,expected):
    matches=re.findall(r'\[[^\[\]\n]{1,300}\]',text)
    try:
        return bool(matches) and json.loads(matches[0])==expected
    except ValueError:
        return False


def main():
    from transformers import AutoTokenizer

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=CORPUS)
    p.add_argument("--exclude",type=Path,help="Exclude parents used in natural mixed-service arrivals")
    p.add_argument("--per-split",type=int,default=16)
    args=p.parse_args()
    digest=file_digest(args.corpus)
    receipt=json.loads(args.corpus.with_name("corpus_receipt.json").read_text(encoding="utf-8"))
    if digest!=receipt["corpus_sha256"]:
        raise ValueError("The frozen source pool changed")
    excluded=set()
    if args.exclude:
        excluded={r["document"] for r in json.loads(args.exclude.read_text(encoding="utf-8"))["selection"]}
    tokenizer=AutoTokenizer.from_pretrained(TARGET,local_files_only=True)
    documents={"train":set(),"dev":set(),"confirm":set()}
    with args.corpus.open(encoding="utf-8") as stream:
        for row in map(json.loads,stream):
            if row["domain"]=="code":
                documents[row["split"]].add(row["document"])
    out=Path(os.environ["ROM_NEXT_RUN"])
    for split in ("dev","confirm"):
        independent=documents[split]-documents["train"]-excluded
        other="confirm" if split=="dev" else "dev"
        if independent.intersection(documents[other]):
            raise ValueError("A code file is shared by development and confirmation")
        selected=[]
        for task in tasks(independent,receipt["installed_code"],tokenizer,split):
            selected.append(task)
            if len(selected)==args.per_split:
                break
        if len(selected)!=args.per_split:
            raise ValueError(f"Only {len(selected)} independent source tasks for {split}")
        data=dict(version=VERSION,split=split,context_limit=CONTEXT_CAP,lengths=LENGTHS,selection=selected,
                  corpus_sha256=digest,exclusion_sha256=file_digest(args.exclude) if args.exclude else None,
                  tokenizer_sha256=receipt["tokenizer_sha256"],
                  scope="Each exact-length context starts at the same real signature, then uses an increasing contiguous "
                        "source excerpt and a fixed final question. Each source parent is held apart from training.")
        path=out/f"source_context_{split}.json"
        save_json(path,validate(data))
        print(f"{split}: {len(selected)} separate code documents, SHA-256 {file_digest(path)}",flush=True)


if __name__=="__main__":
    main()

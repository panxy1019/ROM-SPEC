"""Create the immutable raw-data checksum index used by the Phase IV release."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json


ROOT=Path("results/raw")
SOURCES=(
    ("D1-core",ROOT/"P4-R0-D1-generate-001",ROOT/"P4-R1-D1-bank-core-001"),
    ("D1-rest",ROOT/"P4-R1-D1-generate-rest-001",ROOT/"P4-R1-D1-bank-rest-001"),
    ("D1L",ROOT/"P4-R2-D1L-generate-001",ROOT/"P4-R2-D1L-bank-001"),
)
CORPORA=(ROOT/"P4-R0-D1-corpus-001",ROOT/"P4-R2-D1L-corpus-001")


def document(path,digest=None):
    actual=file_digest(path)
    if digest and actual!=digest:
        raise ValueError(f"Raw artifact digest changed at {path}")
    return dict(path=str(path),sha256=actual,bytes=path.stat().st_size)


def corpus(parent,disjoint):
    path=parent/"corpus.jsonl"
    provenance=json.loads((parent/"corpus_receipt.json").read_text())
    receipt=document(path,provenance["corpus_sha256"])
    found=Counter()
    seen=set()
    for line in path.open(encoding="utf-8"):
        row=json.loads(line)
        if row["id"] in seen:
            raise ValueError(f"Repeated prompt ID: {row['id']}")
        seen.add(row["id"])
        d=(row["id"],row["document"],row["token_sha256"])
        for key,value in enumerate(d):
            k=str(key),value
            old=disjoint.setdefault(k,(str(parent),row["split"]))
            if old!=(str(parent),row["split"]):
                raise ValueError(f"Shared prompt/document between independent groups at {row['id']}")
        found[row["split"]]+=1
    return dict(corpus=receipt, counts=dict(found), publisher=provenance)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    out_data=dict(bases={},corpora={},slices={})
    disjoint={}
    for p in CORPORA:
        out_data["corpora"][p.name]=corpus(p,disjoint)
    counts=Counter()
    expected_corpus={v["corpus"]["sha256"] for v in out_data["corpora"].values()}
    for name,g,f in SOURCES:
        stats=json.loads((g/"generation_receipt.json").read_text())
        manifest=json.loads((f/"bank_manifest.json").read_text())
        expected_raw={row["sha256"] for row in manifest["inputs"]}
        if stats["corpus_sha256"] not in expected_corpus or stats["generated_sha256"] not in expected_raw:
            raise ValueError(f"Teacher bank was not extracted from indexed observed tokens: {name}")
        basis=Path(manifest["basis_path"])
        h=manifest["basis_sha256"]
        if h not in out_data["bases"]:
            out_data["bases"][h]=document(basis,h)
        slices=dict(counts=manifest["counts"],generated=document(g/"trajectories.jsonl",stats["generated_sha256"]),
                    generation_receipt=document(g/"generation_receipt.json"),
                    teacher_manifest=document(f/"bank_manifest.json"),basis_sha256=h,shards=[])
        for row in manifest["files"]:
            path=f/row["file"]
            art=document(path)
            if art["bytes"]!=row["bytes"]:
                raise ValueError(f"Truncated feature shard: {path}")
            slices["shards"].append(art | dict(split=row["split"],prompts=row["prompts"],rows=row["rows"]))
        print(name,len(slices["shards"]),"SHA-256 files",flush=True)
        out_data["slices"][name]=slices
        counts.update(manifest["counts"])
    if (counts["train_prompts"],counts["dev_prompts"],counts["confirm_prompts"])!=(9700,288,512):
        raise ValueError("Observed immutable volumes differ from the two sealed corpus protocols")
    out_data["verified_counts"]=dict(counts)
    save_json(out/"raw_data_sha256.json",out_data)
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    main()

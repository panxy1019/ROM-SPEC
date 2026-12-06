"""Seal 32 distinct confirmation prompts for actual 128- and 1,024-token timing."""

from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.mixed_panel import DOMAINS, rows


VERSION="ROM-Spec-phase5-fixed-confirmation-v1"
CORPUS=Path("results/raw/P5-R0-D20-corpus-002/corpus.jsonl")
MIXED=Path("results/raw/P5-R2-mixed-panel-001/mixed_arrivals.json")
FAR=Path("results/raw/P5-R2-source-context-002/source_context_confirm.json")


def freeze():
    seal=json.loads(CORPUS.with_name("corpus_receipt.json").read_text(encoding="utf-8"))
    checked=file_digest(CORPUS)
    if seal["corpus_sha256"]!=checked:
        raise ValueError("The fixed independent panel needs the frozen D20 corpus")
    all_rows=rows(CORPUS)
    occupied={x["document"] for x in all_rows if x["split"]!="confirm"}
    for manifest in (MIXED,FAR):
        occupied.update(x["document"] for x in json.loads(manifest.read_text(encoding="utf-8"))["selection"])
    candidates=defaultdict(list)
    for row in all_rows:
        if row["split"]=="confirm" and row["document"] not in occupied and 0<len(row["input_ids"])<=1024:
            candidates[row["domain"]].append(row)
    groups={}
    for name in DOMAINS:
        group=[]
        for row in sorted(candidates[name],key=lambda x:sha256(f"{VERSION}/{x['id']}".encode()).digest()):
            if row["document"] in occupied:
                continue
            occupied.add(row["document"])
            group.append(dict(id=f"p5-fixed/{row['id']}",input_ids=row["input_ids"],domain=name,
                              document=row["document"],source_id=row["id"]))
            if len(group)==8:
                break
        if len(group)!=8:
            raise ValueError(f"Too few independent fixed-horizon {name} prompts")
        groups[name]=group
    selection=[groups[name][i] for i in range(8) for name in DOMAINS]
    return dict(version=VERSION,selection=selection,context_limit=2048,corpus_sha256=checked,
                other_panels={str(path):file_digest(path) for path in (MIXED,FAR)},
                scope="32 independent questions from four domains, each ≤1024 input tokens. "
                      "Each batch group is the resampling unit and B16 has two distinct groups.")


def load(path):
    manifest=json.loads(path.read_text(encoding="utf-8"))
    if manifest!=freeze():
        raise ValueError("Fixed long-horizon test differs from the sealed independent cohort")
    return manifest["selection"]


if __name__=="__main__":
    path=Path(os.environ["ROM_NEXT_RUN"])/"fixed_confirm.json"
    save_json(path,freeze())
    print(f"Sealed {len(load(path))} distinct timing prompts with SHA-256 {file_digest(path)}",flush=True)

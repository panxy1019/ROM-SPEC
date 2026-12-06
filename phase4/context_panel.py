"""Seal a fixed-length diagnostic using independent continuations as reference text."""

import json
import os
from hashlib import sha256
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.corpus import TARGET
from phase4.mixed_panel import DOMAINS


VERSION = "ROM-Spec-phase4-controlled-context-v1"
LENGTHS = (512, 2048, 8192)
CONTEXT_CAP = 9216
GENERATED = Path("results/raw/P4-R1-D1-generate-rest-001/trajectories.jsonl")
MIXED = Path("results/raw/P4-R3-mixed-panel-001/mixed_arrivals.json")


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["version"], data["context_limit"], data["lengths"]) != (VERSION, CONTEXT_CAP, list(LENGTHS)):
        raise ValueError("Unexpected controlled-context protocol")
    rows = data["selection"]
    if [r["domain"] for r in rows] != list(DOMAINS):
        raise ValueError("The context protocol needs one prompt in each sealed domain")
    for row in rows:
        if any(len(row["contexts"][str(n)]) != n for n in LENGTHS):
            raise ValueError(f"Incorrect context size at {row['id']}")
    return data


def main():
    from transformers import AutoTokenizer

    source = json.loads((GENERATED.parent/"generation_receipt.json").read_text(encoding="utf-8"))
    if source["generated_sha256"] != file_digest(GENERATED):
        raise ValueError("The source trajectory file changed")
    mixed = json.loads(MIXED.read_text(encoding="utf-8"))
    excluded = {r["document"] for r in mixed["selection"]}
    if source["corpus_sha256"] != mixed["corpus_sha256"]:
        raise ValueError("The trajectory and natural-task provenance must match")
    tok = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    special = set(tok.all_special_ids)
    placeholder = "ROM_REFERENCE_TEXT_420857"
    message = f"Reference excerpts:\n{placeholder}\n\nSummarize two concrete ideas from the excerpts. " \
              "Explain where each idea applies, using details from the reference."
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    start, stop = (tok.encode(t, add_special_tokens=False) for t in rendered.split(placeholder))
    separator = tok.encode("\n\n", add_special_tokens=False)
    needed = max(LENGTHS) - len(start) - len(stop)
    with GENERATED.open(encoding="utf-8") as stream:
        cohort = [row for row in map(json.loads, stream)
                  if row["split"] == "confirm" and row["document"] not in excluded]
    items = []
    for domain in DOMAINS:
        ordered = sorted((row for row in cohort if row["domain"] == domain),
                         key=lambda row: sha256(f"{VERSION}/{row['id']}".encode()).digest())
        documents = set()
        evidence = []
        tokens = []
        for row in ordered:
            if row["document"] in documents:
                continue
            chunk = [t for t in row["output_ids"] if t not in special]
            if len(chunk) < 128:
                continue
            documents.add(row["document"])
            evidence.append(row["id"])
            tokens.extend(chunk)
            tokens.extend(separator)
            if len(tokens) >= needed:
                break
        if len(tokens) < needed:
            raise ValueError(f"Insufficient held-out context for {domain}")
        contexts = {str(n): start + tokens[-(n-len(start)-len(stop)):] + stop for n in LENGTHS}
        items.append(dict(id=f"p4-context/{domain}", domain=domain, source_ids=evidence, contexts=contexts))
    out = Path(os.environ["ROM_NEXT_RUN"])/"context_panel.json"
    save_json(out, dict(version=VERSION, context_limit=CONTEXT_CAP, lengths=LENGTHS, selection=items,
                        generation_sha256=source["generated_sha256"], mixed_sha256=file_digest(MIXED),
                        tokenizer_sha256=mixed["tokenizer_sha256"],
                        scope="Nested contexts from generated reference excerpts on four held-out source domains. "
                              "The last query is shared. Fixed-output cost diagnostic, without a task accuracy endpoint."))
    load(out)
    print(f"Sealed {len(items)} contexts per length with SHA-256 {file_digest(out)}", flush=True)


if __name__ == "__main__":
    main()

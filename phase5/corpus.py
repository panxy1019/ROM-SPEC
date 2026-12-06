"""Extend the Phase IV corpus with source-disjoint natural and longer contexts."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import random

from transformers import AutoTokenizer

from benchmarks.next_development_split import Exclusions, text_form
from benchmarks.paired_rom import file_digest, save_json
from phase4.corpus import D0, DOLLY, DOLLY_HASH, GSM, MBPP, PLAN, TARGET, code_windows, entry, lines, references


SEED = "rom-spec-phase5-d20-v1"
PRIOR = tuple(Path("results/raw")/r/"corpus.jsonl" for r in ("P4-R0-D1-corpus-001", "P4-R2-D1L-corpus-001"))
HUMANEVAL = Path("data/prior/raw/HumanEval.jsonl.gz")
QUOTAS = {"math": 2000, "code": 2850, "qa": 2350, "instruction": 3100}
D20 = Path("results/raw/P5-R0-D20-corpus-002/corpus.jsonl")
D50_EXTRA = {"math": 6800, "code": 7350, "qa": 10300, "instruction": 5550}


def key(*parts):
    return sha256("/".join((SEED, *parts)).encode()).hexdigest()


def long_code(root):
    """Actual source preceding a continuation, with stable source-document IDs."""
    excluded = {"test", "tests", "site-packages", "dist-packages", "ensurepip", "__pycache__"}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if excluded.intersection(relative.parts):
            continue
        try:
            content = path.read_text(encoding="utf-8").splitlines(keepends=True)
        except (UnicodeError, OSError):
            continue
        doc = f"cpython/{relative.as_posix()}"
        for stop in range(85, len(content)-8, 57):
            block = "".join(content[max(0, stop-350):stop])
            if len(block) >= 2700:
                yield entry(f"{doc}:long:{stop}", "code", block, doc=doc,
                            source="cpython-3.11.13", style="completion")


def installed_code():
    """Use the actual licensed source files available in the pinned environment."""
    files, long, sources = [], [], {}
    for package, module in (("numpy","numpy"),("scipy","scipy"),("scikit-learn","sklearn"),("sympy","sympy")):
        dist = distribution(package)
        root = Path(dist.locate_file(module))
        licenses = {str(file): file_digest(Path(dist.locate_file(file))) for file in dist.files
                    if ".dist-info" in str(file) and file.name.lower() in {"license","license.txt","copying"}}
        if not root.is_dir() or not licenses:
            raise ValueError(f"Missing installed source or license for {package}")
        source = f"{package}-{dist.version}"
        fingerprints = {}
        for destination, iterable in ((files,code_windows(root)),(long,long_code(root))):
            for record in iterable:
                relative = record["document"].removeprefix("cpython/")
                if relative not in fingerprints:
                    fingerprints[relative] = file_digest(root/relative)
                record["id"] = record["id"].replace("cpython/",f"{source}/",1)
                record["document"] = f"{source}/{relative}"
                record["source"] = source
                destination.append(record)
        sources[source] = dict(root=str(root), licenses=licenses, sources=fingerprints)
        print(source,len(fingerprints),"licensed source documents",flush=True)
    return files,long,sources


def pools():
    if file_digest(DOLLY) != DOLLY_HASH:
        raise ValueError("The pinned Dolly source changed")
    root = Path(json.loads(PLAN.read_text())["stdlib"])
    math = lines(GSM)
    order = list(range(len(math)))
    random.Random(7921).shuffle(order)
    previously_used = set(order[:2640])
    result = {
        "math": [entry(f"gsm8k/train/{i}", "math", row["question"], source="gsm8k-train")
                 for i, row in enumerate(math) if i not in previously_used],
        "code": [*code_windows(root), *(
            entry(f"mbpp/{row['task_id']}", "code", row["text"], source="mbpp-full-train")
            for row in lines(MBPP) if 601 <= row["task_id"] <= 974)],
        "qa": [],
        "instruction": [],
    }
    for i, row in enumerate(lines(DOLLY)):
        query, context = row["instruction"].strip(), row["context"].strip()
        domain = "qa" if row["category"] in {"general_qa", "open_qa", "closed_qa"} else "instruction"
        document = f"dolly/context/{sha256(text_form(context).encode()).hexdigest()}" if context else f"dolly/{i}"
        prompt = f"{query}\n\nReference material\n{context}" if context else query
        result[domain].append(entry(f"dolly/{i}", domain, prompt, doc=document,
                                    source="databricks-dolly-15k", aliases=[query]))
    short, long, codes = installed_code()
    result["code"].extend(short)
    return result, [*long_code(root),*long], codes


def budgets(row, split):
    fraction = int(key("length", row["id"])[:12], 16) / 2**48
    cap = 128 if fraction < .48 else 256 if fraction < .77 else (
        512 if fraction < .93 else 1024 if fraction < .985 else 1536)
    if split != "train":
        cap = 256 if fraction < .20 else 512 if fraction < .60 else 1280
    thinking = row["style"] == "chat" and row["domain"] in {"math", "code", "instruction"} and (
        cap >= (512 if split == "train" else 1280))
    return cap, thinking


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--per-domain-dev", type=int, default=64)
    cli.add_argument("--per-domain-confirm", type=int, default=128)
    cli.add_argument("--d50-sources", type=Path, help="Add a new frozen 30,000-request training cohort to D20")
    opt = cli.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    with gzip.open(HUMANEVAL, "rt", encoding="utf-8") as handle:
        protected = [json.loads(line)["prompt"] for line in handle]
    exclusion = Exclusions(tokenizer, [*references(), *protected])
    normalized, ids_seen, tokenized, parent_split = set(), set(), set(), {}
    archive_inputs = {}
    all_pools, long, code_sources = pools()
    aliases = {row["id"]: row["aliases"] for group in all_pools.values() for row in group}
    archives = (*PRIOR, D20) if opt.d50_sources else PRIOR
    inherited_train = set()
    for path in archives:
        receipt = json.loads(path.with_name("corpus_receipt.json").read_text(encoding="utf-8"))
        archive_inputs[str(path)] = file_digest(path)
        if receipt["corpus_sha256"] != archive_inputs[str(path)]:
            raise ValueError(f"Original cohort changed at {path}")
        for row in lines(path):
            split, parent = row["split"], row["document"]
            if split == "train":
                inherited_train.add(row["id"])
            if parent_split.setdefault(parent, split) != split:
                raise ValueError("Inherited source document crosses splits")
            labels = (row["text"], *aliases.get(row["id"], ()))
            normalized.update(text_form(value) for value in labels if value.strip())
            tokenized.add(row["token_sha256"])
            ids_seen.add(row["id"])
            if split != "train":
                for label in labels:
                    if label.strip():
                        exclusion.add(label)
    d0 = json.loads(D0.read_text(encoding="utf-8"))
    for group in d0["selected"].values():
        for row in group.values():
            ids_seen.add(row["prompt_id"])
            parent_split.setdefault(row["document_id"], "inherited-phase3")
    preexisting_parents = set(parent_split)
    rejected = Counter()
    selected = []
    parent_uses = Counter()

    def fill(split, domain, pool, quota, *, require_long=False, max_per_parent=None):
        found = 0
        for row in sorted(pool, key=lambda v: key(split, domain, v["id"])):
            parent = row["document"]
            if row["id"] in ids_seen or parent_split.get(parent, split) != split or (
                    split != "train" and (parent in preexisting_parents or parent_uses[parent] >= 2)):
                rejected["reserved_id_or_parent"] += 1
                continue
            if max_per_parent is not None and parent_uses[parent] >= max_per_parent:
                rejected["parent_quota"] += 1
                continue
            forms = {text_form(value) for value in (row["text"], *row["aliases"]) if value.strip()}
            if not forms or normalized.intersection(forms):
                rejected["normalized_duplicate"] += 1
                continue
            if any(exclusion.detect(value) for value in (row["text"],*row["aliases"]) if value.strip()):
                rejected["protected_similarity"] += 1
                continue
            cap, thinking = budgets(row, split)
            if row["style"] == "completion":
                ids = tokenizer.encode(row["text"], add_special_tokens=False)
            else:
                ids = tokenizer.apply_chat_template([{"role": "user", "content": row["text"]}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=thinking, return_dict=False)
            if not ids or len(ids)+cap > 8704 or (require_long and len(ids) < 512):
                rejected["context_length"] += 1
                continue
            digest = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            if digest in tokenized:
                rejected["token_duplicate"] += 1
                continue
            selected.append({k:v for k,v in row.items() if k != "aliases"} | dict(
                split=split, thinking=thinking, cap=cap, input_ids=ids, token_sha256=digest))
            ids_seen.add(row["id"])
            tokenized.add(digest)
            normalized.update(forms)
            parent_split[parent] = split
            parent_uses[parent] += 1
            if split != "train":
                for value in (row["text"],*row["aliases"]):
                    if value.strip():
                        exclusion.add(value)
            found += 1
            if found == quota:
                break
        if found != quota:
            raise ValueError(f"Only {found}/{quota} lawful {domain} prompts for {split}")
        print(split, domain, found, "long-context" if require_long else "", flush=True)

    extension = {}
    if opt.d50_sources:
        from phase5.d50_sources import training_pools

        if len(inherited_train) != 20_000:
            raise ValueError("D50 must inherit every distinct training request in D20")
        heldout_parents = {parent for parent, split in parent_split.items() if split != "train"}
        new, long_qa, digest = training_pools(opt.d50_sources, heldout_parents)
        fill("train", "code", long, 1300, require_long=True, max_per_parent=8)
        fill("train", "code", all_pools["code"], D50_EXTRA["code"] - 1300, max_per_parent=8)
        fill("train", "qa", long_qa, 1500, require_long=True, max_per_parent=48)
        fill("train", "qa", new["qa"], D50_EXTRA["qa"] - 1500, max_per_parent=48)
        fill("train", "math", new["math"], D50_EXTRA["math"])
        fill("train", "instruction", new["instruction"], D50_EXTRA["instruction"], max_per_parent=1)
        extension = dict(public_sources_sha256=digest, added_source_documents=len(parent_uses),
                         new_source_counts=dict(Counter(row["source"] for row in selected)),
                         protected_parent_count=len(heldout_parents),
                         scope="Training-only extension. Older train, development and confirmation manifests remain frozen.")
    else:
        for split, quota in (("confirm", opt.per_domain_confirm), ("dev", opt.per_domain_dev)):
            for domain, pool in all_pools.items():
                fill(split, domain, [*pool,*long] if domain=="code" else pool, quota)
        fill("train", "code", long, 720, require_long=True)
        for domain, pool in all_pools.items():
            fill("train", domain, pool, QUOTAS[domain]-(720 if domain=="code" else 0))

    out = Path(os.environ["ROM_NEXT_RUN"])
    path = out/"corpus.jsonl"
    selected.sort(key=lambda row:key("schedule",row["id"]))
    with path.open("x", encoding="utf-8") as handle:
        for row in selected:
            print(json.dumps(row,ensure_ascii=False,separators=(",", ":")),file=handle)
    count = {split: dict(Counter(row["domain"] for row in selected if row["split"] == split))
             for split in ("train", "dev", "confirm")}
    bins = {split: dict(Counter(str(min(len(row["input_ids"]) // 512, 16)) for row in selected if row["split"] == split))
            for split in count}
    save_json(out/"corpus_receipt.json",dict(seed=SEED, counts=count, rejected=dict(rejected), input_512_bins=bins,
              max_context=max(len(row["input_ids"])+row["cap"] for row in selected), corpus_sha256=file_digest(path),
              inherits_train_prompts=len(inherited_train), old_corpus_sha256=archive_inputs,
              tokenizer_sha256=file_digest(TARGET/"tokenizer.json"), **extension,
              source_sha256={str(f):file_digest(f) for f in (DOLLY,GSM,MBPP,PLAN,HUMANEVAL)},
              installed_code=code_sources,
              protocol="Real Native frozen target labels. New train/validation/confirmation partitions by source document."))
    total = sum(count["train"].values()) + len(inherited_train)
    print(f"D{total // 1000}: {total} unique nested training prompts; {count}", flush=True)


if __name__ == "__main__":
    main()

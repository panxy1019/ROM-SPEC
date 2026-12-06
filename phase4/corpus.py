"""Freeze prompt/document-disjoint D1 train, development and confirmation splits."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random

from benchmarks.next_development_split import Exclusions, text_form
from benchmarks.paired_rom import file_digest, save_json
from transformers import AutoTokenizer

TARGET = Path("/data/panxy/deim-anderson-20261202/models/Qwen3-8B")
D0 = Path("results/raw/P3-R2-context-bank-001/bank.json")
DOLLY = Path("assets/v3_data/databricks-dolly-15k.jsonl")
DOLLY_HASH = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
DOLLY_REV = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
GSM = Path("data/prior/raw/gsm8k_train.jsonl")
MBPP = Path("data/mbpp.jsonl")
PLAN = Path("/data/panxy/rom-spec/results/icml-upgrade/external/replay_plan_receipt.json")
TAG = "rom-v3-d1-20261204"
QUOTAS = dict(math=1850, code=2400, qa=1800, instruction=2050)


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def order(key):
    return sha256((TAG + "/" + key).encode()).hexdigest()


def entry(id_, domain, text, *, doc=None, source=None, style="chat", aliases=()):
    return dict(id=id_, document=doc or id_, domain=domain, text=text, source=source, style=style,
                aliases=tuple(aliases))


def code_windows(root):
    excluded = {"test", "tests", "site-packages", "dist-packages", "ensurepip", "__pycache__"}
    for file in sorted(root.rglob("*.py")):
        rel = file.relative_to(root)
        if excluded.intersection(rel.parts):
            continue
        try:
            code = file.read_text(encoding="utf-8").splitlines(keepends=True)
        except (UnicodeError, OSError):
            continue
        document = f"cpython/{rel.as_posix()}"
        for i in range(10, len(code) - 16, 31):
            prefix = "".join(code[i - 10:i])
            if len(prefix.strip()) > 85 and len("".join(code[i:i + 16]).strip()) > 80:
                # CPython is completion-format here; do not treat the next file lines as target labels.
                yield entry(f"{document}:{i}", "code", prefix, doc=document, source="cpython-3.11.13",
                            style="completion")


def references():
    """Exclude experiment holdouts and full published test inputs before freezing D1."""
    texts = []
    for source in (Path("data/prior/raw/gsm8k_test.jsonl"), Path("data/prior/calibration.jsonl"),
                   Path("data/prior/gsm8k_humaneval.jsonl"), Path("data/prior/mt_bench.jsonl")):
        for row in lines(source):
            texts.extend(value for key, value in row.items() if key in {"question", "prompt"} and isinstance(value, str))
            texts.extend(row.get("turns", []))
    for source in Path("data/prior/raw").glob("*human*"):
        if source.suffix == ".jsonl":
            texts.extend(row["prompt"] for row in lines(source) if "prompt" in row)
    for path in Path("assets/phase2_data").glob("ifeval-*.jsonl"):
        texts.extend(r["prompt"] for r in lines(path))
    phase3 = json.loads(Path("results/raw/E3-Q8-development-split-001/development_cohort.json").read_text())
    texts.extend(row["prompt"] for row in phase3["selected"])
    return texts


def capacities(id_, domain, split):
    p = int(order("length/" + id_)[:12], 16) / 2**48
    if split == "train":
        cap = 128 if p < .70 else 256 if p < .94 else 512 if p < .992 else 1024
        thinking = domain == "math" and p >= .70
    else:
        cap = 256 if p < .25 else 512 if p < .58 else 1152
        thinking = domain in {"math", "code", "instruction"} and p >= .42
    return cap, thinking


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-per-domain", type=int, default=72)
    ap.add_argument("--confirm-per-domain", type=int, default=128)
    ap.add_argument("--supplement-from",type=Path)
    ap.add_argument("--supplement-per-domain",type=int,default=400)
    args = ap.parse_args()
    out = Path(os.environ["ROM_NEXT_RUN"])
    dolly_meta = json.loads(DOLLY.with_name("dolly-receipt.json").read_text())
    if (dolly_meta["revision"], dolly_meta["sha256"], file_digest(DOLLY)) != (DOLLY_REV, DOLLY_HASH, DOLLY_HASH):
        raise ValueError("Dolly bytes differ from the pinned publisher revision")
    original = json.loads(D0.read_text())
    old = [row for split in original["selected"].values() for row in split.values()]
    old_ids = {row["prompt_id"] for row in old}
    old_documents = {row["document_id"] for row in old}
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    exclusion = Exclusions(tokenizer, references())
    all_math = lines(GSM)
    prior_order = list(range(len(all_math)))
    random.Random(7921).shuffle(prior_order)
    seen_math = set(prior_order[:2640])
    math = [entry(f"gsm8k/train/{i}", "math", v["question"], source="gsm8k-train")
            for i, v in enumerate(all_math) if i not in seen_math]
    mbpp = [entry(f"mbpp/{v['task_id']}", "code", v["text"], source="mbpp-full-train")
            for v in lines(MBPP) if 601 <= v["task_id"] <= 974]
    stdlib = Path(json.loads(PLAN.read_text())["stdlib"])
    combined = {"math": math, "qa": [], "instruction": []}
    for i, row in enumerate(lines(DOLLY)):
        query = row["instruction"].strip()
        context = row["context"].strip()
        text = f"{query}\n\nReference material\n{context}" if context else query
        domain = "qa" if row["category"] in {"general_qa", "open_qa", "closed_qa"} else "instruction"
        # Keep the same source document in one split even when several questions use it.
        doc = "dolly/context/" + sha256(text_form(context).encode()).hexdigest() if context else f"dolly/{i}"
        combined[domain].append(entry(f"dolly/{i}", domain, text, doc=doc,
                                      source="databricks-dolly-15k", aliases=[query]))
    pools = {**combined, "code": list(code_windows(stdlib))}
    heldout_pools = {**combined, "code": mbpp}
    seen_text, seen_tokens, doc_split, selected = set(), set(), {}, []
    rejected = Counter()
    prior = None
    if args.supplement_from:
        prior = json.loads(args.supplement_from.with_name("corpus_receipt.json").read_text())
        if prior["corpus_sha256"] != file_digest(args.supplement_from):
            raise ValueError("The sealed D1 prompts changed before the extension")
        by_id = {r["id"]:r for values in (*pools.values(),mbpp) for r in values}
        for row in lines(args.supplement_from):
            aliases = by_id.get(row["id"],{}).get("aliases",())
            values = (row["text"],*aliases)
            seen_text.update(text_form(x) for x in values if x.strip())
            seen_tokens.add(row["token_sha256"])
            doc_split[row["document"]] = "sealed-D1"
            if row["split"] != "train":
                for x in values:
                    exclusion.add(x)

    def fill(split, domain, pool, quota):
        found = 0
        def priority(v):
            if prior:
                return (v["source"]!="mbpp-full-train",order("long/supplement/"+v["id"]))
            return (False,order(f"{split}/{v['id']}"))
        for row in sorted(pool, key=priority):
            doc = row["document"]
            if row["id"] in old_ids or doc_split.get(doc, split) != split or ((prior or split!="train") and doc in old_documents):
                rejected["old_or_group_overlap"] += 1
                continue
            forms = {text_form(v) for v in (row["text"], *row["aliases"]) if v.strip()}
            if not forms or seen_text & forms or any(exclusion.detect(a) for a in (row["text"], *row["aliases"])):
                rejected["duplicate_or_sealed"] += 1
                continue
            cap, thinking = capacities(row["id"], domain, split)
            if prior:
                n = int(order("long/length/"+row["id"])[:8],16)/2**32
                cap = 1152 if n < .5 else 1536
                thinking = row["style"]=="chat" and (domain in ("code","math") or n<.6)
            text = row["text"]
            if row["style"] == "completion":
                ids = tokenizer.encode(text, add_special_tokens=False)
            else:
                ids = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=thinking, return_dict=False)
            if prior and len(ids)+cap>2000:
                cap = 1152
            if not ids or len(ids) > 832 or len(ids) + cap > 2000:
                rejected["context_budget"] += 1
                continue
            code = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            if code in seen_tokens:
                rejected["same_tokenized_prompt"] += 1
                continue
            seen_tokens.add(code)
            seen_text.update(forms)
            doc_split[doc] = split
            if split != "train":
                for text_value in (row["text"], *row["aliases"]):
                    exclusion.add(text_value)
            selected.append({k: v for k, v in row.items() if k != "aliases"} |
                            dict(split=split, thinking=thinking, cap=cap, input_ids=ids, token_sha256=code))
            found += 1
            if found == quota:
                return
        raise ValueError(f"Not enough eligible cases for {domain}/{split}: {found}/{quota}")

    if prior:
        train_pools = {**pools,"code":[*pools["code"],*mbpp]}
        for domain,pool in train_pools.items():
            fill("train",domain,pool,args.supplement_per_domain)
    else:
        # Seal confirmation first, then dev. Train never changes either cohort.
        for split, size in (("confirm", args.confirm_per_domain), ("dev", args.dev_per_domain)):
            for domain, pool in heldout_pools.items():
                fill(split, domain, pool, size)
        for domain, pool in pools.items():
            fill("train", domain, pool, QUOTAS[domain])
    selected.sort(key=lambda x: order("schedule/" + x["id"]))
    path = out / "corpus.jsonl"
    with path.open("x", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    counts = {s: dict(Counter(x["domain"] for x in selected if x["split"] == s))
              for s in ("train", "dev", "confirm")}
    save_json(out / "corpus_receipt.json", dict(counts=counts, excluded=dict(rejected), seed=TAG,
        corpus_sha256=file_digest(path), tokenizer_sha256=file_digest(TARGET / "tokenizer.json"),
        inputs={str(f): file_digest(f) for f in (GSM, MBPP, D0, DOLLY, PLAN)}, dolly=dolly_meta,
        extends_corpus_sha256=prior["corpus_sha256"] if prior else None,
        purpose="Train on frozen target output, not original response; dev and confirm excluded by prompt/document."))
    print(f"Frozen {'D1L entirely new training groups' if prior else 'D1 and sealed splits'}: {json.dumps(counts)}", flush=True)


if __name__ == "__main__":
    main()

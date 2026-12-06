"""Freeze new development prompts using training-source identities and local duplicate checks."""
import json
import os
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from benchmarks.paired_rom import file_digest, save_json, sha256
from benchmarks.upgrade_horizon import load_cohort

MATH = Path("data/prior/raw/gsm8k_train.jsonl")
CODE = Path("data/mbpp.jsonl")
CAL = Path("data/prior/calibration.jsonl")
TAG = "ROM-next-dev-v1"
N = 32
THRESHOLD = .70


def text_form(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def grams(text):
    words = re.findall(r"[a-z_]+|[0-9]+|[^\w\s]", text_form(text))
    words = ["<n>" if w.isdigit() else w for w in words]
    return set(zip(words, words[1:], words[2:])) or {tuple(words)}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Exclusions:
    def __init__(self, tokenizer, texts):
        self.tokenizer = tokenizer
        self.exact, self.token_ids = set(), set()
        self.index = defaultdict(list)
        self.blocks = []
        for text in texts:
            self.add(text)

    def token_hash(self, text):
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return sha256(json.dumps(tokens,separators=(",",":")).encode())

    def add(self, text):
        self.exact.add(text_form(text))
        self.token_ids.add(self.token_hash(text))
        tokens = grams(text)
        for key in tokens:
            self.index[key].append(len(self.blocks))
        self.blocks.append(tokens)

    def detect(self, text):
        if text_form(text) in self.exact:
            return "normalized_text_duplicate"
        if self.token_hash(text) in self.token_ids:
            return "token_sequence_duplicate"
        tokens = grams(text)
        candidates = {i for key in tokens for i in self.index.get(key, ())}
        if any(len(tokens & self.blocks[i]) / len(tokens | self.blocks[i]) >= THRESHOLD for i in candidates):
            return "token_trigram_jaccard"
        return None


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    maths = list(enumerate(rows(MATH)))
    fresh_code = rows(CODE)
    order = list(maths)
    random.Random(7921).shuffle(order)
    # Original collector uses the first 240. The scaled bank adds offsets 240--2639.
    used_maths = [item["question"] for _,item in order[:2640]]
    # Exclude the entire documented eligible original MBPP pool, including unused IDs.
    used_code = [item["text"] for item in fresh_code if 601 <= item["task_id"] <= 974]
    legacy, cohort = load_cohort()
    used = used_maths+used_code+[item["prompt"] for item in rows(CAL)]+[r["prompt"] for r in legacy]
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-8B", local_files_only=True)
    exclusion = Exclusions(tokenizer, used)
    pools = {
        "math": [(f"gsm8k/train/{i}", r["question"]) for i,r in order[2640:]],
        "code": [(f"mbpp/{r['task_id']}",r["text"]) for r in fresh_code if r["task_id"] < 601],
    }
    selected, rejected = [], []
    for domain, pool in pools.items():
        before = len(selected)
        for key, text in sorted(pool, key=lambda pair: sha256(f"{TAG}/{domain}/{pair[0]}".encode())):
            reason = exclusion.detect(text)
            if reason:
                rejected.append(dict(id=key, domain=domain, reason=reason))
                continue
            selected.append(dict(id=key, domain=domain, prompt=text,
                                 normalized_text_sha256=sha256(text_form(text).encode()),
                                 raw_token_sequence_sha256=exclusion.token_hash(text)))
            exclusion.add(text)
            if len(selected)-before == N:
                break
        if len(selected)-before != N:
            raise ValueError(f"Too few eligible development questions in {domain}")
    manifest = dict(
        split="development", cohort_tag=TAG, prompts_per_domain=N, near_duplicate_jaccard=THRESHOLD,
        prompt_format="raw prompt with target tokenizer; generation config specified in each run",
        source_sha256={str(path):file_digest(path) for path in (MATH,CODE,CAL,Path("models/Qwen3-8B/tokenizer.json"))},
        legacy_cohort_sha256=cohort["cohort_sha256"],
        field_exclusions=dict(gsm8k="original permutation offsets 0--2639", mbpp="list candidates only below ID 601"),
        selected=selected, rejected=rejected,
        selection_sha256=sha256(json.dumps(selected,sort_keys=True).encode()))
    save_json(out/"development_cohort.json",manifest)
    print(f"Frozen {len(selected)} development prompts and {len(rejected)} duplicate rejections")


if __name__ == "__main__":
    main()

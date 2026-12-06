"""Check the frozen public tasks against the recorded D20 train and development tapes."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import unicodedata

from transformers import AutoTokenizer

from benchmarks.downstream import DATASETS, SOURCES, source_rows, task_id
from benchmarks.paired_rom import file_digest, save_json
from phase4.corpus import TARGET


RAW = Path("results/raw")
D20 = RAW / "P5-R4-D20-generation-receipt-001"
PREFIX_WORDS = 6
SCANNED_SPLITS = {"train", "dev"}


def words(text):
    return tuple(unicodedata.normalize("NFKC", text).casefold().split())


def public_questions():
    text_index = defaultdict(list)
    ids = set()
    for dataset in DATASETS:
        key = "question" if dataset == "gsm8k" else "prompt"
        for index, row in enumerate(source_rows(dataset)):
            identifier = task_id(dataset, index, row)
            if identifier.casefold() in ids:
                raise ValueError("Repeated public task identity")
            ids.add(identifier.casefold())
            full = words(row[key])
            if len(full) < PREFIX_WORDS:
                raise ValueError("Pinned public task is shorter than the matching prefix")
            text_index[full[:PREFIX_WORDS]].append((identifier, full))
    return ids, text_index


def occurrences(decoded, index):
    tokens = words(decoded)
    for start in range(len(tokens) - PREFIX_WORDS + 1):
        for identifier, full in index.get(tokens[start:start + PREFIX_WORDS], ()):
            if tokens[start:start + len(full)] == full:
                yield identifier


def main():
    if (D20 / "status").read_text().strip() != "passed":
        raise ValueError("Use the validated native generation receipt")
    manifest = D20 / "d20_generation.json"
    dataset = json.loads(manifest.read_text(encoding="utf-8"))
    expected = {
        key: (row["run"], row["document"], row["split"])
        for key, row in (dataset["requests"] | dataset["supplemental"]).items()
        if row["split"] in SCANNED_SPLITS
    }
    frozen = dict(Counter(split for _, _, split in expected.values()))
    if frozen != dict(train=dataset["requested_prompts"]["train"] + dataset["supplemental_requests"],
                      dev=dataset["requested_prompts"]["dev"]):
        raise ValueError("Mismatched D20 scope before checking the public tasks")
    public_ids, text_index = public_questions()
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    hits = set()
    identity_hits = set()
    scanned = {}

    def scan_batch(batch, run):
        if not batch:
            return
        sequences = [r["input_ids"] + r["output_ids"] for r in batch]
        texts = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        for row, text in zip(batch, texts, strict=True):
            name = row["id"]
            if expected.pop(name, None) != (run, row["document"], row["split"]):
                raise ValueError(f"Unregistered D20 request or missing source identity {name}")
            if row["document"].casefold() in public_ids or name.casefold() in public_ids:
                identity_hits.add((run, name, row["split"]))
            for public in occurrences(text, text_index):
                hits.add((public, run, name, row["split"]))

    for run, evidence in dataset["evidence"].items():
        path = RAW / run / "trajectories.jsonl"
        digest = file_digest(path)
        if digest != evidence["source_sha256"]:
            raise ValueError(f"D20 trajectory bytes changed in {run}")
        counts = Counter()
        buf = []
        with path.open(encoding="utf-8") as rows:
            for row in map(json.loads, rows):
                if row["split"] not in SCANNED_SPLITS:
                    continue
                counts[row["split"]] += 1
                buf.append(row)
                if len(buf) == 128:
                    scan_batch(buf, run)
                    buf.clear()
        scan_batch(buf, run)
        scanned[run] = dict(counts=dict(counts), sha256=digest)
    if expected:
        raise ValueError(f"Missing {len(expected)} D20 records in the independence scan")

    result = dict(
        training_receipt_sha256=file_digest(manifest),
        tokenizer_sha256=file_digest(TARGET / "tokenizer.json"),
        public_source_sha256={name: SOURCES[name][2] for name in DATASETS},
        public_task_count={name: SOURCES[name][1] for name in DATASETS},
        records=frozen, trajectory_receipts=scanned, direct_task_id_matches=sorted(identity_hits),
        exact_task_text_matches=sorted(hits),
        scope="Exact public task identifiers and contiguous complete question or code prompt text in "
              "the original D20 train/development input and output tokens, including late continuations. "
              "Text uses Unicode NFKC, casefolding and whitespace normalization.",
    )
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "public_independence.json", result)
    print(f"Scanned {sum(frozen.values())} train/development records against {len(public_ids)} public tasks: "
          f"{len(identity_hits)} identifier overlaps and {len(hits)} exact text occurrences.", flush=True)


if __name__ == "__main__":
    main()

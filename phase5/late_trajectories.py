"""Freeze training-only continuations from real target prefixes that reached their original cap."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.corpus import TARGET


LIMIT = 1536
MAX_CONTEXT = 9216
TARGET_EOS = TARGET / "generation_config.json"
PREFIX_CAPS = (1024, 512)
DEFAULT_INPUTS = tuple(
    Path("results/raw") / run / "trajectories.jsonl"
    for run in ("P5-R1-D20-generate-early-001", "P5-R2-D20-generate-mid1-001")
)


def stable_id(source):
    return sha256(f"rom-spec-v4-training-tail-v1/{source}".encode()).hexdigest()


def measure_prefixes(paths, eos):
    candidates = defaultdict(list)
    archive_sha = {}
    known = set()
    for path in paths:
        receipt = json.loads(path.with_name("generation_receipt.json").read_text())
        digest = file_digest(path)
        if path.with_name("status").read_text().strip() != "passed" or receipt["generated_sha256"] != digest:
            raise ValueError(f"Original target generation did not verify at {path}")
        archive_sha[str(path)] = digest
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["split"] != "train":
                    continue
                if row["id"] in known:
                    raise ValueError(f"Repeated original training ID {row['id']}")
                known.add(row["id"])
                cap = row["cap"]
                if (cap in PREFIX_CAPS and row["finish_reason"]["type"] == "length"
                        and len(row["output_ids"]) == cap and not eos.intersection(row["output_ids"])
                        and len(row["input_ids"]) + LIMIT <= MAX_CONTEXT):
                    candidates[cap, row["domain"]].append((row, path))
    return candidates, archive_sha


def select(candidates, count):
    selected = []
    for cap in PREFIX_CAPS:
        domains = sorted(domain for original, domain in candidates if original == cap)
        streams = [sorted(candidates[cap, k], key=lambda pair: stable_id(pair[0]["id"])) for k in domains]
        for layer in zip_longest(*streams):
            for item in layer:
                if item is not None:
                    selected.append(item)
                    if len(selected) == count:
                        return selected
    raise ValueError(f"Only {len(selected)} eligible measured training prefixes for a count of {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--target-generation-config", type=Path, default=TARGET_EOS)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("Request at least one distinct continuation")
    ids = json.loads(args.target_generation_config.read_text())["eos_token_id"]
    eos = set(ids if isinstance(ids, list) else [ids])
    candidates, archive_sha = measure_prefixes(args.archive, eos)
    selected = select(candidates, args.count)
    out = Path(os.environ["ROM_NEXT_RUN"])
    corpus = out / "corpus.jsonl"
    counts = Counter()
    with corpus.open("x", encoding="utf-8") as handle:
        for row, path in selected:
            inherited = len(row["output_ids"])
            prefix = [*row["input_ids"], *row["output_ids"]]
            prefix_text = json.dumps(prefix, separators=(",", ":"))
            record = {key: row[key] for key in ("document", "domain", "source", "style", "split", "thinking")}
            record.update(
                id=f"p5-tail-{stable_id(row['id'])[:24]}",
                token_sha256=sha256(prefix_text.encode()).hexdigest(),
                input_ids=prefix,
                cap=LIMIT - inherited,
                inherited_output_tokens=inherited,
                original_prompt_length=len(row["input_ids"]),
                parent_request_id=row["id"],
                parent_trajectory=str(path),
            )
            print(json.dumps(record, separators=(",", ":")), file=handle)
            counts[inherited, row["domain"]] += 1
    save_json(
        out / "corpus_receipt.json",
        dict(
            corpus_sha256=file_digest(corpus), source_receipts=archive_sha,
            generation_config_sha256=file_digest(args.target_generation_config),
            training_only=True, prompts=len(selected), original_total_output_cap=LIMIT,
            by_original_cap_and_domain={f"{length}/{domain}": n for (length, domain), n in sorted(counts.items())},
            scope="The unchanged observed output prefix is given to the frozen target. Loss labels are only "
                  "the newly generated suffix; any target EOS is respected. No held-out prefix is replayed here.",
        ),
    )
    print(f"Froze {len(selected)} past-cap training prefixes", dict(counts), flush=True)


if __name__ == "__main__":
    main()

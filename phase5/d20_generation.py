"""Verify the complete D20 target corpus against the actual native generation receipts."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase5.shared_data_index import RAW, checked, generation, token_digest


def unique_corpus(path, digest):
    if file_digest(path) != digest:
        raise ValueError(f"Changed frozen source corpus {path}")
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            key = row["id"]
            if key in rows or token_digest(row["input_ids"]) != row["token_sha256"]:
                raise ValueError(f"Repeated or changed frozen input at {key}")
            rows[key] = (row["split"], row["document"], row["token_sha256"])
    return rows


def measured(tags):
    by_request, parents, sources = {}, {}, {}
    for tag in tags:
        folder = RAW / tag
        receipt = checked(folder, "generation_receipt.json")
        rows, sha, counts = generation(folder)
        argv = receipt["argv"]
        values = {name: argv[argv.index(name) + 1] for name in ("--model-path", "--dtype")}
        if values["--dtype"] != "bfloat16" or "--speculative-algorithm" in argv:
            raise ValueError(f"D20 labels require the true native BF16 target at {tag}")
        if set(rows) != set(receipt["included_ids"]) or len(rows) != receipt["requested_prompts"]:
            raise ValueError(f"Incomplete real target generations at {tag}")
        for key, row in rows.items():
            if key in by_request or parents.setdefault(row["document"], row["split"]) != row["split"]:
                raise ValueError(f"Request repetition or parent crossing split at {key}")
            by_request[key] = row | dict(run=tag)
        sources[tag] = dict(source_sha256=sha, target=values,
                            corpus_sha256=receipt["corpus_sha256"], counts=counts)
    if len({data["target"]["--model-path"] for data in sources.values()}) != 1:
        raise ValueError("D20 archives have different frozen targets")
    return by_request, parents, sources


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", required=True, type=Path)
    cli.add_argument("--runs", nargs="+", required=True)
    cli.add_argument("--continuation", required=True)
    args = cli.parse_args()
    source = checked(args.corpus.parent, "corpus_receipt.json")
    expected = unique_corpus(args.corpus, source["corpus_sha256"])
    inherited = set()
    for filename, sha in source["old_corpus_sha256"].items():
        part = unique_corpus(Path(filename), sha)
        overlap = expected.keys() & part.keys()
        if overlap:
            raise ValueError(f"Frozen D20 contains repeated prior request {min(overlap)}")
        inherited.update(part)
        expected.update(part)
    actual, parents, receipts = measured(args.runs)
    if actual.keys() != expected.keys():
        raise ValueError(f"Expected {len(expected)} measured requests, got {len(actual)} with "
                         f"{len(expected.keys() - actual.keys())} missing")
    for key, row in actual.items():
        if expected[key] != (row["split"], row["document"], row["input_sha256"]):
            raise ValueError(f"Native generation differs from its frozen request at {key}")
    counts = Counter(r["split"] for r in actual.values())
    train = sum(actual[p]["split"] == "train" for p in inherited)
    if train != source["inherits_train_prompts"] or counts["train"] != 20_000:
        raise ValueError("D20 requires exactly the declared 20,000 distinct generated training prompts")
    supplements, _, extra = measured([args.continuation])
    for request, suffix in supplements.items():
        parent = actual[suffix["parent_request_id"]]
        if (suffix["split"] != "train" or suffix["document"] != parent["document"]
                or suffix["inherited_output_tokens"] != parent["output_tokens"]
                or suffix["input_sha256"] != parent["full_prefix_sha256"]
                or request in actual):
            raise ValueError(f"Longer training path does not extend its recorded target parent at {request}")
    receipt = dict(
        dataset="D20", requested_prompts=dict(counts), independently_generated=True,
        parent_documents=dict(Counter(parents.values())), inherited_training_prompts=train,
        generated_tokens={split: sum(r["output_tokens"] for r in actual.values() if r["split"] == split)
                          for split in counts},
        supplemental_requests=len(supplements),
        supplemental_tokens=sum(r["output_tokens"] for r in supplements.values()),
        original_manifest_sha256=file_digest(args.corpus), evidence=receipts | extra,
        requests=actual, supplemental=supplements,
    )
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "d20_generation.json", receipt)
    print("Measured D20", receipt["requested_prompts"], receipt["generated_tokens"],
          "plus", receipt["supplemental_tokens"], "training continuation tokens", flush=True)


if __name__ == "__main__":
    main()

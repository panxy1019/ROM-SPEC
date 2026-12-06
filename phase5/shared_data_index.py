"""Index verified target, C2, DSpark and EAGLE-3 data by common request and source document."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json


RAW = Path("results/raw")
MIN_TEACHER_OUTPUT_TOKENS = 9


def checked(path, manifest):
    if (path / "status").read_text().strip() != "passed":
        raise ValueError(f"Completed artifacts required at {path}")
    return json.loads((path / manifest).read_text(encoding="utf-8"))


def token_digest(tokens):
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def generation(path):
    manifest = checked(path, "generation_receipt.json")
    array = path / "trajectories.jsonl"
    digest = file_digest(array)
    if digest != manifest["generated_sha256"]:
        raise ValueError(f"Generated target token IDs changed at {path}")
    result = {}
    counts = Counter()
    with array.open(encoding="utf-8") as stream:
        for n, row in enumerate(map(json.loads, stream), start=1):
            key = row["id"]
            prompt, emitted = row["input_ids"], row["output_ids"]
            if key in result or row["prompt_length"] != len(prompt) or not prompt or not emitted:
                raise ValueError(f"Repeated or inconsistent target request {key}")
            full = [*prompt, *emitted]
            result[key] = dict(
                document=row["document"], split=row["split"], domain=row["domain"],
                prompt_tokens=len(row["input_ids"]), output_tokens=len(row["output_ids"]), record=n,
                inherited_output_tokens=row.get("inherited_output_tokens", 0),
                parent_request_id=row.get("parent_request_id"),
                parent_trajectory=row.get("parent_trajectory"),
                input_sha256=token_digest(prompt), full_prefix_sha256=token_digest(full),
                emitted_sha256=token_digest(emitted), consumed_sha256=token_digest(full[:-1]),
                target_row_tokens_sha256=token_digest(full[len(prompt)-1:-1]),
                pending_token=emitted[-1],
            )
            counts[row["split"]] += 1
            counts["generated_tokens"] += len(row["output_ids"])
    if dict(counts) != manifest["counts"]:
        raise ValueError(f"Native generation receipt disagrees with request index at {path}")
    return result, digest, dict(counts)


def c2(path, target):
    manifest = checked(path, "bank_manifest.json")
    recorded, files = {}, {}
    for shard in manifest["files"]:
        archive = path / shard["file"]
        data = torch.load(archive, map_location="cpu", mmap=True, weights_only=True)
        if len(data["records"]) != shard["prompts"] or archive.stat().st_size != shard["bytes"]:
            raise ValueError(f"Changed projected bank at {archive}")
        limits = data["boundaries"].tolist()
        for i, row in enumerate(data["records"]):
            key = row["id"]
            expected = target[key]
            count = expected["output_tokens"]
            first, end = limits[i:i+2]
            aligned = slice(end-count, end)
            if (key in recorded or row["group"] != expected["document"]
                    or expected["split"] != shard["split"]
                    or row["output_count"] != count or end-first < count
                    or row["prompt_length"] != expected["prompt_tokens"]
                    or token_digest(data["winner"][aligned].tolist()) != expected["emitted_sha256"]
                    or token_digest(data["token"][aligned].tolist()) != expected["target_row_tokens_sha256"]):
                raise ValueError(f"Projected supervision does not match the native request {key}")
            recorded[key] = dict(shard=shard["file"], index=i)
        files[shard["file"]] = file_digest(archive)
    return recorded, dict(files=files, basis_sha256=manifest["basis_sha256"])


def verify_draft_anchors(row, native):
    tokens = row["tokens"]
    if (row["prompt_length"] != native["prompt_tokens"]
            or token_digest(tokens.tolist()) != native["consumed_sha256"]):
        raise ValueError(f"Draft history differs from the native request {row['id']}")
    full = torch.cat((tokens, tokens.new_tensor([native["pending_token"]])))
    anchors = row["anchors"]
    step = torch.arange(row["truth"].shape[1])
    at = anchors[:, None] + step
    expected_offset = anchors - native["prompt_tokens"] + native["inherited_output_tokens"]
    if not (torch.equal(row["offsets"], expected_offset)
            and bool((anchors >= native["prompt_tokens"]).all())
            and torch.equal(row["valid"], at + 1 < len(full))
            and torch.equal(row["previous"], full[at.clamp_max(len(full)-1)])
            and torch.equal(row["truth"], full[(at+1).clamp_max(len(full)-1)])):
        raise ValueError(f"Draft anchor labels differ from the native request {row['id']}")


def teachers(path, target, eagle=False):
    capture = "eagle_capture.json" if eagle else "teacher_capture.json"
    manifest = checked(path, capture)
    reports = manifest["coverage" if eagle else "reports"]
    recorded, files = {}, {}
    for split, part in reports.items():
        archive = path / f"{split}-{'eagle' if eagle else 'draft'}-teacher.pt"
        digest = file_digest(archive)
        if digest != part["sha256"]:
            raise ValueError(f"Teacher array digest changed at {archive}")
        files[archive.name] = digest
        data = torch.load(archive, map_location="cpu", mmap=True, weights_only=True)
        if len(data) != part["trajectories"]:
            raise ValueError(f"Teacher request count changed at {archive}")
        for i, row in enumerate(data):
            key = row["id"]
            if (key in recorded or target[key]["split"] != split
                    or row.get("document", target[key]["document"]) != target[key]["document"]):
                raise ValueError(f"Official teacher captured the wrong parent or split at {key}")
            if not eagle:
                verify_draft_anchors(row, target[key])
            recorded[key] = (dict(file=archive.name, index=i, anchors=len(row["anchors"])),
                             row["anchors"], row["truth"], row["valid"], row["offsets"])
    return recorded, dict(files=files, manifest_sha256=file_digest(path / capture))


def index_cohort(spec):
    names = dict(zip(("target", "c2", "dspark", "eagle"), spec, strict=True))
    source, source_sha, totals = generation(RAW / names["target"])
    evidence = dict(target_sha256=source_sha, target_totals=totals)
    if names["c2"] != "-":
        projected, evidence["c2"] = c2(RAW / names["c2"], source)
        for request, entry in projected.items():
            source[request]["c2"] = entry
    dspark = {}
    if names["dspark"] != "-":
        dspark, evidence["dspark"] = teachers(RAW / names["dspark"], source)
        for request, entry in dspark.items():
            source[request]["dspark"] = entry[0]
    if names["eagle"] != "-":
        eagle, evidence["eagle"] = teachers(RAW / names["eagle"], source, eagle=True)
        if eagle.keys() != dspark.keys():
            raise ValueError("Official teachers do not cover the same logical requests")
        for request, entry in eagle.items():
            if not all(torch.equal(a, b) for a, b in zip(entry[1:], dspark[request][1:], strict=True)):
                raise ValueError(f"Official teachers have different anchor identities or labels at {request}")
            source[request]["eagle"] = entry[0]
    coverage = {}
    for split in ("train", "dev", "confirm"):
        records = [row for row in source.values() if row["split"] == split]
        if records:
            coverage[split] = dict(target=len(records),
                c2=sum("c2" in row for row in records), dspark=sum("dspark" in row for row in records),
                eagle=sum("eagle" in row for row in records),
                all_three=sum({"c2", "dspark", "eagle"} <= row.keys() for row in records))
    return dict(run_ids=names, evidence=evidence, coverage=coverage, requests=source)


def common_training_requests(path, banks, route):
    """Select the eligible training requests under the sealed index contract."""
    index = json.loads(path.read_text(encoding="utf-8"))
    required_routes = {"dspark", "eagle"}
    if "full_d50" not in index:
        required_routes.add("c2")
    if route not in required_routes:
        raise ValueError(f"The sealed index does not assert shared supervision for {route}")
    expected = {bank.name for bank in banks}
    cohorts = [c for c in index["cohorts"] if c["run_ids"][route] in expected]
    if {c["run_ids"][route] for c in cohorts} != expected:
        raise ValueError(f"All requested {route} training stores must be present in the shared index")
    eligible = {
        request for cohort in cohorts for request, row in cohort["requests"].items()
        if row["split"] == "train" and required_routes <= row.keys()
    }
    if not eligible:
        raise ValueError(f"No shared training requests were observed for {route}")
    return eligible


def complete_d20(rows, native):
    """Verify the full training scope against the separately measured native corpus."""
    originals = {key: row for key, row in native["requests"].items() if row["split"] == "train"}
    if len(originals) != 20_000 or native["requested_prompts"]["train"] != 20_000:
        raise ValueError("Full D20 should use the frozen 20,000 original target requests")
    expected = originals | native["supplemental"]
    measured = {key: row for key, row in rows.items() if row["split"] == "train"}
    if measured.keys() != expected.keys():
        raise ValueError(f"Full training index differs from the native D20 pool on {len(measured.keys() ^ expected.keys())} requests")
    identities = ("full_prefix_sha256", "document", "output_tokens", "inherited_output_tokens")
    eligible = set()
    for key, row in measured.items():
        if any(row[f] != expected[key][f] for f in identities):
            raise ValueError(f"Changed native D20 training instance {key}")
        if row["output_tokens"] >= MIN_TEACHER_OUTPUT_TOKENS:
            if not {"c2", "dspark", "eagle"} <= row.keys():
                raise ValueError(f"Incomplete shared teacher supervision for {key}")
            eligible.add(key)
    return dict(original_native=len(originals), supplemental_native=len(native["supplemental"]),
                original_all_routes=len(eligible & originals.keys()),
                supplemental_all_routes=len(eligible & native["supplemental"].keys()),
                too_short_for_official_teacher=len(measured) - len(eligible))


def complete_d50(new, corpus):
    """Match every new Native trajectory to its frozen prompt and official teacher witnesses."""
    manifest = checked(corpus.parent, "corpus_receipt.json")
    digest = file_digest(corpus)
    if (manifest["corpus_sha256"] != digest or manifest["inherits_train_prompts"] != 20_000
            or sum(manifest["counts"]["train"].values()) != 30_000):
        raise ValueError("The extension must be exactly the frozen D50 prompt manifest")
    requested = set()
    eligible = 0
    with corpus.open(encoding="utf-8") as stream:
        for prompt in map(json.loads, stream):
            key = prompt["id"]
            row = new[key]
            if (key in requested or prompt["split"] != "train" or row["split"] != "train"
                    or row["document"] != prompt["document"] or row["input_sha256"] != prompt["token_sha256"]
                    or row["prompt_tokens"] != len(prompt["input_ids"]) or row["inherited_output_tokens"]):
                raise ValueError(f"D50 generated a different request at {key}")
            requested.add(key)
            if row["output_tokens"] >= MIN_TEACHER_OUTPUT_TOKENS:
                if not {"dspark", "eagle"} <= row.keys():
                    raise ValueError(f"Both captured teachers are required at eligible D50 request {key}")
                eligible += 1
    if len(requested) != 30_000 or requested != new.keys():
        raise ValueError("D50 trajectories must cover all and only the new training requests")
    return dict(extension_corpus_sha256=digest, added_native=len(new), added_both_teachers=eligible,
                added_too_short_for_teacher=len(new) - eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="append", required=True, nargs=4,
                        metavar=("TARGET_RUN", "C2_RUN", "DSPARK_RUN", "EAGLE_RUN"))
    parser.add_argument("--native-d20", type=Path, help="Require every eligible training member of the sealed D20 pool")
    parser.add_argument("--extend-d20", type=Path, help="Retain the exact earlier full D20 index")
    parser.add_argument("--extension-corpus", type=Path, help="Frozen training-only D50 prompts")
    args = parser.parse_args()
    if bool(args.extend_d20) != bool(args.extension_corpus) or (args.extend_d20 and args.native_d20):
        parser.error("D50 needs a base D20 index and its new corpus")
    parents, known, cohorts = {}, {}, []
    if args.extend_d20:
        base_index = checked(args.extend_d20, "shared_data_index.json")
        if base_index.get("full_d20", {}).get("original_native") != 20_000 or "full_d50" in base_index:
            raise ValueError("Expected a previously sealed full D20 index")
        cohorts.extend(base_index["cohorts"])
    starting_cohorts = len(cohorts)
    cohorts.extend(index_cohort(specs) for specs in args.cohort)
    for cohort in cohorts:
        for key, row in cohort["requests"].items():
            if key in known or parents.setdefault(row["document"], row["split"]) != row["split"]:
                raise ValueError(f"Logical request or parent crosses the recorded cohort split at {key}")
            known[key] = row
        print(cohort["run_ids"], cohort["coverage"], flush=True)
    for key, row in known.items():
        if not row["inherited_output_tokens"]:
            continue
        parent = known.get(row["parent_request_id"])
        if (parent is None or parent["document"] != row["document"] or row["split"] != "train"
                or row["inherited_output_tokens"] != parent["output_tokens"]
                or parent["full_prefix_sha256"] != row["input_sha256"]):
            raise ValueError(f"A new training suffix lacks its original indexed parent path: {key}")
    coverage = {}
    if args.native_d20:
        filename = "d20_generation.json"
        coverage = complete_d20(known, checked(args.native_d20, filename))
        coverage["native_receipt_sha256"] = file_digest(args.native_d20 / filename)
        print("Verified full training scope", coverage, flush=True)
    extension = {}
    if args.extend_d20:
        added = {key: row for cohort in cohorts[starting_cohorts:] for key, row in cohort["requests"].items()}
        extension = complete_d50(added, args.extension_corpus)
        extension["base_index_sha256"] = file_digest(args.extend_d20 / "shared_data_index.json")
        extension["base_native"] = base_index["full_d20"]["original_native"]
        coverage = base_index["full_d20"]
        print("Verified D50 extension", extension, flush=True)
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "shared_data_index.json", dict(
        cohorts=cohorts, distinct_requests=len(known), distinct_source_documents=len(parents),
        **({"full_d20": coverage} if coverage else {}),
        **({"full_d50": extension} if extension else {}),
        document_split_counts=dict(Counter(parents.values())),
        scope="Raw generated-token and projected-teacher files are hashed. The source document is the "
              "statistical split unit. Native winner/consumed rows are verified against projected C2 records "
              "and both official teacher labels where recorded. All three is the strict intersection of "
              "recorded supervision. The optional D50 extension needs both draft teachers for each "
              "eligible new training request.",
    ))


if __name__ == "__main__":
    main()

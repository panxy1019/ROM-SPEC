"""Freeze domain-balanced requests with previously observed long Native outputs."""

from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.corpus import TARGET
from phase4.mixed_panel import DOMAINS
from phase5.recent_natural_panel import EXPOSURES
from phase5.shared_data_index import checked, token_digest


VERSION = "rom-spec-v4-eos-long-confirmation-v1"
RAW = Path("results/raw")
SOURCE = RAW / "P4-R1-D1-generate-rest-001"
CONTEXT = 2048
HORIZON = 1024
PER_DOMAIN = 8


def freeze():
    config = TARGET / "generation_config.json"
    value = json.loads(config.read_text())["eos_token_id"]
    eos = set(value if isinstance(value, list) else [value])
    if not eos:
        raise ValueError("Natural long output requires the published target EOS IDs")
    src = checked(SOURCE, "generation_receipt.json")
    trajectories = SOURCE / "trajectories.jsonl"
    native_digest = file_digest(trajectories)
    argv = src["argv"]
    if (native_digest != src["generated_sha256"] or src["frozen_native"]["mode"] != "native"
            or Path(argv[argv.index("--model-path") + 1]).resolve() != TARGET.resolve()
            or argv[argv.index("--dtype") + 1] != "bfloat16"):
        raise ValueError("Use the original measured greedy Native continuations and frozen target")

    exposed, inputs, evidence = set(), set(), {}
    for run in ("P5-R6-D50-index-002", "P5-R4-confirm-shared-index-001"):
        idx = checked(RAW / run, "shared_data_index.json")
        if run == "P5-R6-D50-index-002" and idx["full_d50"]["added_native"] != 30_000:
            raise ValueError("Exclude the full D50 training corpus")
        for cohort in idx["cohorts"]:
            for row in cohort["requests"].values():
                if run != "P5-R6-D50-index-002" or row["split"] != "confirm":
                    exposed.add(row["document"])
                    inputs.add(row["input_sha256"])
        path = RAW / run / "shared_data_index.json"
        evidence[str(path)] = file_digest(path)

    serving = (*EXPOSURES, ("P5-R2-source-context-002", "source_context_dev.json"),
               ("P5-R7-dspark-recent-natural-panel-001", "recent_natural_arrivals.json"))
    for run, name in serving:
        path = RAW / run / name
        evidence[str(path)] = file_digest(path)
        for row in checked(RAW / run, name)["selection"]:
            exposed.add(row.get("document", row.get("group")))
            if "input_ids" in row:
                inputs.add(token_digest(row["input_ids"]))
            else:
                inputs.update(token_digest(tokens) for tokens in row["contexts"].values())

    pool = defaultdict(list)
    with trajectories.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            tokens, output = row["input_ids"], row["output_ids"]
            if (row["split"] == "confirm" and row["document"] not in exposed
                    and 0 < len(tokens) <= CONTEXT - HORIZON
                    and len(output) >= HORIZON and not eos.intersection(output[:HORIZON - 1])):
                pool[row["domain"]].append(row)
    groups = {}
    for domain in DOMAINS:
        selected = []
        for row in sorted(pool[domain], key=lambda item: sha256(f"{VERSION}/{item['id']}".encode()).digest()):
            token_sha = token_digest(row["input_ids"])
            doc = row["document"]
            if doc in exposed or token_sha in inputs:
                continue
            exposed.add(doc)
            inputs.add(token_sha)
            selected.append(dict(id=f"p5-eos-long/{row['id']}", input_ids=row["input_ids"], domain=domain,
                                 document=doc, source_id=row["id"], prior_native_output_tokens=len(row["output_ids"]),
                                 prior_native_output_sha256=token_digest(row["output_ids"])))
            if len(selected) == PER_DOMAIN:
                break
        if len(selected) != PER_DOMAIN:
            raise ValueError(f"Only {len(selected)} disjoint Native long-output prompts for {domain}")
        groups[domain] = selected
    selection = [groups[domain][i] for i in range(PER_DOMAIN) for domain in DOMAINS]
    return dict(version=VERSION, context_limit=CONTEXT, output_cap=HORIZON, selection=selection,
                source_trajectories=dict(path=str(trajectories), sha256=native_digest,
                                         receipt_sha256=file_digest(SOURCE / "generation_receipt.json")),
                eos_ids=sorted(eos), generation_config_sha256=file_digest(config), exclusion_evidence=evidence,
                scope="Selected solely by past Native output length. Each B4 group has one request per task domain, "
                      "with natural EOS enabled in the new serving runs.")


def load(path):
    observed = json.loads(path.read_text())
    if observed != freeze():
        raise ValueError("The long-output workload differs from its frozen Native eligibility rule")
    return observed


if __name__ == "__main__":
    path = Path(os.environ["ROM_NEXT_RUN"]) / "native_long_output.json"
    result = freeze()
    save_json(path, result)
    print(f"Sealed {len(result['selection'])} disjoint Native long-output requests, SHA-256 {file_digest(path)}",
          flush=True)

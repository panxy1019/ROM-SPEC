"""Freeze an independent natural-EOS workload for the recent-vocabulary DSpark arm."""

from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase3.openloop import PHASE2_RATES, build_traces
from phase4.mixed_panel import DOMAINS, PER_DOMAIN_BLOCK, rows


VERSION = "rom-spec-v4-recent-vocabulary-natural-v1"
RAW = Path("results/raw")
BASE = RAW / "P5-R0-D20-corpus-002" / "corpus.jsonl"
EXTENSION = RAW / "P5-R6-D50-corpus-001" / "corpus.jsonl"
EXPOSURES = (
    ("P5-R2-mixed-panel-001", "mixed_arrivals.json"),
    ("P5-R2-source-context-002", "source_context_confirm.json"),
    ("P5-R3-fixed-panel-001", "fixed_confirm.json"),
    ("P4-R2-dev-service-panel-001", "dev_horizon_panel.json"),
    ("P5-R6-eagle-scaling-panel-001", "scaling_development.json"),
    ("P3-R3-holdout-002", "phase3_natural_arrivals.json"),
    ("P5-R3-ifeval-384-001", "ifeval384_arrivals.json"),
    ("P5-R7-dspark-tail-panel-001", "shortlist_tail_panel.json"),
)
RATES = PHASE2_RATES[:3]
SEEDS = (951431, 951449, 951467)
SLO = (1., .080)
CONTROLS = ("native", "rom", "dflash", "eagle3_official", "dspark", "dspark_shortlist")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def freeze():
    manifests, excluded, inputs = {}, set(), set()
    candidates = defaultdict(list)
    tokenizer = read(BASE.with_name("corpus_receipt.json"))["tokenizer_sha256"]
    for source in (BASE, EXTENSION):
        seal = read(source.with_name("corpus_receipt.json"))
        manifests[str(source)] = file_digest(source)
        if manifests[str(source)] != seal["corpus_sha256"] or tokenizer != seal["tokenizer_sha256"]:
            raise ValueError("The sealed source or target tokenizer changed")
        for row in rows(source):
            if row["split"] == "train":
                excluded.add(row["document"])
                inputs.add(fingerprint(row["input_ids"]))
            elif source == BASE and row["split"] == "confirm" and 0 < len(row["input_ids"]) <= 512:
                candidates[row["domain"]].append(row)
    for run, name in EXPOSURES:
        path = RAW / run / name
        manifests[str(path)] = file_digest(path)
        for row in read(path)["selection"]:
            for key in ("document", "group"):
                if key in row:
                    excluded.add(row[key])
            if "input_ids" in row:
                inputs.add(fingerprint(row["input_ids"]))
            else:
                inputs.update(fingerprint(ids) for ids in row["contexts"].values())

    selection = []
    for seed in SEEDS:
        for domain in DOMAINS:
            ordered = sorted(candidates[domain],
                             key=lambda row: sha256(f"{VERSION}/{seed}/{row['id']}".encode()).digest())
            group = []
            for row in ordered:
                identity = fingerprint(row["input_ids"])
                if row["document"] in excluded or identity in inputs:
                    continue
                excluded.add(row["document"])
                inputs.add(identity)
                group.append(dict(id=f"recent-natural/{row['id']}", source_id=row["id"],
                                  document=row["document"], domain=domain, input_ids=row["input_ids"]))
                if len(group) == PER_DOMAIN_BLOCK:
                    break
            if len(group) != PER_DOMAIN_BLOCK:
                raise ValueError(f"Too few disjoint {domain} prompts at block {seed}")
            selection.extend(group)
    return dict(version=VERSION, source_fingerprints=manifests, tokenizer_sha256=tokenizer, selection=selection,
                smoke=False, seeds=list(SEEDS), rates=list(RATES), context_cap=1024, obey_eos=True,
                ttft_slo_s=SLO[0], tpot_slo_s=SLO[1], traces=build_traces(selection, RATES, SEEDS),
                scope="Three independent task-balanced arrival blocks from frozen confirmation sources. "
                      "The panel excludes training and the prespecified prior serving panels by document and input IDs.")


def verify_dspark_pair(receipts):
    from phase5.evidence_bundle import dspark_model_identity

    names = ("dspark", "dspark_shortlist", "dspark_recent")
    if not set(names) <= receipts.keys():
        raise ValueError("Need the original DSpark and both controlled vocabulary variants")
    full, indexed, recent = (receipts[name]["deployment"] for name in names)
    if any(dspark_model_identity(variant) != dspark_model_identity(full) for variant in (indexed, recent)):
        raise ValueError("The official DSpark checkpoint differs across vocabulary modes")
    shortlisted = indexed["phase5_dspark_shortlist"]
    expected = shortlisted | {"fallback": "recent_verified_vocabulary_128"}
    if "fallback" in shortlisted or recent["phase5_dspark_shortlist"] != expected:
        raise ValueError("The only allowed change from the indexed vocabulary is verified-prefix augmentation")


def load(path):
    actual = read(path)
    if actual != freeze():
        raise ValueError("Recent-vocabulary confirmation differs from its frozen source cohort")
    return actual


if __name__ == "__main__":
    path = Path(os.environ["ROM_NEXT_RUN"]) / "recent_natural_arrivals.json"
    data = freeze()
    save_json(path, data)
    print("Sealed", len(data["selection"]), "disjoint natural-EOS prompts,", len(data["traces"]),
          "paired blocks across three rates,", file_digest(path), flush=True)

"""Freeze unseen early and late Native prefixes for the EAGLE scaling contrast."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase4.corpus import TARGET
from phase4.dev_panel import DOMAINS, SOURCE, make_prompts
from phase4.teacher_bank import input_rows
from phase5.shared_data_index import checked


VERSION = "rom-spec-v4-eagle-scaling-development-v1"
RAW = Path("results/raw")
EAGLE_CHECKPOINT_DEV = ("P5-R1-dspark-teacher-head-001", "P5-R2-D20-early-dspark-001")
SOURCE_CONTEXT = RAW / "P5-R2-source-context-002" / "source_context_dev.json"
OFFSETS = (0, 512)
PROMPTS_PER_CELL = 8


def checkpoint_dev_parents():
    parents, archives = set(), {}
    for tag in EAGLE_CHECKPOINT_DEV:
        directory = RAW / tag
        manifest = checked(directory, "teacher_capture.json")
        path = directory / "dev-draft-teacher.pt"
        digest = file_digest(path)
        if digest != manifest["reports"]["dev"]["sha256"]:
            raise ValueError(f"The checkpoint development rows changed at {path}")
        rows = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        parents.update(row["document"] for row in rows)
        archives[str(path)] = digest
    return parents, archives


def freeze():
    parents, checkpoint_dev = checkpoint_dev_parents()
    earlier = make_prompts(SOURCE)["selection"]
    parents.update(row["group"] for row in earlier)
    source_context = json.loads(SOURCE_CONTEXT.read_text(encoding="utf-8"))
    parents.update(row["document"] for row in source_context["selection"])

    observed, sources = input_rows([SOURCE])
    target_config = TARGET / "generation_config.json"
    ids = json.loads(target_config.read_text(encoding="utf-8"))["eos_token_id"]
    eos = set(ids if isinstance(ids, list) else [ids])
    groups = {}
    # Fill the late stratum first because it has fewer eligible independent trajectories.
    for offset in reversed(OFFSETS):
        for domain in DOMAINS:
            eligible = [r for r in observed.values() if r["split"] == "dev" and r["domain"] == domain]
            group = []
            for row in sorted(eligible, key=lambda r: sha256(f"{VERSION}/{offset}/{r['id']}".encode()).digest()):
                prefix = row["output_ids"][:offset]
                tokens = row["input_ids"] + prefix
                if (row["document"] in parents or len(row["output_ids"]) < offset + 8
                        or not tokens or len(tokens) > 1536 or eos.intersection(prefix)):
                    continue
                parents.add(row["document"])
                group.append(dict(id=f"p5-scale/{offset}/{row['id']}", source_id=row["id"],
                                  document=row["document"], domain=domain,
                                  continuation_offset=offset, input_ids=tokens))
                if len(group) == PROMPTS_PER_CELL:
                    break
            if len(group) != PROMPTS_PER_CELL:
                raise ValueError(f"Only {len(group)} disjoint development prefixes at {domain}/{offset}")
            groups[offset, domain] = group
    selection = [groups[offset, domain][i] for offset in OFFSETS
                 for i in range(PROMPTS_PER_CELL) for domain in DOMAINS]
    return dict(version=VERSION, selection=selection, native_source=sources[0], checkpoint_dev=checkpoint_dev,
                source_context_sha256=file_digest(SOURCE_CONTEXT), generation_config_sha256=file_digest(target_config),
                scope="Two 32-request development strata, starting at a fresh prompt or 512 actual Native "
                      "output tokens. Each fixed batch contains a single offset and a balanced task mixture.")


def load(path):
    actual = json.loads(path.read_text(encoding="utf-8"))
    if actual != freeze():
        raise ValueError("The EAGLE scaling panel differs from the frozen Native development prefixes")
    return actual["selection"]


def select_geometry():
    from phase4.horizon_report import index
    from phase5.select import REFERENCE, choose

    ref, pairs, _ = index(RAW / REFERENCE)
    runs = [f"P5-R6-eagle-dev-d50-operator-q{width}-001" for width in (4, 6)]
    result = choose("d50_operator", runs, ref, pairs)
    return dict(**result, reference=REFERENCE, reference_sha256=file_digest(RAW / REFERENCE / "horizon_results.json"),
                scope="Select physical geometry from short development timing before reading scaling-panel output.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--select-geometry", action="store_true")
    args = cli.parse_args()
    out = Path(os.environ["ROM_NEXT_RUN"])
    if args.select_geometry:
        result = select_geometry()
        save_json(out / "selected.json", result)
        print(result["winner"]["run"], flush=True)
    else:
        path = out / "scaling_development.json"
        panel = freeze()
        save_json(path, panel)
        print(f"Froze {len(panel['selection'])} verified early and late requests with SHA-256 {file_digest(path)}",
              flush=True)

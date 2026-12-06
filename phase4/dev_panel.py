"""Build a small real-engine tuning panel exclusively from immutable D1 dev requests."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.teacher_bank import input_rows


VERSION = "rom-spec-v3-development-horizon-v1"
DOMAINS = ("math", "code", "qa", "instruction")
SOURCE = Path("results/raw/P4-R0-D1-generate-001/trajectories.jsonl")


def make_prompts(source):
    rows, receipts = input_rows([source])
    rows = [row for row in rows.values() if row["split"] == "dev"]
    selected = []
    used_groups = set()
    for suffix, consumed in (("initial",0),("offset256",256)):
        for domain in DOMAINS:
            group=sorted((row for row in rows if row["domain"]==domain),
                         key=lambda row:sha256(f"p4-dev-panel/{suffix}/{row['id']}".encode()).digest())
            chosen = 0
            for row in group:
                if row["document"] in used_groups or len(row["output_ids"]) < consumed+8:
                    continue
                ids=row["input_ids"]+row["output_ids"][:consumed]
                if len(ids)>768 or any(v in (151643,151645) for v in row["output_ids"][:consumed]):
                    continue
                used_groups.add(row["document"])
                chosen+=1
                selected.append(dict(id=f"{suffix}/{row['id']}",original_id=row["id"],
                                     group=row["document"],input_ids=ids,continuation_offset=consumed,
                                     domain=domain))
                if chosen==2:
                    break
            if chosen!=2:
                raise ValueError(f"Not enough disjoint dev tasks for {suffix}/{domain}")
    return dict(version=VERSION,selection=selected,source=receipts[0],
                allowed_roles=["dev"],scope="Eight new prompts plus eight distinct prompts ending at real offset 256.")


def load(path):
    panel=json.loads(path.read_text())
    if panel!=make_prompts(Path(panel["source"]["path"])):
        raise ValueError("Unverified D1 development panel")
    return panel["selection"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])/"dev_horizon_panel.json"
    save_json(out,make_prompts(args.source))
    print(f"Prepared {len(load(out))} independent development prompts with SHA-256 {file_digest(out)}",flush=True)


if __name__=="__main__":
    main()

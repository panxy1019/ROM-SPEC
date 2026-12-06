"""Recheck exact Phase I artifacts and local model/drafter bytes on the research node."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

from benchmarks.next_sglang_inputs import MODEL
from benchmarks.paired_rom import file_digest, save_json
from phase2.baseline_manifest import PHASE_I, PHASE_I_COMMIT, TRACE


LEGACY=Path("/data/panxy/rom-spec/results/paper_artifacts/icml_latex")
LEGACY_SHA={
    "main.tex":"0c9aac89d832fd02716915b14509890868fba70fff2dae8c62c5a5ab366e851a",
    "main.pdf":"e998a8f611c7f91c6790e1e43e45e9fad6268e5eacb310be0b4c8c405615ef0c",
    "rom_spec_icml_source.zip":"8dbfa51c7acaa771cad2e73b2c5b7a7f8f2072538158a6ab6518e53a63ac8aa2",
}


def checked(path,expected,declared=None):
    p=Path(path)
    storage=p.stat().st_size
    digest=file_digest(p)
    if (declared is not None and declared!=storage) or digest.lower()!=expected.lower():
        raise ValueError(f"Preserved file differs from the recorded content: {p}")
    return dict(resolved_path=str(p.resolve()),bytes=storage,sha256=digest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--include-target-shards",action="store_true")
    args=p.parse_args()
    phase1_commit=subprocess.check_output(["git","-C",str(PHASE_I),"rev-parse","refs/heads/codex/icml-next"],text=True).strip()
    if phase1_commit!=PHASE_I_COMMIT:
        raise ValueError("Historical branch no longer names the frozen commit")
    manifest=Path("PHASE2_BASELINE_MANIFEST.json")
    contract=json.loads(manifest.read_text())
    work=[]
    for key in ("frozen_pdf","frozen_latex"):
        entry=contract[key]
        work.append((entry["path"],entry["sha256"],entry["bytes"]))
    work.extend((LEGACY/name,digest,None) for name,digest in LEGACY_SHA.items())
    work.extend((entry["receipt"]["path"],entry["receipt"]["sha256"],entry["receipt"]["bytes"])
                for entry in contract["historical_modes"].values())
    work.extend((entry["path"],entry["sha256"],entry["bytes"])
                for entry in (contract["serving_inputs"]["trace"],contract["serving_inputs"]["development"]))
    work.extend((entry["path"],entry["sha256"],entry["bytes"])
                for entry in [contract["draft_checkpoints"]["rom"],*
                              [contract["draft_checkpoints"][name]["loaded_weights"] for name in ("dflash","eagle3")]])
    target=[]
    for item in contract["target_files"]:
        full=MODEL/item["file"]
        if full.suffix==".safetensors" and not args.include_target_shards:
            continue
        expected=item["published_sha256"] if full.suffix==".safetensors" else item["rehashed_sha256"]
        if expected:
            target.append((full,expected,item["bytes"]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        verified=list(pool.map(lambda entry:checked(*entry),work+target))
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"phase1_preservation.json",dict(phase_i_commit=phase1_commit,phase2_manifest_sha256=file_digest(manifest),
              original_arrivals_sha256=file_digest(TRACE),full_target_shards=args.include_target_shards,
              files=verified))
    print(f"Verified the Phase I branch and {len(verified)} files with exact content SHA-256.",flush=True)


if __name__=="__main__":
    main()

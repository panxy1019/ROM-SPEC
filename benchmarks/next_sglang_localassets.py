"""Materialize verified upstream serving source and kernels in node-local scratch."""
import json
import os
from pathlib import Path
import shutil
import tarfile
import zipfile

from benchmarks.next_stage_sglang import ROOT, WHEEL, WHEEL_HASH, COMMIT
from benchmarks.paired_rom import file_digest, save_json

PROOF=Path("results/raw/E1-sglang-source-stage-003/source_manifest.json")


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    manifest=json.loads(PROOF.read_text())
    stage=Path("/tmp/rom-spec-icml-next-sglang")
    stage.mkdir(exist_ok=True,mode=0o700)
    if stage.stat().st_uid!=os.geteuid() or stage.is_symlink():
        raise ValueError("Unexpected owner for the node-local serving directory")
    transfers=(("source.tar.gz",manifest["source_sha256"]),(WHEEL,WHEEL_HASH))
    for name,hash_ in transfers:
        local=stage/name
        if not local.exists():
            shutil.copyfile(ROOT/name,local)
        if file_digest(local)!=hash_:
            raise ValueError(f"Asset transfer differs from the recorded published receipt for {name}")
    specdir=f"sglang-{COMMIT}"
    with tarfile.open(stage/"source.tar.gz") as pack:
        begin=f"{specdir}/python/sglang/"
        for member in pack:
            if member.isfile() and member.name.startswith(begin):
                target=stage/member.name
                if not target.resolve().is_relative_to(stage.resolve()):
                    raise ValueError("Invalid pinned source entry")
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open("wb") as dest, pack.extractfile(member) as source:
                    shutil.copyfileobj(source,dest)
    site=stage/"site"
    site.mkdir(exist_ok=True)
    with zipfile.ZipFile(stage/WHEEL) as pack:
        if any(not (site/name).resolve().is_relative_to(site.resolve()) for name in pack.namelist()):
            raise ValueError("Invalid pinned wheel entry")
        pack.extractall(site)
    local_manifest=dict(source_python=str(stage/specdir/"python"),kernel_site=str(site),
                        source_commit=COMMIT,inputs={n:d for n,d in transfers})
    (stage/"runtime.json").write_text(json.dumps(local_manifest,indent=2)+"\n")
    save_json(out/"local_runtime.json",local_manifest)


if __name__=="__main__":
    main()

"""Resolve the pinned source launcher's missing public Python imports."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.next_sglang_dependencies import MIRROR, ROOT, verify_report
from benchmarks.paired_rom import save_json


def main(packages,no_deps):
    out=Path(os.environ["ROM_NEXT_RUN"])
    work=Path("/tmp/rom-spec-icml-next-sglang")
    work.mkdir(exist_ok=True,mode=0o700)
    if work.stat().st_uid!=os.geteuid() or work.is_symlink():
        raise ValueError("Unexpected owner for the private local environment")
    target=work/f"imports-{out.name}"
    target.mkdir(exist_ok=True)
    env={**os.environ,"TMPDIR":str(work),"PIP_CACHE_DIR":str(work/"cache")}
    subprocess.run([sys.executable,"-m","pip","install","--only-binary=:all:","--no-compile",
                    "--index-url",MIRROR,"--timeout","10","--retries","2","--target",str(target),
                    "--report",str(out/"pip_report.json"),*(("--no-deps",) if no_deps else ()),*packages],check=True,env=env)
    hashes=verify_report(json.loads((out/"pip_report.json").read_text()))
    data=dict(artifact_root=str(target),primary=packages,verified_pypi_sha256=hashes)
    save_json(out/"dependencies.json",data)
    dest=ROOT/"secondary-imports"
    dest.mkdir(exist_ok=True)
    save_json(dest/f"{out.name}.json",data)
    print(f"Staged and verified {len(hashes)} secondary Python wheels",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-deps",action="store_true")
    parser.add_argument("packages",nargs="+")
    args=parser.parse_args()
    main(args.packages,args.no_deps)

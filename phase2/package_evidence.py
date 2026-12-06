"""Create and verify a portable Phase II source and compact evidence archive."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile


SOURCES=("phase2","benchmarks","src","reproduce","configs","reports/phase2",
         "EXPERIMENT_REGISTRY.yaml","PHASE2_BASELINE_MANIFEST.json","RESEARCH_GOAL.md","GOAL_REVIEW.md")


def digest(body):
    return hashlib.sha256(body).hexdigest()


def safe(name):
    p=PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and "\\" not in name and name!="MANIFEST.json"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--evidence",nargs="+",required=True)
    args=parser.parse_args()
    root=Path.cwd().resolve()
    out=args.out
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix(".unverified.zip")
    sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    cmd=["git","archive","--format=zip",sha,*SOURCES]
    tracked=subprocess.check_output(cmd)
    files={}
    with zipfile.ZipFile(BytesIO(tracked)) as archive:
        for name in archive.namelist():
            if not name.endswith("/") and safe(name):
                files[name]=archive.read(name)
    extra=["EXPERIMENT_LOG.md",*args.evidence]
    for item in extra:
        path=Path(item)
        name=path.as_posix()
        resolved=path.resolve()
        if (not safe(name) or root not in resolved.parents or not resolved.is_file()
                or resolved.stat().st_size>25*1024*1024 or name in files):
            raise ValueError(f"Unexpected or oversized evidence member {item}")
        files[name]=resolved.read_bytes()

    index=dict(phase="ROM-Spec Phase II",git_commit=sha,
               members={name:dict(bytes=len(body),sha256=digest(body)) for name,body in sorted(files.items())},
               externally_retained="Raw per-request traces, profiler records and model checkpoints in cluster results/raw. "
                                   "Use PHASE2_BASELINE_MANIFEST.json and the experiment receipts to locate them.")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,body in sorted(files.items()):
            archive.writestr(name,body)
        archive.writestr("MANIFEST.json",json.dumps(index,indent=2,ensure_ascii=False)+"\n")
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None or set(archive.namelist())!=set(files)|{"MANIFEST.json"}:
            raise RuntimeError("Archive directory or CRC check failed")
        index_check=json.loads(archive.read("MANIFEST.json"))
        for name,receipt in index_check["members"].items():
            value=archive.read(name)
            if digest(value)!=receipt["sha256"] or len(value)!=receipt["bytes"]:
                raise RuntimeError(f"Archive member changed at {name}")
    temp.replace(out)
    print(f"Verified {len(files)} content-addressed archive members from {sha[:12]}: {out}",flush=True)


if __name__=="__main__":
    main()

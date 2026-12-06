"""Summarize the registered Phase II experiments without counting older linked results."""

import argparse
import json
import os
from pathlib import Path
import re

from benchmarks.paired_rom import file_digest, save_json


def include(run):
    out=Path("results/raw")/run
    return out.is_dir() and not out.is_symlink()


def index(root,registry,log):
    specification=registry.read_text()
    registered=re.findall(r"^  - id: (P2-[^\s]+)\s*\n(?:(?!^  - id: ).*\n)*?^    command: (.*)$",
                          specification,re.M)
    commands=dict(registered)
    if len(commands)!=len(registered):
        raise ValueError("The registry contains repeated Phase II identifiers")
    stream=[]
    log_lines=log.read_text().splitlines()
    for line in log_lines:
        keys=line.split(maxsplit=2)
        if len(keys)==3 and keys[1].startswith("P2-"):
            stream.append(keys)
    events={}
    for ts,run,state in stream:
        events.setdefault(run,[]).append(dict(utc=ts,status=state))

    files={}
    active=[]
    total=0
    for run,command in commands.items():
        path=root/run
        if not include(run):
            files[run]=dict(state="not_dispatched",command=command)
            continue
        status=path/"status"
        state=status.read_text().strip() if status.is_file() else "status_missing"
        wall=path/"wall_seconds"
        seconds=int(wall.read_text()) if wall.is_file() else None
        if command.startswith("bash reproduce/run.sh "):
            resource=command.split()[2]
        else:
            resource="gpu" if (path/"gpu_before.csv").is_file() else None
        runtime=path/"code_commit.txt"
        register=path/"registered_code_commit.txt"
        rc=runtime.read_text().strip() if runtime.is_file() else None
        reg=register.read_text().strip() if register.is_file() else None
        files[run]=dict(state=state,command=command,wall_seconds=seconds,
                        reservation_seconds=seconds if resource=="gpu" else None,resource=resource,
                        scheduler_events=events.get(run,[]), code_sha=rc, registration_sha=reg)
        if resource=="gpu" and seconds is not None:
            total+=seconds
        if state in ("waiting_for_a40","running","planned","status_missing"):
            active.append(run)
    support=("status","receipt.json","source_receipt.json","summary.json","cpu_checks.json","sample_check.json",
             "comparison.json","block_report.json","preflight.json")
    unknown=sorted(p for p in root.glob("P2-*") if p.is_dir() and not p.is_symlink() and p.name not in commands)
    extra={}
    for run in unknown:
        witnesses={}
        for key in support:
            file=run/key
            if file.is_file():
                witnesses[key]=dict(bytes=file.stat().st_size,sha256=file_digest(file))
        extra[run.name]=dict(reported_state=(run/"status").read_text().strip() if (run/"status").is_file() else None,
                             compact_receipts=witnesses)
    return dict(runs=files,exclusive_wrapper_gpu_seconds=total,
                exclusive_wrapper_gpu_hours=total/3600, active=active,
                separately_recorded=list(extra),separate_receipts=extra,
                registry_sha256=file_digest(registry),experiment_log_sha256=file_digest(log),
                scope="A40 time runs from exclusive wrapper start to return including startup and cleanup. "
                      "Device-active GPU time and training-step time are available in specific runs. "
                      "Waiting and Phase I symlinked data are excluded.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    report=index(Path("results/raw"),Path("EXPERIMENT_REGISTRY.yaml"),Path("EXPERIMENT_LOG.md"))
    out=args.output or Path(os.environ["ROM_NEXT_RUN"])/"experiment_index.json"
    save_json(out,report)
    counts={}
    for detail in report["runs"].values():
        state=detail["state"]
        counts[state]=counts.get(state,0)+1
    print(json.dumps(dict(counts=counts,wrapper_gpu_hours=report["exclusive_wrapper_gpu_hours"],
                          separate=report["separately_recorded"])),flush=True)


if __name__=="__main__":
    main()

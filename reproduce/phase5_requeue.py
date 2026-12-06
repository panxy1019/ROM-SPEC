"""Recover an admitted-but-never-dispatched wrapper run from its original registry command."""

import os
from pathlib import Path
import shlex
import sys


def main():
    run=sys.argv[1]
    root=Path.cwd()
    path=root/"results/raw"/run
    if (path/"status").read_text().strip()!="waiting_for_a40" or (path/"wall_seconds").exists():
        raise ValueError("Only a wait-only attempt is eligible for admission recovery")
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            command=(proc/"cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
        if command[:4]==[b"bash",b"reproduce/run.sh",b"gpu",run.encode()]:
            raise ValueError("The earlier runner remains live")
    observed=path/"code_commit.txt"
    if observed.exists():
        if observed.stat().st_size or "HEAD: command not found" not in (path/"run.log").read_text():
            raise ValueError("This attempt has evidence of actual dispatch")
        observed.rename(path/"interrupted_empty_code_commit.txt")
    args=shlex.split((path/"command.txt").read_text())
    env=os.environ.copy()
    env["ROM_PHASE2_RESUME_WAITING"]="1"
    os.execvpe("bash",["bash","reproduce/run.sh","gpu",run,*args[1:]],env)


if __name__=="__main__":
    main()

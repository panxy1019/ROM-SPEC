"""Transfer one verified wait-only attempt to the common FIFO, keeping its exact command."""

import os
from pathlib import Path
import shlex
import signal
import sys
import time


def waiting_helper(parent,project_lock):
    children=Path(f"/proc/{parent}/task/{parent}/children").read_text().split()
    for value in children:
        proc=Path("/proc")/value
        try:
            args=proc.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            wait=proc.joinpath("wchan").read_text()
        except FileNotFoundError:
            continue
        if (args == [b"flock",b"-x",b"8"] and ("locks_lock_inode" in wait or wait=="wait_woken")
            and (proc/"fd/8").resolve() == project_lock):
            return int(value)
    raise ValueError("Expected a live wait-only project lock helper")


def main():
    root=Path.cwd().resolve()
    job=sys.argv[1]
    parent=int(sys.argv[2])
    spec=root/"results/raw"/job
    status=spec/"status"
    original=spec/"command.txt"
    if status.read_text().strip()!="waiting_for_a40" or (spec/"code_commit.txt").exists():
        raise ValueError("An actual dispatched job must keep its original attempt")
    cmd=Path(f"/proc/{parent}/cmdline").read_bytes().split(b"\0")
    if cmd[:4]!=[b"bash",b"reproduce/run.sh",b"gpu",job.encode()] or Path(f"/proc/{parent}/cwd").resolve()!=root:
        raise ValueError("The identified wrapper does not own this exact waiting v4 attempt")
    args=shlex.split(original.read_text())
    if cmd[4:-1]!=[x.encode() for x in args[1:]]:
        raise ValueError("The effective registered experiment differs from the blocked wrapper")
    helper=waiting_helper(parent,(root.parent.parent/"runtime/gpu.lock").resolve())
    if not (spec/"code_commit.txt").exists() and status.read_text().strip()=="waiting_for_a40":
        os.kill(helper,signal.SIGTERM)
    for _ in range(20):
        if not Path(f"/proc/{parent}").is_dir():
            break
        time.sleep(.25)
    else:
        raise RuntimeError("The old wrapper did not retire. Keep the original experiment intact.")
    if (spec/"code_commit.txt").exists():
        raise RuntimeError("The original attempt started as the wait worker changed state")
    env=os.environ.copy()
    env["ROM_PHASE2_RESUME_WAITING"]="1"
    os.execvpe("bash",["bash","reproduce/run.sh","gpu",job,*args[1:]],env)


if __name__=="__main__":
    main()

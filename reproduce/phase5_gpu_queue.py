"""Admit this A40 worktree's runs in creation order before taking the project lock."""

import fcntl
import os
from pathlib import Path
import sys
import time


def main():
    root=Path(f"/tmp/rom-spec-phase5-a40-{os.getuid()}")
    root.mkdir(mode=0o700,exist_ok=True)
    if root.is_symlink() or root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
        raise ValueError("The queue must use the worktree's private node-local directory")
    pid=os.getpid()
    ticket=root/f"{time.monotonic_ns():024d}.{pid}"
    fd=int(sys.argv[1])
    os.fstat(fd)
    ticket.touch(exist_ok=False)
    try:
        while True:
            jobs=sorted(root.iterdir())
            while jobs:
                head=jobs[0]
                owner=int(head.name.rsplit(".",1)[1])
                if owner==pid:
                    try:
                        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        return
                    except BlockingIOError:
                        break
                if Path(f"/proc/{owner}").is_dir():
                    break
                head.unlink(missing_ok=True)
                jobs.pop(0)
            time.sleep(.25)
    finally:
        ticket.unlink(missing_ok=True)


if __name__=="__main__":
    main()

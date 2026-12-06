"""Run the existing independent greedy, beam, and budgeted verifier oracles."""
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
import transformers

from benchmarks.paired_rom import save_json

CHECKS = ("check_verify", "check_beam", "check_budgeted_tree", "check_certificate_verify",
          "check_stacked_cache", "check_retiring_verifier")


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    results = []
    for check in CHECKS:
        cmd = [sys.executable, "-u", "-m", f"benchmarks.{check}"]
        start = perf_counter()
        log = out / f"{check}.log"
        with log.open("x") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False)
        results.append(dict(check=check, argv=cmd, status=result.returncode, seconds=perf_counter() - start))
        print(check, result.returncode, flush=True)
    save_json(out / "cpu_checks.json", dict(torch=torch.__version__, transformers=transformers.__version__,
                                             results=results))
    if any(row["status"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

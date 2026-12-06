"""Index reproducible run receipts and charge wall time reserved for registered A40 work."""
import csv
import os
import shlex
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from benchmarks.paired_rom import file_digest, save_json


def text(path):
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    registry=Path("EXPERIMENT_REGISTRY.yaml")
    plans=yaml.safe_load(registry.read_text(encoding="utf-8"))["runs"]
    seen=set()
    rows=[]
    budget=defaultdict(int)
    for plan in plans:
        run=plan["id"]
        if run in seen:
            raise ValueError(f"Run identity was registered twice: {run}")
        seen.add(run)
        if run==out.name:
            continue
        run_path=Path("results/raw")/run
        command=shlex.split(plan.get("command",""))
        if "reproduce/run.sh" in command:
            resource=command[command.index("reproduce/run.sh")+1]
        else:
            resource=None
        status=text(run_path/"status")
        wall=text(run_path/"wall_seconds")
        recorded_resource="gpu" if (run_path/"gpu_before.csv").exists() else resource
        if wall and recorded_resource=="gpu":
            budget[plan["phase"]]+=int(wall)
        rows.append(dict(run=run, phase=plan["phase"], status=status or "registered",
                         resource=recorded_resource, wall_seconds=wall, retry_of=plan.get("retry_of"),
                         code_commit=text(run_path/"code_commit.txt"), directory=str(run_path),
                         command=plan.get("command")))
    with (out/"run_index.csv").open("x",encoding="utf-8",newline="") as fio:
        schema=list(rows[0])
        writer=csv.DictWriter(fio,fieldnames=schema)
        writer.writeheader()
        writer.writerows(rows)
    breakdown={phase:seconds/3600 for phase,seconds in sorted(budget.items())}
    summary=dict(
        registry_sha256=file_digest(registry),
        indexed=len(rows), statuses=dict(Counter(row["status"] for row in rows)),
        wall_hours_reserved_a40_total=sum(budget.values())/3600,
        wall_hours_reserved_a40_by_phase=breakdown,
        scope="Sum of wall_seconds for logged registered A40 runs, including model startup, measurement, "
              "shutdown, and failures with a wall receipt. Waiting for the device lock and standalone "
              "toolchain work are outside this total. The total describes reservation time including non-kernel work.",
    )
    save_json(out/"run_index_summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()

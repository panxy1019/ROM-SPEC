"""Small measurement of diagnostic writes outside the inference critical-path run."""
import json
import os
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from benchmarks.paired_rom import save_json


def point(where, count=300):
    record=json.dumps(dict(event="commit",rid="p4-io-diagnostic",slot=6,generation=1,start=594,end=597))+"\n"
    with TemporaryDirectory(dir=where,prefix="p4-audit-latency-") as dir_:
        path=Path(dir_)/"audit.jsonl"
        times=[]
        for _ in range(count):
            ts=perf_counter_ns()
            with path.open("a",encoding="utf-8") as f:
                f.write(record)
            times.append((perf_counter_ns()-ts)/1e6)
        return dict(writes=len(times),p50_ms=median(times),p95_ms=quantiles(times,n=20)[18],
                    mean_ms=sum(times)/len(times),row_bytes=len(record))


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    stats=dict(cluster_run_storage=point(out),node_local_tmp=point("/tmp"),
               scope="Open append and close for each audit record; these diagnostics are excluded from performance.")
    save_json(out/"audit_storage_latency.json",stats)
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    main()

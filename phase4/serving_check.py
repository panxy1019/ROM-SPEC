"""Check verified-cache ownership and reference decoding on an exact paired live panel."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from benchmarks.paired_rom import save_json


def outputs(path):
    data = json.loads((path / "horizon_results.json").read_text())
    return {row["meta_info"]["id"]: row["output_ids"] for case in data["cases"] for row in case["rows"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("control",type=Path)
    args=p.parse_args()
    graphs = [json.loads(line) for line in (args.run/"drafter_graph.jsonl").open()]
    if not {1,4,16} <= {row["bucket"] for row in graphs if row["event"]=="first_replay"}:
        raise ValueError("The complete B=1/4/16 proposal graphs did not replay")
    audit = [json.loads(line) for line in (args.run/"rom_v3_cache.jsonl").open()]
    used, counts = {},Counter()
    max_steps=Counter()
    retired=0
    for x in audit:
        key=x["slot"]
        ident=x["rid"],x["generation"]
        event=x["event"]
        counts[event]+=1
        if event == "prefill":
            if key in used or x["retained"] < 1:
                raise ValueError("Target assigned a duplicate active slot or empty ROM history")
            used[key]=ident,x["end"]
        elif event == "free":
            if used.pop(key)[0] != ident:
                raise ValueError("A different request freed the active ROM history")
            retired=max(retired,x["generation"])
        elif event == "commit":
            if used[key] != (ident,x["start"]) or x["end"] <= x["start"]:
                raise ValueError("The observed path did not extend its own committed prefix")
            used[key]=ident,x["end"]
            max_steps[x["end"]-x["start"]]+=1
        else:
            raise ValueError(f"Unknown audit event {event}")
    if used or counts["commit"]<1 or retired<2:
        raise ValueError("Live ring wrap and target slot recycling were not exercised")
    candidate, control = outputs(args.run), outputs(args.control)
    if candidate.keys()!=control.keys() or len(candidate)!=48:
        raise ValueError("Missing complete paired generations")
    disagreements=sorted(key for key in candidate if candidate[key]!=control[key])
    result=dict(paired=len(candidate),identical=len(candidate)-len(disagreements),
                disagreements=disagreements,lifecycle=counts,observed_commit_counts=max_steps,
                greatest_slot_generation=retired,active_after_drain=len(used),graph_events=graphs)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"checked.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="graph_events"}),flush=True)


if __name__ == "__main__":
    main()

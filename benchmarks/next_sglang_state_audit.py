"""Check observed ROM state ownership, tree ancestry and each committed request prefix."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json


def compare_allocator(lifecycle, rom_events):
    decode = []
    operations = None
    for event in lifecycle:
        kind = event["event"]
        if kind == "scheduled":
            if operations is not None:
                raise ValueError("The allocator trace started a new batch before the previous result")
            if event["mode"] == "DECODE":
                operations = dict(ids=event["request_ids"], prefix=event["logical_lengths"], allocations=[], releases=[])
        elif operations is not None and kind in ("kv_alloc", "kv_free"):
            key = "allocations" if kind == "kv_alloc" else "releases"
            operations[key].append(event["locs"])
        elif operations is not None and kind == "result":
            decode.append(operations)
            operations = None
    verified = [row for row in rom_events if row["phase"] == "verify"]
    for observed, planned in zip(decode, verified, strict=True):
        if ([row["req"] for row in planned["rows"]] != observed["ids"]
                or [row["consumed"] for row in planned["rows"]] != observed["prefix"]):
            raise ValueError("The ROM and allocator disagree about decode order and prefixes")
        if observed["allocations"] != [planned["allocated"]]:
            raise ValueError("The verifier did not use the allocator's exact physical slot list")
        if not observed["releases"] or sorted(observed["releases"][0]) != sorted(planned["released"]):
            raise ValueError("The first allocator release of the round did not discard the rejected slots")
    return len(verified)


def check(run_dir):
    data=json.loads((run_dir/"smoke_result.json").read_text())
    stream={r["id"]:r for r in data["rows"]}
    raw=run_dir/"rom_trace.jsonl"
    events=[json.loads(line) for line in raw.read_text().splitlines()]
    consumed={}
    completed=set()
    caps=[quota for quota in (4, 8, 12, 16, 28) if quota<=min(
        event["cap"] for event in events if event["phase"]=="verify")]
    retention={quota:0 for quota in caps}
    row_passes=0
    matches=0
    query_slots=0
    seen_rounds=[]
    for e in events:
        live=[v for v in e["rows"] if v["req"] in stream]
        if e["phase"]=="prefill":
            for row in live:
                who=row["req"]
                n=stream[who]["input_tokens"]
                if row["consumed"]!=n or who in consumed:
                    raise ValueError("A smoke prefill did not establish a new request at its true prefix")
                consumed[who]=n
            continue
        if e["phase"]!="verify":
            raise ValueError("Unknown ROM trace event")
        if len(e["allocated"])!=e["cap"]*len(e["rows"]):
            raise ValueError("Allocated KV slots differ from the actual physical verification shape")
        if sorted(e["kept"]+e["released"])!=sorted(e["allocated"]) or len(set(e["allocated"]))!=len(e["allocated"]):
            raise ValueError("Verified and unused slots are not a partition")
        if live:
            seen_rounds.append(sorted(x["req"] for x in live))
        slot_position={slot:i for i,slot in enumerate(e["allocated"])}
        paths=[[] for _ in e["rows"]]
        for slot in e["kept"]:
            row,node=divmod(slot_position[slot],e["cap"])
            paths[row].append(node)
        for row,nodes in zip(e["rows"],paths,strict=True):
            who=row["req"]
            if who not in stream:
                continue
            if who in completed or row["consumed"]!=consumed[who]:
                raise ValueError("A previously completed request reappeared or changed its cached prefix")
            if (not nodes or nodes[0]!=0 or len(nodes)!=1+row["accepted"]
                    or row["committed_cache"]!=row["consumed"]+len(nodes)):
                raise ValueError("The committed path length disagrees with the verifier counters")
            if any(row["parents"][child]!=parent for parent,child in zip(nodes,nodes[1:])):
                raise ValueError("Committed KV slots do not form a chain of ancestors")
            start=row["consumed"]-stream[who]["input_tokens"]
            ref=stream[who]["output_ids"][start:start+len(nodes)]
            if [row["tokens"][node] for node in nodes]!=ref:
                raise ValueError("The cached tokens differ from the tokens actually emitted for this request")
            consumed[who]=row["committed_cache"]
            row_passes+=1
            matches+=row["accepted"]
            for quota in caps:
                prefix_to_keep=next((i for i,node in enumerate(nodes) if node>=quota),len(nodes))
                retention[quota]+=prefix_to_keep-1
            query_slots+=e["cap"]
            if row["finished"]:
                completed.add(who)
    if completed!=set(stream) or len({tuple(x) for x in seen_rounds})<2:
        raise ValueError("The tested requests did not complete with changes in scheduled membership")
    if any(consumed[rid]!=row["input_tokens"]+len(row["output_ids"])-1 for rid,row in stream.items()):
        raise ValueError("The last committed prefix is misaligned with the final emitted anchor")
    generated_after_prefill=sum(len(r["output_ids"])-1 for r in stream.values())
    checks=dict(requests=len(completed),verification_iterations=len(seen_rounds),active_row_passes=row_passes,
                accepted_drafts=matches,physical_query_slots=query_slots,trace_sha256=file_digest(raw),
                client_result_sha256=file_digest(run_dir/"smoke_result.json"),
                mean_per_sequence_pass_accepted=matches/row_passes,nominal_tau=1+matches/row_passes,
                realized_u=generated_after_prefill/row_passes,
                changed_decode_memberships=sum(a!=b for a,b in zip(seen_rounds,seen_rounds[1:])))
    checks["accepted_drafts_retained_on_observed_path_by_cap"]=retention
    allocator=run_dir/"lifecycle.jsonl"
    if allocator.exists():
        lifecycle=[json.loads(line) for line in allocator.read_text().splitlines()]
        checks["linked_allocator_rounds"]=compare_allocator(lifecycle,events)
        checks["allocator_sha256"]=file_digest(allocator)
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+")
    out=Path(os.environ["ROM_NEXT_RUN"])
    qualified={run:check(Path("results/raw")/run) for run in parser.parse_args().runs}
    save_json(out/"state_audit.json",dict(cells=qualified,
              scope="actual target verifier and client-prefix audit; when present, allocator rows are joined to each committed path"))
    print(json.dumps(qualified,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()

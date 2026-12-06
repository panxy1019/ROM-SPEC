"""Exercise live SGLang abort, KV retirement, and forced same-request prefill resume."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess

import aiohttp

from benchmarks import next_sglang_lifecycle as observer
from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.natural_service import deployment
from phase2.oracle_contract import digest, read_jsonl
from phase2.oracle_report import require


def focused(req):
    return req.rid.startswith("life-")


def request_state(req, table):
    length = req.kv_committed_len
    return dict(id=req.rid, slot=req.req_pool_idx, consumed=length,
                input_ids=req.origin_input_ids, output_ids=req.output_ids.copy(),
                prefix_sha256=digest([*req.origin_input_ids, *req.output_ids]),
                cache=table[req.req_pool_idx, :length].tolist() if req.req_pool_idx is not None else [],
                retractions=req.retraction_count, finish=req.finished_reason.to_json() if req.finished() else None)


def before_run(batch, scheduler, *_args, **_kwargs):
    if batch is not None and any(map(focused, batch.reqs)):
        observer.emit("life_begin", mode=batch.forward_mode.name,
                      rows=[request_state(r, batch.req_to_token_pool.req_to_token)
                            for r in batch.reqs if focused(r)])


def after_target(scheduler, batch, result):
    if not any(map(focused, batch.reqs)):
        return
    rows = []
    new = result.next_token_ids.tolist() if batch.forward_mode.is_extend() else None
    for i, req in enumerate(batch.reqs):
        if focused(req):
            row = request_state(req, batch.req_to_token_pool.req_to_token)
            if new is not None:
                row["prefill_next_id"] = new[i]
            rows.append(row)
    observer.emit("life_forward", mode=batch.forward_mode.name, graph=bool(result.can_run_cuda_graph), rows=rows,
                  retained=batch.out_cache_loc.tolist())


def release_for_retract(original, batch, index, *args, **kwargs):
    req = batch.reqs[index]
    if not focused(req):
        return original(batch, index, *args, **kwargs)
    table = batch.req_to_token_pool.req_to_token
    before = request_state(req, table)
    result = original(batch, index, *args, **kwargs)
    observer.emit("life_retract", before=before, after=request_state(req, table))
    return result


def before_abort(scheduler, request):
    if not request.rid.startswith("life-abort-"):
        return
    batches = [batch for batch in (scheduler.running_batch, scheduler.cur_batch) if batch is not None]
    running = {r.rid: len(r.output_ids) for b in batches for r in b.reqs
               if focused(r) and r.req_pool_idx is not None and not r.finished()}
    observer.emit("life_abort", id=request.rid, active=running)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    specs = (("managers.scheduler.Scheduler.get_next_batch_to_run", before_run, HookType.AFTER),
             ("managers.scheduler.Scheduler.update_cache_from_scheduler", after_target, HookType.BEFORE),
             ("managers.schedule_batch.ScheduleBatch.release_req", release_for_retract, HookType.AROUND),
             ("managers.scheduler.Scheduler.abort_request", before_abort, HookType.BEFORE))
    for name, callback, kind in specs:
        HookRegistry.register(f"sglang.srt.{name}", callback, kind)


async def group(port, requests, *, abort=None):
    endpoint = f"http://127.0.0.1:{port}"
    payload = dict(input_ids=[r["input_ids"] for r in requests],
                   rid=[r["id"] for r in requests], stream=True,
                   sampling_params=[dict(temperature=0, max_new_tokens=r["cap"], ignore_eos=True)
                                    for r in requests])
    rows = {req["id"]: dict(output_ids=[], finish=None, frames=[]) for req in requests}
    abort_response = None
    ended = False
    limits = aiohttp.ClientTimeout(total=180, sock_read=120)
    async with aiohttp.ClientSession(timeout=limits) as session:
        async with session.post(f"{endpoint}/generate", json=payload) as response:
            if response.status != 200:
                raise ValueError(f"Generate status {response.status}: {(await response.text())[:600]}")
            async for line in response.content:
                if not line.startswith(b"data: "):
                    continue
                body = line[6:].strip()
                if body == b"[DONE]":
                    ended = True
                    break
                packet = json.loads(body)
                meta = packet.get("meta_info", {})
                rid = meta.get("id")
                require(rid in rows, "An unregistered request entered the lifecycle stream")
                row = rows[rid]
                tokens = packet["output_ids"]
                require(tokens[:len(row["output_ids"])] == row["output_ids"], "A delivered prefix was rewritten")
                row.update(output_ids=tokens, finish=meta.get("finish_reason"),
                           retraction_count=meta.get("retraction_count"))
                row["frames"].append(len(tokens))
                active = {key: len(value["output_ids"]) for key, value in rows.items()
                          if value["finish"] is None and len(value["output_ids"]) >= 2}
                if abort and abort_response is None and abort in active and len(active) >= 2:
                    async with session.post(f"{endpoint}/abort_request", json={"rid": abort, "abort_all": False}) as reply:
                        message = await reply.text()
                        abort_response = dict(status=reply.status, message=message, client_active=active)
                        require(reply.status == 200, f"Abort status {reply.status}: {message}")

    require(ended, "The lifecycle stream terminated without a completion marker")
    for req in requests:
        rid = req["id"]
        row = rows[rid]
        reason = (row["finish"] or {}).get("type")
        if rid == abort:
            require(abort_response is not None and reason == "abort" and 2 <= len(row["output_ids"]) < req["cap"],
                    "The intended active request was not cancelled before its token cap")
        else:
            require(reason == "length" and len(row["output_ids"]) == req["cap"],
                    "An independent survivor did not complete its original length contract")
    return dict(rows=rows, abort=abort_response)


def protocol_state(row):
    prefix = [*row["input_ids"], *row["output_ids"]]
    require(digest(prefix) == row["prefix_sha256"], "Observed lifecycle prefix hash differs from tokens")
    require(row["slot"] > 0 and len(row["cache"]) == row["consumed"], "Invalid active request-slot table")
    return row["output_ids"]


def validate_trace(events, requests, clients):
    owned = {}
    allocated = set()
    delivered = {}
    pending = {}
    former = {}
    need_resume = set()
    retractions = dict.fromkeys(requests, 0)
    finished = {}
    observed_abort = []
    execution = {"graph_decode": 0, "decode": 0, "prefill": 0}
    for event in events:
        kind = event["event"]
        if kind == "admitted":
            require(event["slot"] not in owned, "The allocator reused a live request slot")
            owned[event["slot"]] = event["id"]
        elif kind == "retired":
            require(owned.pop(event["slot"], None) == event["id"], "A different request owns the retired slot")
            if event["id"] in requests and event["complete"]:
                finished[event["id"]] = True
        elif kind in ("kv_alloc", "kv_free"):
            slots = set(event["locs"])
            require(len(slots) == len(event["locs"]), "Duplicate slots in one actual allocator operation")
            if kind == "kv_alloc":
                require(not allocated.intersection(slots), "Actual allocator reissued live KV slots")
                allocated |= slots
            else:
                require(slots <= allocated, "Actual allocator released unowned KV")
                allocated -= slots
        elif kind == "life_abort":
            observed_abort.append(event)
        elif kind == "life_retract":
            before, after = event["before"], event["after"]
            rid = before["id"]
            require(before["output_ids"] == after["output_ids"] == delivered[rid],
                    "Retraction rewrote already produced tokens")
            require(after["slot"] is None and not allocated.intersection(before["cache"])
                    and owned.get(before["slot"]) != rid, "Retraction left physical ownership behind")
            need_resume.add(rid)
            retractions[rid] += 1
        elif kind == "life_begin":
            require(not pending, "A new batch started before the previous target returned")
            for row in event["rows"]:
                rid = row["id"]
                output = protocol_state(row)
                require(owned.get(row["slot"]) == rid and set(row["cache"]) <= allocated,
                        "A scheduled row is using an unowned cache")
                require(row["input_ids"] == requests[rid]["input_ids"] and output == delivered.get(rid, []),
                        "The scheduled row started from a different processed prefix")
                mode = event["mode"]
                if mode == "DECODE":
                    require(rid not in need_resume and row["cache"] == former[rid] and
                            row["consumed"] == len(row["input_ids"]) + len(output) - 1,
                            "Decode resumed before restoring exact cache ownership and anchor")
                else:
                    require(mode == "EXTEND" and row["consumed"] == len(row["input_ids"]) + len(output),
                            "Re-prefill must consume the full original plus emitted sequence")
                    if rid in need_resume:
                        need_resume.remove(rid)
                pending[rid] = row
        elif kind == "life_forward":
            previous = [pending.pop(row["id"]) for row in event["rows"]]
            require(not pending, "SGLang returned an incomplete decode/prefill batch")
            committed_slots = []
            for start, row in zip(previous, event["rows"], strict=True):
                rid = row["id"]
                output = protocol_state(row)
                require(owned.get(row["slot"]) == rid and start["slot"] == row["slot"]
                        and set(row["cache"]) <= allocated, "A request switched to a different live cache")
                if event["mode"] == "DECODE":
                    added = len(output) - len(start["output_ids"])
                    require(added >= 1 and output[:len(start["output_ids"])] == start["output_ids"]
                            and row["cache"][:start["consumed"]] == start["cache"]
                            and len(row["cache"]) == start["consumed"] + added,
                            "Verifier rewrote a prior token or retained the wrong number of KV slots")
                    committed_slots += row["cache"][start["consumed"]:]
                    delivered[rid] = output
                else:
                    require(row["cache"] == start["cache"] and output == start["output_ids"],
                            "A prefill changed its pre-provisioned committed prefix")
                    committed_slots += row["cache"]
                    delivered[rid] = [*output, row["prefill_next_id"]]
                former[rid] = row["cache"]
            require(committed_slots == event["retained"], "Target result reported unrelated retained slots")
            if event["mode"] == "DECODE":
                execution["decode"] += 1
                execution["graph_decode"] += event["graph"]
            else:
                execution["prefill"] += 1

    require(set(finished) == set(requests) and not any(key in requests for key in owned.values())
            and not allocated and not pending and not need_resume,
            "Scheduler did not resolve all ownership after terminal outcomes")
    require(any(retractions[rid] > 0 for rid in retractions if rid.startswith("life-resume-")),
            "The SGLang runtime did not retract and re-prefill an observed request")
    require(len(observed_abort) == 1 and observed_abort[0]["active"].get(observed_abort[0]["id"], 0) >= 2
            and len(observed_abort[0]["active"]) >= 2, "The abort did not arrive while another request was live")
    require(all(clients[rid]["output_ids"] == tokens for rid, tokens in delivered.items()),
            "The streamed output differs from actual commits or restarted a request")
    return dict(retractions=retractions, execution=execution, actual_abort=observed_abort[0],
                retired_requests=len(finished), trace_records=len(events))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", help="Qualified Phase II ROM serving run to replay")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    from phase4.deployment import add_flags, configure, finish_audit

    parser.add_argument("--overlay",type=Path)
    add_flags(parser)
    args = parser.parse_args()
    out = Path(os.environ["ROM_NEXT_RUN"])
    path = out / "lifecycle_events.jsonl"
    port = engine.port_number()
    if args.selection:
        chosen = json.loads(args.selection.read_text())
        require(chosen["selected"]["rom"] == args.deployment, "The deployment is not the frozen ROM selection")
    command, env, spec = deployment(args.deployment, port, out, selection=args.selection)
    if args.overlay:
        src=args.overlay.resolve(strict=True)
        require((src/"python"/"sglang").is_dir(),"Missing common SGLang source overlay")
        env["ROM_V2_SGLANG_SOURCE"]=str(src)
    configure(command,env,spec,args,out)
    require(spec["mode"].startswith("rom") and "--disable-radix-cache" in command
            and command[command.index("--page-size") + 1] == "1",
            "Lifecycle probe requires page-one ROM with prefix caching disabled")
    knobs = dict(SGLANG_TEST_RETRACT="1", SGLANG_TEST_RETRACT_INTERVAL="5",
                 SGLANG_TEST_RETRACT_NO_PREFILL_BS="1")
    plugins = env.get("ROM_PHASE2_PLUGINS", "").split(",")
    env.update(knobs, ROM_NEXT_LIFECYCLE=str(path.resolve()),
               ROM_PHASE2_PLUGINS=",".join([*filter(None, plugins), "rom_phase2_lifecycle"]))
    inputs = json.loads(engine.INPUTS.read_text())["prompts"]
    fixtures = [
        dict(id="life-resume-a", input_ids=inputs[0]["input_ids"], cap=24),
        dict(id="life-resume-b", input_ids=inputs[1]["input_ids"], cap=20),
        dict(id="life-abort-a", input_ids=inputs[0]["input_ids"], cap=96),
        dict(id="life-abort-b", input_ids=inputs[1]["input_ids"], cap=24),
        dict(id="life-abort-c", input_ids=inputs[32]["input_ids"], cap=40),
    ]
    by_id = {row["id"]: row for row in fixtures}
    save_json(out / "lifecycle_protocol.json", dict(spec=spec, environment=knobs, input_sha256=file_digest(engine.INPUTS),
              fixtures=fixtures, cancellation=fixtures[2]["id"], scope="Real scheduler request isolation, no timing metric"))
    if args.prepare_only:
        print(f"Prepared lifecycle fixtures for {args.deployment}", flush=True)
        return
    observations = {}
    with (out / "server.log").open("w") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            engine.wait_ready(proc, port, 390)
            observations["resume"] = asyncio.run(group(port, fixtures[:2]))
            save_json(out / "lifecycle_client.json", observations)
            observations["abort"] = asyncio.run(group(port, fixtures[2:], abort=fixtures[2]["id"]))
            save_json(out / "lifecycle_client.json", observations)
        finally:
            engine.stop_server(proc)
            finish_audit(env,out)
    clients = {rid: row for state in observations.values() for rid, row in state["rows"].items()}
    summary = validate_trace(read_jsonl(path), by_id, clients)
    summary.update(trace_sha256=file_digest(path), client_sha256=file_digest(out / "lifecycle_client.json"),
                   protocol_sha256=file_digest(out / "lifecycle_protocol.json"), tested_deployment=args.deployment)
    save_json(out / "lifecycle_summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

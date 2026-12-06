"""Replay all original fixed-length arrivals with the frozen family deployments."""

import argparse
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

from benchmarks import next_sglang_load as traffic
from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.baseline_manifest import TRACE
from phase2.natural_service import deployment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("family",choices=("native","dflash","eagle3","rom"))
    p.add_argument("--selection",type=Path,default=Path("results/raw/P2-R3-serving-selection-001/serving_selection.json"))
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    frozen=json.loads(args.selection.read_text())
    reference=frozen["selected"][args.family]
    original=Path("results/raw")/reference/"variant_protocol.json"
    settings=json.loads(original.read_text()) if original.is_file() else {}
    data=json.loads(TRACE.read_text())
    if len(data["traces"])!=9 or file_digest(TRACE)!=frozen["source_arrivals_sha256"]:
        raise ValueError("The best-to-best selection requires the original nine paired traces")
    _,_,proto=deployment(reference,0,out,selection=args.selection)
    data["graph"]=proto["graph"]
    save_json(out/"replay_arrivals.json",data)
    save_json(out/"variant_protocol.json",dict(settings,trace_sha256=file_digest(TRACE),
              target_graph=proto["graph"],selected_by=args.family,source_run=reference,
              frozen_selection_sha256=file_digest(args.selection),source_fingerprints=proto["source_fingerprints"],mode=proto["mode"]))
    if args.preflight:
        return

    command_before=engine.server_command
    env_before=engine.serving_env

    def command(mode,port,**kwargs):
        cmd,_,_=deployment(reference,port,out,base_environment=env_before,selection=args.selection)
        return cmd

    def environment(mode):
        _,env,_=deployment(reference,0,out,base_environment=env_before,selection=args.selection)
        return env

    try:
        engine.server_command=command
        engine.serving_env=environment
        traffic.main(SimpleNamespace(mode=proto["mode"],capacity=False,trace=out/"replay_arrivals.json",
                                     graph=proto["graph"]))
    finally:
        engine.server_command=command_before
        engine.serving_env=env_before
    if proto["graph"] and not re.search(r"Decode batch, .*?cuda graph: True",(out/"server.log").read_text(errors="replace")):
        raise ValueError("No actual target graph replay was logged")
    if settings.get("draft_graph"):
        draft=out/"drafter_graph.jsonl"
        if not draft.is_file() or '"event": "first_replay"' not in draft.read_text():
            raise ValueError("No actual proposal graph replay was recorded")


if __name__=="__main__":
    main()

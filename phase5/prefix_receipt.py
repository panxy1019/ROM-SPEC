"""Validate completed live prefix files independently of the runner's exit bookkeeping."""

from collections import defaultdict
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase5.prefix_replay import read


def validate(path):
    pack=json.loads((path/"prefix_live.json").read_text(encoding="utf-8"))
    completions=[row for case in pack["runs"] for row in case["rows"]]
    if len(completions)!=16 or len({row["meta_info"]["id"] for row in completions})!=16:
        raise ValueError("The full live diagnostic cohort did not complete")
    if any(len(row["output_ids"])!=1056 for row in completions):
        raise ValueError("A live long decode differs from the fixed scope")
    measurements=defaultdict(list)
    for entry,(prompt,output) in read(path,"cpu"):
        start=entry["offset"]
        expected=output[start+1:start+1+len(entry["verified_selected"])]
        got=[entry["same_pass_verifier_winners"][j].item() for j in entry["verified_selected"]]
        if expected!=got or entry["prefix"]!=(prompt+output[:-1])[:len(entry["prefix"])] or output[start]!=entry["anchor"]:
            raise ValueError("The verified target path does not reproduce the delivered request")
        measurements[entry["marker"]].append(entry["realized_u"]-1)
    if sum(map(len,measurements.values()))!=len(pack["captures"]):
        raise ValueError("An authentic live witness was omitted")
    return dict(runner_status=(path/"status").read_text().strip(),
                payload_sha256=file_digest(path/"prefix_live.json"),
                engine_log_sha256=file_digest(path/"server.log"),conditions=
                {item:dict(anchors=len(vals),accepted=sum(vals)/len(vals)) for item,vals in sorted(measurements.items())})


def main():
    raw=Path("results/raw")
    result={arm:validate(raw/f"P5-R1-prefix-{arm}-001") for arm in ("C2","AR3")}
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"live_prefix_integrity.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()

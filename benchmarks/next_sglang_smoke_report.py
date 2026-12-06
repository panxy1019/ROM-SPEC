"""Audit common-input serving qualification and retain every first divergence."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json


def reports(run_names):
    runs=[]
    for name in run_names:
        path=Path("results/raw")/name
        status=(path/"status").read_text().strip()
        row=dict(run=name,status=status)
        if status=="passed":
            receipt=path/"smoke_result.json"
            source=path/"server.log"
            result=json.loads(receipt.read_text())
            if result["server_log_sha256"]!=file_digest(source):
                raise ValueError(f"Server log changed for {name}")
            input_contract=json.loads((path/"smoke_protocol.json").read_text())
            row.update(receipt_sha256=file_digest(receipt),mode=result["mode"],arrivals=input_contract["arrivals"],
                       rows=result["rows"],peak=result["peak_logged_decode_batch"],lifecycle=result.get("lifecycle"))
        runs.append(row)
    base=runs[0]
    if base.get("mode")!="native":
        raise ValueError("A qualified native run is required first")
    by_id={r["id"]:r for r in base["rows"]}
    arrivals=base["arrivals"]
    inputs={r["id"]:r["input_ids"] for r in arrivals}
    later=[]
    for row in runs:
        if row["status"]!="passed":
            later.append(row)
            continue
        if row.pop("arrivals")!=arrivals:
            raise ValueError("The candidate received a different arrival trace")
        answers=row.pop("rows")
        if len(answers)!=len(by_id) or {x["id"] for x in answers}!=by_id.keys():
            raise ValueError("Serving result has missing or repeated request IDs")
        differences=[]
        for answer in answers:
            native=by_id[answer["id"]]["output_ids"]
            proposed=answer["output_ids"]
            if len(native)!=len(proposed):
                raise ValueError("Fixed-length request outputs disagree in length")
            first=next((i for i,(a,b) in enumerate(zip(native,proposed,strict=True)) if a!=b),None)
            if first is not None:
                differences.append(dict(request=answer["id"],index=first,
                                   prefix=inputs[answer["id"]]+native[:first],
                                   native_token=native[first],proposed_token=proposed[first]))
        row["difference_count"]=len(differences)
        row["first_differences"]=differences
        row["prompt_count"]=len(by_id)
        later.append(row)
    return later


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+")
    args=parser.parse_args()
    audits=reports(args.runs)
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"qualification.json",dict(run_order=args.runs,cells=audits,
              scope="function only, six requests, native-versus-speculative fixed-length sequence diagnostics"))
    for row in audits:
        print(row["run"],row["status"],row.get("difference_count"),row.get("peak"),flush=True)


if __name__=="__main__":
    main()

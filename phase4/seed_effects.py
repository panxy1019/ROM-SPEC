"""Report paired fixed-rank affine ablation effects across training initializations."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.qualify import paired


def arm(run, name):
    rows_path=run/f"{name}-rows.jsonl"
    with rows_path.open() as fh:
        rows=[json.loads(line) for line in fh]
    summary_file=run/"fit_summary.json"
    summary=json.loads(summary_file.read_text())["arms"][name]
    if file_digest(run/f"{name}.pt")!=summary["weights_sha256"]:
        raise ValueError(f"Changed checkpoint at {run}/{name}")
    return summary,rows,file_digest(rows_path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs=3,type=Path)
    args=p.parse_args()
    records=[]
    common=None
    for run in args.runs:
        if (run/"status").read_text().strip()!="passed":
            raise ValueError(f"Incomplete run: {run}")
        a,a_rows,a_hash=arm(run,"AR3")
        b,b_rows,b_hash=arm(run,"C2")
        A,B=a["config"],b["config"]
        recipe=json.loads((run/"fit_protocol.json").read_text())
        identity=dict(train_bank=A["train_bank"],basis_sha256=A["basis_sha256"],
                    architecture={k:v for k,v in A["architecture"].items() if k!="kind"},
                    shortlist=A["shortlist_count"],trainable_params=a["trainable_params"],
                    recipe={k:recipe[k] for k in ("updates","batch","micro","lr","rollout","data_seed","depth_gamma")})
        if common and identity!=common:
            raise ValueError("Data and training budgets must match across initialization seeds")
        if (A["seed"]!=B["seed"] or A["train_bank"]!=B["train_bank"]
            or a["trainable_params"]!=b["trainable_params"]
            or {k:v for k,v in B["architecture"].items() if k!="kind"}!=identity["architecture"]):
            raise ValueError("A comparison changed parameters, inputs or training data")
        common=identity
        effects=paired(a_rows,b_rows,8,71431)
        records.append(dict(seed=A["seed"],run=str(run),weights=dict(AR3=a["weights_sha256"],C2=b["weights_sha256"]),
                    rows=dict(AR3=a_hash,C2=b_hash),effect=effects,
                    dev_tree=dict(AR3=a["metrics"]["all"]["tree_accepted"],C2=b["metrics"]["all"]["tree_accepted"])))
    if len({v["seed"] for v in records})!=3:
        raise ValueError("The initialization seeds must differ")
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"affine_seed_effects.json",dict(
        identity=common, replicas=records,
        interval_scope="Task-cluster bootstrap within each seed on identical held-out anchors. Three seeds are reported individually."))
    for r in records:
        x=r["effect"]["all"]["accepted"]
        print(r["seed"],r["dev_tree"],x,flush=True)


if __name__=="__main__":
    main()

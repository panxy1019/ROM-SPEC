"""Rank qualified dev checkpoints with extra weight on long-trajectory continuation."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json


MATCHED_SHAPE="4x2x6"
EXPLICIT_ATTENTION=("ar1","ar2","ar3")


def arm_scores(name,run):
    check=run["config"]["architecture"]
    shape=run["scores"][MATCHED_SHAPE]
    all_=shape["metrics"]["all"]
    late=shape["metrics"]["late_offsets_128plus"]
    if late is None or all_ is None:
        raise ValueError("Each eligible checkpoint must score the same early and late anchor panel")
    weighted=.4*all_["tree_accepted"]+.6*late["tree_accepted"]
    choices=[]
    for tree,variant in run["scores"].items():
        data=variant["metrics"]
        metric=.4*data["all"]["tree_accepted"]+.6*data["late_offsets_128plus"]["tree_accepted"]
        choices.append(dict(shape=tree,weighted_tree=metric,late_anchors=data["late_offsets_128plus"]["anchors"]))
    return dict(label=name,kind=check["kind"],rank=check["rank"],path=run["checkpoint"],
                sha256=run["sha256"],weighted_tree=weighted,late_tree=late["tree_accepted"],
                overall_tree=all_["tree_accepted"],shape_scores=choices)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix",type=Path)
    args=p.parse_args()
    data=json.loads(args.matrix.read_text())
    if data["split"]!="dev":
        raise ValueError("Checkpoint rankings must use development only")
    rows=[arm_scores(k,v) for k,v in data["arms"].items()]
    rows.sort(key=lambda r:(-r["weighted_tree"],-r["late_tree"],r["label"]))
    shortlist=[]
    families=set()
    for r in rows:
        if r["kind"] not in EXPLICIT_ATTENTION or (r["kind"],r["rank"]) in families:
            continue
        shortlist.append(r)
        families.add((r["kind"],r["rank"]))
        if len(shortlist)==2:
            break
    if not shortlist:
        raise ValueError("A real trained explicit attention candidate is required")
    for row in shortlist:
        if file_digest(row["path"])!=row["sha256"]:
            raise ValueError("Candidate checkpoint changed after measuring its dev predictions")
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"dev_weight_selection.json",
              dict(input_sha256=file_digest(args.matrix),matched_shape=MATCHED_SHAPE,
                   rule="0.4 x all-anchor mean + 0.6 x late-anchor mean (offset >= 128).",
                   ranking=rows,candidates=shortlist))
    print([(x["label"],round(x["weighted_tree"],3)) for x in shortlist],flush=True)


if __name__=="__main__":
    main()

"""Pair long-data and same-budget D1 continuation from the identical checkpoint."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.qualify import paired


def arm(path):
    if (path/"status").read_text().strip()!="passed":
        raise ValueError(f"Unfinished continuation at {path}")
    data=json.loads((path/"fit_summary.json").read_text())["arms"]["AR3"]
    recipe=json.loads((path/"fit_protocol.json").read_text())
    rows=[json.loads(line) for line in (path/"AR3-rows.jsonl").open()]
    if file_digest(path/"AR3.pt")!=data["weights_sha256"]:
        raise ValueError(f"Changed checkpoint at {path}")
    return data,recipe,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("long",type=Path)
    p.add_argument("d1",type=Path)
    args=p.parse_args()
    a,recipe,left=arm(args.long)
    b,control,right=arm(args.d1)
    keys=("rank","width","layers","heads","kv_heads","ffn","history","shortlist","seed","data_seed",
          "updates","batch","micro","lr","rollout","warm_rollout_updates","depth_gamma",
          "late_draw_fraction","late_min_offset")
    if (a["config"]["warm_start_sha256"]!=b["config"]["warm_start_sha256"]
        or a["trainable_params"]!=b["trainable_params"]
        or any(recipe[k]!=control[k] for k in keys)
        or recipe["train_prompts"]<=control["train_prompts"]):
        raise ValueError("Long-data attribution needs the same checkpoint, parameters and training budget")
    effects=paired(left,right,8,823078)
    data=dict(long_run=str(args.long),d1_run=str(args.d1),matching_recipe={k:recipe[k] for k in keys},
              warm_start=a["config"]["warm_start_sha256"],long_checkpoint_sha256=a["weights_sha256"],
              d1_checkpoint_sha256=b["weights_sha256"],task_cluster_bootstrap=effects,
              long_train_prompts=recipe["train_prompts"],d1_train_prompts=control["train_prompts"],
              scope="Two matched continuations from one trained state. Both use 40% late-anchor draws. The data pool differs.")
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"long_data_attribution.json",data)
    for k in ("all","late_offsets_128plus","offset_512","offset_1024"):
        print(k,effects[k]["accepted"],flush=True)


if __name__=="__main__":
    main()

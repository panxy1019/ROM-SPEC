"""Small public-data exposure ledger without copying frozen output text."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from benchmarks.paired_rom import save_json
from phase4.indexed_bank import OFFSETS
from phase4.teacher_bank import input_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="+")
    args=p.parse_args()
    by_id,receipts=input_rows(args.observed)
    rows=list(by_id.values())
    by=defaultdict(list)
    for r in rows:
        by[r["split"],r["domain"]].append(r)
    data={}
    for (split,domain),group in sorted(by.items()):
        lengths=np.array([len(r["output_ids"]) for r in group])
        prefill=sum(len(r["input_ids"]) for r in group)
        data.setdefault(split,{})[domain]=dict(
            prompts=len(lengths),final_tokens=int(lengths.sum()),actual_consumed_positions=int(prefill+lengths.sum()-len(group)),
            output_length_quartiles=np.quantile(lengths,[0,.25,.5,.75,1]).tolist(),
            possible_k4_windows=np.maximum(lengths-4,0).sum().item(),
            possible_k8_windows=np.maximum(lengths-8,0).sum().item(),
            valid_minimum_available_anchors={k:len([r for r in group if len(r["output_ids"])>k+1
                                                  and r["output_ids"][k] not in (151643,151645)]) for k in OFFSETS},
            observed_eos=sum(r["output_ids"][-1] in (151643,151645) for r in group))
    root=Path(os.environ["ROM_NEXT_RUN"])
    save_json(root/"data_exposure.json",dict(scope="Immutable Native Qwen3-8B trajectories before teacher replay",
              receipts=receipts,totals=dict(prompts=len(rows),generated=sum(len(r["output_ids"]) for r in rows)),
              by_split_domain=data))


if __name__=="__main__":
    main()

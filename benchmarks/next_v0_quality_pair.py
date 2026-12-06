"""Audit paired v0 downstream outcomes with no new model generation or code execution."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

from benchmarks.paired_rom import file_digest, save_json

ARCHIVE=Path("/data/panxy/rom-spec/results/refined-quality/qwen8b-dynamic-graph")
SIZES={"gsm8k":1319,"humaneval":164}
MARGINS={"gsm8k":.01,"humaneval":.02}


def inputs(path):
    records={}
    with path.open() as f:
        for line in f:
            run=json.loads(line)
            for sample in run["rows"]:
                key=(run["dataset"],sample["id"])
                if key in records:
                    raise ValueError(f"Repeated prediction ID: {key}")
                records[key]=(sample["prompt_sha256"],sample["prompt_token_count"],sample["prompt_ids_sha256"])
    return records


def interval(n,gains,losses):
    result=np.random.default_rng(91777+n).multinomial(n,[losses/n,(n-gains-losses)/n,gains/n],size=20000)
    samples=(result[:,2]-result[:,0])/n
    lower_gain=betaincinv(gains,n-gains+1,.025) if gains else 0.
    upper_loss=betaincinv(losses+1,n-losses,.975) if losses<n else 1.
    return np.quantile(samples,[.025,.975]).tolist(),float(lower_gain-upper_loss)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    directory=parser.parse_args().archive
    score=directory/"scores.json"
    report=json.loads(score.read_text())
    if not report["complete"]:
        raise ValueError("The historical evaluator did not finish")
    receipts={}
    common={}
    for arm in ("target","rom"):
        path=directory/f"predictions.{arm}.jsonl"
        receipts[arm]=file_digest(path)
        if receipts[arm]!=report["predictions_sha256"][arm]:
            raise ValueError("Prediction record no longer matches its score receipt")
        common[arm]=inputs(path)
    if common["target"]!=common["rom"]:
        raise ValueError("Sealed v0 arms do not have the same exact prompt manifest")
    rows=[]
    for task,n in SIZES.items():
        score_task=report["scores"][task]
        cases=report["per_example"][task]
        if (score_task["scope"]!="full" or len(cases)!=n
                or {x["id"] for x in cases}!={key for name,key in common["target"] if name==task}):
            raise ValueError(f"The paired archive is missing official examples from {task}")
        counts=Counter((x["target"]=="passed",x["rom"]=="passed") for x in cases)
        both=counts[True,True]
        gains=counts[False,True]
        losses=counts[True,False]
        if both+losses!=score_task["methods"]["target"]["passed"] or both+gains!=score_task["methods"]["rom"]["passed"]:
            raise ValueError("Recomputed paired outcomes disagree with aggregate published scores")
        ci,lower=interval(n,gains,losses)
        rows.append(dict(dataset=task,n=n,passed_target=both+losses,passed_rom=both+gains,
                        paired_gains=gains,paired_losses=losses,both_pass=both,both_fail=counts[False,False],
                        score_difference=(gains-losses)/n,percentile_pair_bootstrap95=ci,
                        conservative_one_sided_delta_lower95=lower,retrospective_margin=MARGINS[task],
                        passes_conservative_check=lower>=-MARGINS[task],token_exact_sequences=score_task["token_exact_sequences"]))
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"historical_quality_audit.json",dict(source_score_sha256=file_digest(score),
              source_protocol_sha256=report["protocol_sha256"],prediction_hashes=receipts,
              results=rows,scope="Original frozen dynamic graph ROM v0, not new SGLang serving arms.",
              bootstrap="20,000 paired delta resamples within each task",
              lower_bound="Clopper-Pearson gain lower bound minus loss upper bound with 2.5% per side"))
    for row in rows:
        print(row,flush=True)


if __name__=="__main__":
    main()

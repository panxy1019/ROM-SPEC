"""Recompute each smoke divergence on its exact original prefix in two precisions."""
import gc
import json
import math
import os
from pathlib import Path

import torch

from benchmarks import paired_rom as p
from benchmarks.next_collect_dev import MODEL
from benchmarks.next_correctness import recompute

QUALIFICATION=Path("results/raw/E1-Q8-sglang-smoke-report-001/qualification.json")


@torch.inference_mode()
def reference_cases(records):
    if records:
        torch.set_float32_matmul_precision("highest")
        device=torch.device("cuda:0")
        for dtype in ("bfloat16","float32"):
            model,_=p.load_model(MODEL,dtype,device,"sdpa")
            for record in records:
                result,_=recompute(model,record["prefix"])
                a,b=(record[k] for k in ("native_token","proposed_token"))
                comparison=float(result[a]-result[b])
                top=result.topk(2)
                spacing=None
                if dtype=="bfloat16":
                    scale=max(abs(float(result[a])),abs(float(result[b])))
                    spacing=2.0**(math.frexp(scale)[1]-8) if scale else 2.0**-133
                record["references"][dtype]=dict(lead_native_over_candidate=comparison,
                      top_ids=top.indices.tolist(),top_logits=top.values.tolist(),
                      pair=[float(result[a]),float(result[b])],bf16_pair_scale_ulp=spacing)
            del model
            gc.collect()
            torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    source=json.loads(QUALIFICATION.read_text())
    cases={}
    for row in source["cells"]:
        for d in row.get("first_differences",[]):
            identity=(tuple(d["prefix"]),d["native_token"],d["proposed_token"])
            record=cases.setdefault(identity,{**d,"modes":[],"references":{}})
            record["modes"].append(row["mode"])
    reference_cases(list(cases.values()))
    for record in cases.values():
        decisive=record["references"]["float32"]["top_ids"][0]
        narrow=record["references"]["bfloat16"]
        likely=abs(narrow["lead_native_over_candidate"])<=narrow["bf16_pair_scale_ulp"]
        record["consistent_with_reference_near_tie"]=likely and decisive in (record["native_token"],record["proposed_token"])
    p.save_json(out/"prefix_reference.json",dict(qualification_sha256=p.file_digest(QUALIFICATION),
              exact_prefix_cases=len(cases),rows=list(cases.values()),
              reference="Fresh HF SDPA full-prefix recomputation in BF16 and FP32 with frozen Qwen3-8B. "
                        "Observed SGLang kernels can have different arithmetic and were not instrumented for these logits."))
    print(f"Fresh same-prefix references computed for {len(cases)} unique cases",flush=True)


if __name__=="__main__":
    main()

"""Freeze held-out IFEval inputs and real open-loop natural-EOS arrivals."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from benchmarks.next_development_split import CAL, CODE, MATH, Exclusions, rows
from benchmarks.next_sglang_inputs import MODEL, PANEL
from benchmarks.paired_rom import file_digest, save_json, sha256
from benchmarks.upgrade_horizon import load_cohort
from phase2.baseline_manifest import TRACE


REVISION = "26d8ccdab6fec61b5c83ad6327ea8bda9e580288"
SOURCE = Path(f"assets/phase2_data/ifeval-{REVISION}.jsonl")
PUBLIC_SHA256 = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"
N = 64
SEEDS = (191021, 191039, 191077)
QUALITY_SEED = 191101
CAPS = (128, 256, 384, 512)
TAG = "ROM-Spec-phase2-holdout-natural-v1"
UPPER_MULTIPLIER = 1.30


def build_traces(selected, rates, seeds=SEEDS):
    output = []
    for i,seed in enumerate(seeds):
        start = i * N
        panel = selected[start:start+N]
        for j,rate in enumerate(rates):
            rng=np.random.default_rng(seed+j*100_000)
            by_length=np.repeat(CAPS,N//len(CAPS))
            rng.shuffle(by_length)
            order=rng.permutation(N)
            times=np.r_[0,np.cumsum(rng.exponential(1/rate,N-1))]
            times *= (N-1)/(rate*times[-1])
            arrivals=[dict(id=f"if-{seed}-{j}-{k}",problem=panel[pos]["id"],prompt_row=start+int(pos),
                           input_ids=panel[pos]["input_ids"], planned_s=float(times[k]),
                           output_length=int(by_length[pos])) for k,pos in enumerate(order)]
            output.append(dict(trace=f"{seed}-{j}",seed=seed,rate=rate,requests=arrivals))
    return output


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--add-low-rate",action="store_true")
    parser.add_argument("--quality-extension",action="store_true",help="Add one independent quality-only panel")
    args=parser.parse_args()
    if args.quality_extension and not args.add_low_rate:
        parser.error("Extend the previously sealed five-rate protocol")
    if file_digest(SOURCE)!=PUBLIC_SHA256:
        raise ValueError("The public IFEval source bytes changed")
    raw=rows(SOURCE)
    if len(raw)!=541 or len({item["key"] for item in raw})!=len(raw):
        raise ValueError("The pinned source does not have the expected IFEval item count")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    historic_prompts,_=load_cohort()
    frozen=json.loads(PANEL.read_text())["selected"]
    reference=( [r["question"] for r in rows(MATH)]
              + [r["text"] for r in rows(CODE)]
              + [x["prompt"] for x in rows(CAL) + historic_prompts + frozen]
              + [r["question"] for r in rows(Path("data/prior/raw/gsm8k_test.jsonl"))]
              + [turn for r in rows(Path("data/prior/mt_bench.jsonl")) for turn in r["turns"]] )
    ban=Exclusions(tokenizer,reference)
    candidates=sorted(raw,key=lambda item:sha256(f"{TAG}/{item['key']}".encode()))
    selection=[]
    removed=[]
    accepted_types=Counter()
    total=N*(len(SEEDS)+int(args.quality_extension))
    for item in candidates:
        key=f"ifeval/{item['key']}"
        reason=ban.detect(item["prompt"])
        if reason:
            removed.append(dict(id=key,reason=reason))
            continue
        tokens=tokenizer.apply_chat_template([dict(role="user",content=item["prompt"])],
                    tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        if len(tokens)+max(CAPS)>1024:
            removed.append(dict(id=key,reason="exceeds frozen service context budget"))
            continue
        if len(selection)<total:
            selection.append(dict(id=key,input_ids=tokens,source_key=item["key"],
                                  text_sha256=sha256(item["prompt"].encode("utf-8")),
                                  input_token_count=len(tokens)))
            ban.add(item["prompt"])
            accepted_types.update(item["instruction_id_list"])
    if len(selection)!=total:
        raise RuntimeError(f"The held-out natural-arrival panel must have {total} eligible distinct items")

    base=json.loads(TRACE.read_text())
    legacy_rates=sorted({t["rate"] for t in base["traces"]})
    rates=legacy_rates+[base["native_capacity_requests_s"]*UPPER_MULTIPLIER]
    if args.add_low_rate:
        rates.append(legacy_rates[0]/2)
    trace_specs=build_traces(selection,rates)
    previous_path=Path("results/raw/P2-R3-holdout-arrivals-001/holdout_natural.json")
    predecessor=None
    if args.add_low_rate:
        previous=json.loads(previous_path.read_text())
        old={x["trace"]:x for x in previous["traces"]}
        if {x["trace"]:x for x in trace_specs if x["trace"] in old}!=old:
            raise ValueError("The expansion changed a previously frozen trace")
        predecessor=file_digest(previous_path)
    quality_only=selection[N*len(SEEDS):]
    if args.quality_extension:
        previous_path=Path("results/raw/P2-R3-holdout-arrivals-002/holdout_natural.json")
        prior=json.loads(previous_path.read_text())
        if prior["traces"]!=trace_specs or prior["selection"]!=selection[:N*len(SEEDS)]:
            raise ValueError("Extending the quality sample changed a frozen workload or prompt")
        predecessor=file_digest(previous_path)
        extra=build_traces(quality_only,[legacy_rates[1]],seeds=(QUALITY_SEED,))[0]
        for row in extra["requests"]:
            row["prompt_row"]+=N*len(SEEDS)
        trace_specs.append(dict(extra,quality_only=True))
    root=Path(os.environ["ROM_NEXT_RUN"])
    save_json(root/"holdout_natural.json",dict(version=TAG,revision=REVISION,source_sha256=PUBLIC_SHA256,
              legacy_arrivals_sha256=file_digest(TRACE),tokenizer_sha256=file_digest(MODEL/"tokenizer.json"),
              seeds=SEEDS,rates=sorted(rates),quality_rate=legacy_rates[1],caps=CAPS,
              predecessor_sha256=predecessor,obey_eos=True,enable_thinking=False,context_cap=1024,
              ttft_slo_s=1.,tpot_slo_s=.08,tokenizer_format="Qwen native chat template, no thinking",
              selection=selection,performance_selection_count=N*len(SEEDS),removed=removed,
              instruction_counts=accepted_types,traces=trace_specs,
              scope="Unseen Phase II serving workload. Capped natural EOS; disjoint prompt panels across independent seeds. "
              "Selected by deterministic hash and screened against the project's training and evaluation sources."))
    print(f"Sealed {len(selection)} IFEval prompts, {len(trace_specs)} arrival traces and {len(removed)} exclusions; "
          f"context range {min(x['input_token_count'] for x in selection)}–"
          f"{max(x['input_token_count'] for x in selection)} tokens.",flush=True)


if __name__=="__main__":
    main()

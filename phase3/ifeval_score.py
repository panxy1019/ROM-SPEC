"""Score paired Phase III open-loop completions with the pinned strict IFEval grader."""

import json
from argparse import ArgumentParser
from pathlib import Path

from phase3.openloop import PHASE2_RATES, VERSION, resolve_model
from phase3.serve_compare import (
    ARMS,
    CORE_ARMS,
    V3_CORE_ARMS,
    RESULT,
    aligned_result,
    load_contract,
    output_path,
    selected_traces,
)


def paired_scores(candidate, control, margin, lower, family):
    n = len(candidate)
    if candidate.keys() != control.keys() or not n:
        raise ValueError("Strict IFEval scores must contain the same nonempty set of prompt IDs")
    gains = sum(candidate[key]["passed"] and not control[key]["passed"] for key in candidate)
    losses = sum(not candidate[key]["passed"] and control[key]["passed"] for key in candidate)
    bound = lower(n, gains, losses, family)
    return dict(examples=n, candidate_passed=sum(row["passed"] for row in candidate.values()),
                control_passed=sum(row["passed"] for row in control.values()), gains=gains, losses=losses,
                delta=(gains - losses) / n, familywise_one_sided_95_lower=bound,
                nominal_margin=margin, meets_bounded_endpoint=bound >= -margin)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="arm=run directory or arm=result file")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Pinned local Qwen3-8B model directory")
    parser.add_argument("--candidate", choices=ARMS, default="v2")
    parser.add_argument("--output", type=Path, help="Output directory, defaults to ROM_NEXT_RUN")
    parser.add_argument("--partial", action="store_true", help="Score an explicitly diagnostic subset of arms")
    parser.add_argument("--preflight", action="store_true", help="Check deterministic official grading before serving")
    args = parser.parse_args()

    from benchmarks.paired_rom import file_digest, save_json, sha256
    from phase2.ifeval_score import (
        MARGIN,
        PUBLIC_SHA256,
        SOURCE,
        evaluator,
        grade,
        lower,
    )
    from tokenizers import Tokenizer

    data, digest = load_contract(args.traces, fixed=False)
    if data["version"] != VERSION or data["quality_rate"] != PHASE2_RATES[2]:
        raise ValueError("Strict scoring requires the Phase III panel at the frozen moderate rate")
    if data["smoke"] and not (args.partial or args.preflight):
        raise ValueError("Smoke panel scoring requires diagnostic mode")
    traces = selected_traces(data, fixed=False)
    quality_traces = [trace["trace"] for trace in traces if trace["rate"] == data["quality_rate"]]
    if len(quality_traces) != len(data["seeds"]):
        raise ValueError("Every independent prompt block needs one trace at the moderate rate")
    out = output_path(args.output)
    tokenizer_path = resolve_model(args.model) / "tokenizer.json"
    if file_digest(tokenizer_path) != data["tokenizer_sha256"]:
        raise ValueError("The decoding tokenizer differs from the sealed panel")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    grader, grader_receipt = evaluator()
    selected = {int(row["source_key"]): row for row in data["selection"]}
    examples = {example.key: example for example in grader.read_prompt_list(SOURCE) if example.key in selected}
    if examples.keys() != selected.keys() or data["source_sha256"] != PUBLIC_SHA256:
        raise ValueError("The sealed cases differ from the official strict evaluator source")
    for key, example in examples.items():
        if sha256(example.prompt.encode("utf-8")) != selected[key]["text_sha256"]:
            raise ValueError(f"Official prompt changed at {key}")

    if args.preflight:
        response = "This is one English sentence. This sentence uses ten words today."
        first = {key: grade(grader, example, response) for key, example in examples.items()}
        second = {key: grade(grader, example, response) for key, example in examples.items()}
        if first != second:
            raise ValueError("The pinned official grader was nondeterministic for the sealed prompts")
        save_json(out / "ifeval_preflight.json", dict(examples=len(examples), stable=True,
                  trace_sha256=digest, evaluator=grader_receipt))
        print(f"Verified deterministic strict grading for {len(examples)} sealed prompts", flush=True)
        return

    scores, receipts = {}, {}
    for spec in args.runs:
        arm, location = spec.split("=", 1)
        path = Path(location)
        if path.is_dir():
            path /= RESULT
        if arm not in ARMS or arm in scores:
            raise ValueError(f"Unrecognized or repeated arm {arm}")
        records, receipts[arm] = aligned_result(path, arm, traces, digest, "natural")
        arm_scores = {}
        for trace_id in quality_traces:
            for row in records[trace_id]["rows"]:
                key = int(row["problem"].split("/", 1)[1])
                if key not in examples or key in arm_scores:
                    raise ValueError(f"Unexpected or repeated strict IFEval prompt {key}")
                example = examples[key]
                response = tokenizer.decode(row["output_ids"], skip_special_tokens=True) if row["failure"] is None else ""
                passed, instructions = grade(grader, example, response)
                arm_scores[key] = dict(passed=passed, per_instruction=instructions, trace=trace_id,
                                       request=row["id"], failure=row["failure"], output_tokens=len(row["output_ids"]),
                                       response_sha256=sha256(response.encode("utf-8")))
        if arm_scores.keys() != examples.keys():
            raise ValueError(f"The {arm} run omitted sealed strict IFEval prompts")
        scores[arm] = arm_scores
    if len(scores) < 2 or args.candidate not in scores:
        parser.error("Provide the candidate and at least one paired measured control")
    required=V3_CORE_ARMS if args.candidate=="v3" else CORE_ARMS
    if not args.partial and (not set(required) <= scores.keys() or args.candidate not in ("v2","v3")):
        parser.error(f"The formal comparison requires: {required}")
    if len({json.dumps(item["runtime"], sort_keys=True) for item in receipts.values()}) != 1:
        raise ValueError("Strict quality comparison requires the same serving engine and target contract")
    family=len(scores)-1 if args.candidate=="v3" else 6
    comparisons = {
        arm: paired_scores(scores[args.candidate], scores[arm], MARGIN, lower, family)
        for arm in ARMS if arm in scores and arm != args.candidate
    }
    save_json(out / "ifeval_paired_natural.json", dict(
        diagnostic=args.partial or data["smoke"], candidate=args.candidate, comparisons=comparisons,
        offered_rate=data["quality_rate"], block_count=len(quality_traces), trace_sha256=digest,
        source_sha256=PUBLIC_SHA256, tokenizer_sha256=data["tokenizer_sha256"], per_example=scores,
        receipts=receipts, evaluator=grader_receipt,
        scope="Strict official IFEval on one natural, capped completion per prompt at the frozen moderate rate",
    ))
    for arm, result in comparisons.items():
        print(f"{args.candidate} vs {arm}: {result['delta']:+.2%}, "
              f"familywise lower bound {result['familywise_one_sided_95_lower']:+.2%}", flush=True)


if __name__ == "__main__":
    main()

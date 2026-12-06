"""Evaluate both frozen finalists against the reference arms using existing paired grades."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase2.ifeval_score import MARGIN, lower
from phase3.ifeval_score import paired_scores


def read_result(path):
    if path.with_name("status").read_text().strip() != "passed":
        raise ValueError(f"Expected a completed same-engine scoring receipt at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(endpoints, finalists, references):
    family_size = len(finalists) * len(references) * len(endpoints)
    return {
        name: {
            arm: {
                reference: paired_scores(outcomes[arm], outcomes[reference], MARGIN, lower, family_size)
                for reference in references
            }
            for arm in finalists
        }
        for name, outcomes in endpoints.items()
    }


IFEVAL_REFERENCES = ("native", "dspark", "dflash", "eagle3", "eagle3_official")
PUBLIC_REFERENCES = ("native", "dspark")


def merge_ifeval(candidate, controls):
    if (controls["reference"] != "native" or set(controls["per_example"]) != set(IFEVAL_REFERENCES)
            or any(candidate[key] != controls[key] for key in ("trace_sha256", "grader"))):
        raise ValueError("IFEval reference and finalist grades must use the same complete frozen panel")
    finalists = sorted(candidate["per_example"].keys() - set(IFEVAL_REFERENCES))
    shared = {"native", "dspark"}
    if len(finalists) != 2 or set(candidate["per_example"]) != shared | set(finalists):
        raise ValueError("Expected both selected finalists and the common quality references")
    for arm in shared:
        if (candidate["per_example"][arm] != controls["per_example"][arm]
                or candidate["receipts"][arm]["result_sha256"] != controls["receipts"][arm]["result_sha256"]):
            raise ValueError(f"The paired result or raw IFEval reference changed for {arm}")
    runtimes = {json.dumps(item["runtime"], sort_keys=True) for packet in (candidate, controls)
                for item in packet["receipts"].values()}
    if len(runtimes) != 1:
        raise ValueError("Merge requires the same target verifier and device contract")
    return finalists, candidate["per_example"] | controls["per_example"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ifeval", required=True, type=Path)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--ifeval-controls", required=True, type=Path)
    args = parser.parse_args()
    public = read_result(args.public)
    finalists, outcomes = merge_ifeval(read_result(args.ifeval), read_result(args.ifeval_controls))
    if set(public["outcomes"]) != {*finalists, *PUBLIC_REFERENCES}:
        raise ValueError("The same two development-frozen finalists and public Native/DSpark grades are required")
    comparisons = evaluate({"ifeval": outcomes}, finalists, IFEVAL_REFERENCES)
    public_endpoints = {
        name: {arm: outcomes[name] for arm, outcomes in public["outcomes"].items()}
        for name in ("gsm8k", "humaneval")
    }
    comparisons.update(evaluate(public_endpoints, finalists, PUBLIC_REFERENCES))
    public_reference = evaluate(public_endpoints, ("dspark",), ("native",))
    out = Path(os.environ["ROM_NEXT_RUN"])
    save_json(
        out / "finalist_quality.json",
        dict(finalists=finalists, nominal_margin=MARGIN, comparisons=comparisons,
             reference_ifeval=IFEVAL_REFERENCES, reference_public=PUBLIC_REFERENCES,
             public_dspark_vs_native=public_reference, ifeval_sha256=file_digest(args.ifeval),
             ifeval_controls_sha256=file_digest(args.ifeval_controls), public_sha256=file_digest(args.public)),
    )
    for name, arms in comparisons.items():
        print(name, arms, flush=True)


if __name__ == "__main__":
    main()

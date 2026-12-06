"""Pair the completed public Native and official DSpark scores by task identity."""

import json
import os
from pathlib import Path
import shlex

from benchmarks.downstream import DATASETS, source_rows, task_id
from benchmarks.paired_rom import file_digest, save_json
from phase2.ifeval_score import MARGIN
from phase5.evidence_bundle import EVIDENCE, RAW, read, verify_public_task_sources
from phase5.finalist_quality import evaluate
from phase5.task_quality import quality_runtime


def baseline(arm, score_run):
    score, proof = read(score_run, "public_quality_reference.json")
    run = f"P5-R5-public-{arm}-001"
    protocol, protocol_receipt = read(run, "quality_protocol.json")
    result, generation_receipt = read(run, "quality_generation.json")
    command = shlex.split((RAW / score_run / "command.txt").read_text())
    if (score["arm"] != arm or score["receipt"] != protocol or protocol["family"] != arm
            or f"{arm}={RAW / run}" not in command):
        raise ValueError(f"Public score does not refer to the requested generation for {arm}")
    for file, sha in result["artifacts"].items():
        if file_digest(RAW / run / file) != sha:
            raise ValueError(f"Changed public generation artifact for {arm}: {file}")
    for suite in DATASETS:
        observed = score["outcomes"][suite]
        expected = {task_id(suite, i, row) for i, row in enumerate(source_rows(suite))}
        actual = dict(cases=len(observed), correct=sum(row["passed"] for row in observed.values()))
        if observed.keys() != expected or actual != score["totals"][suite]:
            raise ValueError(f"Incomplete or inconsistent public task scoring for {arm}")
    return score, dict(scoring=proof, protocol=protocol_receipt, generation=generation_receipt,
                       generation_artifacts=result["artifacts"])


def main():
    native, n = baseline("native", "P5-R5-public-native-reference-001")
    dspark, d = baseline("dspark", "P5-R5-public-dspark-reference-002")
    protocols = (native["receipt"], dspark["receipt"])
    if quality_runtime(protocols[0]) != quality_runtime(protocols[1]):
        raise ValueError("Compare the two reference arms under the same frozen target/runtime contract")
    isolation, isolation_receipt = read(*EVIDENCE["public_independence"])
    dataset, data_receipt = read(*EVIDENCE["generated_dataset"])
    verify_public_task_sources(isolation, dataset, data_receipt["sha256"], protocols)
    endpoints = {
        name: dict(native=native["outcomes"][name], dspark=dspark["outcomes"][name])
        for name in DATASETS
    }
    comparisons = evaluate(endpoints, ("dspark",), ("native",))
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "public_reference_pair.json", dict(
        comparisons=comparisons, references=dict(native=n, dspark=d),
        public_independence=isolation_receipt, nominal_margin=MARGIN,
        scope="Two paired independently graded public endpoints. Differences are official DSpark minus Native. "
              "One-sided familywise bounds use the declared absolute noninferiority margin.",
    ))
    print(json.dumps(comparisons), flush=True)


if __name__ == "__main__":
    main()

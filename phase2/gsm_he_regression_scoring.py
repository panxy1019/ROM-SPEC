"""Run the pinned CPU/WASI official scorer on both full SGLang prediction arms."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

from scipy.special import betaincinv

from benchmarks import downstream as official
from benchmarks.next_v0_quality_pair import interval
from benchmarks.paired_rom import ROOT, file_digest, save_json
from .gsm_he_regression import ARMS, BUDGET, RAW, WASI, batches, output_directory, prompt_identity, read_preflight, wasi_environment

MARGIN = 0.02
ALPHA = 0.05


def verify_arm(path, alias, check, plan, preflight_sha):
    path = path.resolve()
    if not path.is_relative_to(RAW) or (path / "status").read_text().strip() != "passed":
        raise ValueError(f"The {alias} selected generation must be a complete registered run")
    manifest = json.loads((path / "manifest.json").read_text())
    receipt = json.loads((path / "quality_generation_receipt.json").read_text())
    if file_digest(path / "manifest.json") != receipt["manifest_sha256"]:
        raise ValueError(f"The {alias} manifest no longer matches its generation receipt")
    if not manifest["complete"] or list(manifest["arms"]) != [alias]:
        raise ValueError(f"Wrong arm or incomplete official predictions at {path}")
    if (
        receipt["arm"] != alias or receipt["source_preflight_sha256"] != preflight_sha
        or manifest["quality_preflight_sha256"] != preflight_sha
        or manifest["protocol"] != check["protocol"] or manifest["protocol_sha256"] != check["protocol_sha256"]
        or manifest["arms"][alias]["settings"] != check["deployments"][alias]
    ):
        raise ValueError("Candidate and control must use their exact registered selected deployment and prompts")
    prediction = official.checked_arm(path, alias, manifest["arms"][alias])
    if file_digest(prediction) != receipt["predictions_sha256"]:
        raise ValueError("The generation receipt has a different prediction digest")
    records = official.read_predictions(prediction, plan)
    if len(records) != len(plan) or len(records) != receipt["completed_batches"]:
        raise ValueError("A generation receipt omitted at least one batch")
    eos = check["protocol"]["eos_ids"]
    emitted = 0
    for record, (_, _, group) in zip(records, plan, strict=True):
        for sample, (_, task) in zip(record["rows"], group, strict=True):
            identity = {key: value for key, value in sample.items() if key != "predictions"}
            if identity != prompt_identity(task) or list(sample["predictions"]) != [alias]:
                raise ValueError("A prediction contains a changed prompt hash or role")
            response = sample["predictions"][alias]
            ids = response["token_ids"]
            stop = ids[-1] in eos if ids else False
            finish = response["engine_finish_reason"]
            exact = finish == {"type": "length", "length": BUDGET} and len(ids) == BUDGET
            exact |= stop and finish == {"type": "stop", "matched": ids[-1]}
            if (not exact or
                not 1 <= len(ids) <= BUDGET or len(ids) != response["generated_tokens"]
                or any(token in eos for token in ids[:-1])
                or ("eos" if stop else "budget") != response["stop"] or (not stop and len(ids) != BUDGET)
            ):
                raise ValueError("A prediction failed natural EOS or common 1,024-token cap validation")
            emitted += len(ids)
    if emitted != receipt["emitted_tokens"]:
        raise ValueError("The final generation token ledger differs from its receipt")
    if receipt["server_sha256"] is not None and file_digest(path / "server.log") != receipt["server_sha256"]:
        raise ValueError("A serving log changed after the prediction run")
    return prediction, manifest["arms"][alias], dict(
        source=str(path), alias=alias, deployment=check["deployments"][alias]["source"],
        manifest_sha256=receipt["manifest_sha256"], generation_receipt_sha256=file_digest(path / "quality_generation_receipt.json"),
        predictions_sha256=receipt["predictions_sha256"], server_sha256=receipt["server_sha256"],
    )


def familywise_lower(n, wins, losses, endpoints):
    a = ALPHA / (2 * endpoints)
    low = betaincinv(wins, n - wins + 1, a) if wins else 0.0
    high = betaincinv(losses + 1, n - losses, 1 - a) if losses < n else 1.0
    return float(low - high)


def paired_results(scored, plan):
    if not scored["complete"]:
        raise ValueError("WASI and numeric scoring must have finished before paired analysis")
    results = []
    for dataset, requested in plan.items():
        raw = scored["per_example"][dataset]
        truth = scored["scores"][dataset]
        n = len(requested)
        if truth["scope"] != "full" or truth["examples"] != n or n != official.SOURCES[dataset][1]:
            raise ValueError(f"Scoring returned a partial historic cohort for {dataset}")
        if [position["id"] for position in raw] != [p["id"] for p in requested]:
            raise ValueError("The paired scores differ from the official ordered IDs")
        table = Counter((position["target"] == "passed", position["rom"] == "passed") for position in raw)
        both, neither = table[True, True], table[False, False]
        gains, losses = table[False, True], table[True, False]
        if (both + losses, both + gains) != tuple(truth["methods"][a]["passed"] for a in ARMS):
            raise ValueError("Per-problem paired outcomes differ from the scorer aggregates")
        bootstrap, individual = interval(n, gains, losses)
        joint = familywise_lower(n, gains, losses, len(official.DATASETS))
        results.append(dict(
            dataset=dataset, examples=n, control_passed=both + losses, candidate_passed=both + gains,
            paired_gains=gains, paired_losses=losses, both_passed=both, both_failed=neither,
            difference=(gains - losses) / n, paired_bootstrap95=bootstrap,
            historical_method_one_sided95_lower=individual, familywise_one_sided95_lower=joint,
            noninferiority_margin=MARGIN, meets_historical_regression_margin=joint >= -MARGIN,
            identical_token_sequences=truth["token_exact_sequences"], stop_counts={
                role: truth["methods"][alias]["stops"] for role, alias in (("control", "target"), ("candidate", "rom"))
            },
        ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True, help="Completed target-alias prediction run")
    parser.add_argument("--candidate", type=Path, required=True, help="Completed rom-alias prediction run")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = output_directory(args.out)
    check, plan, check_hash = read_preflight(args.preflight)
    requested = batches(plan)
    manifest = dict(complete=True, protocol=check["protocol"], protocol_sha256=check["protocol_sha256"],
                    quality_preflight_sha256=check_hash, arms={})
    sources = {}
    for alias, path in (("target", args.control), ("rom", args.candidate)):
        prediction, arm, source = verify_arm(path, alias, check, requested, check_hash)
        dest = out / prediction.name
        shutil.copyfile(prediction, dest)
        if file_digest(dest) != source["predictions_sha256"]:
            raise ValueError("Read-back found a changed copied prediction")
        manifest["arms"][alias] = arm
        sources[alias] = source
    save_json(out / "manifest.json", manifest)
    score = out / "scores.json"
    with wasi_environment() as env, (out / "score-wasi.log").open("w", encoding="utf-8") as output:
        subprocess.run([
            str(WASI), "-B", "-u", "-m", "benchmarks.downstream", "score", "--input-dir", str(out),
            "--output", str(score), "--arms", *ARMS,
        ], cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=7200)
    scored = json.loads(score.read_text())
    if scored["predictions_sha256"] != {alias: v["predictions_sha256"] for alias, v in sources.items()}:
        raise ValueError("The official scorer did not read the two verified prediction files")
    if scored["sandbox"]["version"] != check["scorer"]["version"]:
        raise ValueError("The WASI scorer differed from its CPU preflight")
    comparisons = paired_results(scored, plan)
    save_json(out / "quality_paired_regression.json", dict(
        scope="Historical full official GSM8K and HumanEval regression on selected SGLang deployments",
        source_preflight_sha256=check_hash, source_generation=sources,
        scoring_sha256=file_digest(score), sandbox=scored["sandbox"],
        familywise_alpha=ALPHA, family_size=len(official.DATASETS), margin_per_endpoint=MARGIN,
        primary_method="Exact paired discordance bounds, Bonferroni across the two historical endpoints",
        descriptive_method="20,000 paired resamples and the original per-endpoint conservative one-sided 95% bound",
        historical_regression_passes=all(r["meets_historical_regression_margin"] for r in comparisons),
        independent_quality_claim=False, comparisons=comparisons,
    ))
    print(json.dumps(comparisons), flush=True)


if __name__ == "__main__":
    main()

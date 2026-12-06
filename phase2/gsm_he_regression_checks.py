"""CPU checks for the historical SGLang regression's transport and scoring receipts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from transformers import AutoTokenizer

from benchmarks.next_v0_quality_pair import ARCHIVE
from benchmarks.paired_rom import ROOT, file_digest, save_json
from phase2.gsm_he_regression import (
    ARMS, BUDGET, RAW, batches, collect_batch, context_reserve, engine, read_preflight, server_capacity,
)
from phase2.gsm_he_regression_scoring import paired_results, verify_arm


def must_fail(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("An invalid result was accepted")


def exercise_transport(plan, receipt):
    tokenizer = AutoTokenizer.from_pretrained(engine.MODEL, local_files_only=True)
    eos = receipt["protocol"]["eos_ids"][0]
    expected_ids = receipt["protocol"]["eos_ids"]
    cases = next(iter(batches(plan)))[2][:3]
    token = tokenizer.encode("7", add_special_tokens=False)[0]
    columns = [
        ([token, eos], {"type": "stop", "matched": eos}),
        ([token] * BUDGET, {"type": "length", "length": BUDGET}),
        ([token] * (BUDGET - 1) + [eos], {"type": "length", "length": BUDGET}),
    ]

    def response(port, method, path, payload):
        assert port == 32100 and method == "POST" and path == "/generate"
        assert [x["input_ids"] for _, x in cases] == payload["input_ids"]
        for sample in payload["sampling_params"]:
            assert sample == dict(temperature=0, max_new_tokens=BUDGET, ignore_eos=False,
                                  stop_token_ids=expected_ids, no_stop_trim=True)
        results = []
        for rid, (_, task), (ids, reason) in zip(payload["rid"], cases, columns, strict=True):
            results.append(dict(meta_info=dict(
                id=rid, prompt_tokens=task["prompt_token_count"], completion_tokens=len(ids),
                finish_reason=reason,
            ), output_ids=ids))
        return list(reversed(results))

    def collect():
        return collect_batch(32100, "rom", "gsm8k", 0, cases, tokenizer, expected_ids)

    with patch("phase2.gsm_he_regression.http_json", side_effect=response):
        observed = collect()
    assert [r["id"] for r in observed["rows"]] == [x[0] for x in cases]
    assert [a["predictions"]["rom"]["stop"] for a in observed["rows"]] == ["eos", "budget", "eos"]
    assert observed["work"]["emitted_tokens"] == 2 * BUDGET + 2

    def bad_response(port, method, path, payload):
        output = response(port, method, path, payload)
        output[2]["output_ids"] = [eos, token]
        return output

    with patch("phase2.gsm_he_regression.http_json", side_effect=bad_response):
        must_fail(collect)

    def truncated_response(port, method, path, payload):
        output = response(port, method, path, payload)
        output[1]["output_ids"] = [token]
        output[1]["meta_info"]["completion_tokens"] = 1
        output[1]["meta_info"]["finish_reason"] = {"type": "length", "length": 1}
        return output

    with patch("phase2.gsm_he_regression.http_json", side_effect=truncated_response):
        must_fail(collect)

    return dict(stops=["eos", "budget", "eos"], preserved_eos_on_cap=True, rejected_early_stop_and_truncation=True)


def check_capacity(receipt):
    maximum = receipt["largest_prompt_tokens"]
    context = receipt["model_context_tokens"]
    for source in receipt["deployments"].values():
        argv = source["argv"]
        assert context_reserve(argv) == source["required_context_reserve"]
        algo = argv[argv.index("--speculative-algorithm") + 1] if "--speculative-algorithm" in argv else None
        info = dict(model_path=str(engine.MODEL.resolve()), dtype="bfloat16", max_running_requests=16,
                    max_total_num_tokens=32000, context_length=context, allow_auto_truncate=False,
                    page_size=1, max_req_input_len=context - 6, disable_cuda_graph=not source["graph"],
                    attention_backend=argv[argv.index("--attention-backend") + 1],
                    sampling_backend=argv[argv.index("--sampling-backend") + 1],
                    mem_fraction_static=float(argv[argv.index("--mem-fraction-static") + 1]),
                    disable_overlap_schedule="--disable-overlap-schedule" in argv, speculative_algorithm=algo)
        assert server_capacity(info, context, maximum, argv)["context_length"] == context
        must_fail(lambda: server_capacity(dict(info, max_req_input_len=maximum), context, maximum, argv))
        must_fail(lambda: server_capacity(dict(info, allow_auto_truncate=True), context, maximum, argv))
    return context


def check_arm_receipts(plan, check, check_sha):
    """Use temporary fixtures drawn from the legacy archive to exercise receipt validation only."""
    recipe = batches(plan)
    with TemporaryDirectory(prefix="quality-cpu-fixture-", dir=RAW) as directory:
        root = Path(directory)
        for alias in ARMS:
            arm = root / alias
            arm.mkdir()
            prediction = arm / f"predictions.{alias}.jsonl"
            original = ARCHIVE / prediction.name
            tokens = 0
            with original.open() as source, prediction.open("w") as dest:
                for line in source:
                    batch = json.loads(line)
                    for row in batch["rows"]:
                        value = row["predictions"][alias]
                        tokens += value["generated_tokens"]
                        if value["generated_tokens"] == BUDGET:
                            value["engine_finish_reason"] = {"type": "length", "length": BUDGET}
                        else:
                            value["engine_finish_reason"] = {"type": "stop", "matched": value["token_ids"][-1]}
                    dest.write(json.dumps(batch) + "\n")
            fingerprint = file_digest(prediction)
            payload = dict(complete=True, settings=check["deployments"][alias], predictions_sha256=fingerprint)
            save_json(arm / "manifest.json", dict(
                complete=True, protocol=check["protocol"], protocol_sha256=check["protocol_sha256"],
                quality_preflight_sha256=check_sha, arms={alias: payload},
            ))
            (arm / "status").write_text("passed\n")
            save_json(arm / "quality_generation_receipt.json", dict(
                arm=alias, source_preflight_sha256=check_sha, manifest_sha256=file_digest(arm / "manifest.json"),
                predictions_sha256=fingerprint, completed_batches=len(recipe), emitted_tokens=tokens, server_sha256=None,
            ))
            observed, _, source = verify_arm(arm, alias, check, recipe, check_sha)
            assert observed == prediction and source["predictions_sha256"] == fingerprint
            with prediction.open("a") as f:
                f.write("{}\n")
            must_fail(lambda: verify_arm(arm, alias, check, recipe, check_sha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preflight", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    check, plan, check_sha = read_preflight(args.preflight)
    assert [len(plan[key]) for key in ("gsm8k", "humaneval")] == [1319, 164]
    assert len(batches(plan)) == 94
    assert check["historical_predictions"]["target"]["datasets"]["gsm8k"]["emitted_tokens"] == 355655
    assert check["historical_predictions"]["rom"]["datasets"]["humaneval"]["emitted_tokens"] == 33771
    proof = exercise_transport(plan, check)
    context = check_capacity(check)
    check_arm_receipts(plan, check, check_sha)
    source = ARCHIVE / "scores.json"
    historical = json.loads(source.read_text())
    stats = paired_results(historical, plan)
    assert [(r["control_passed"], r["candidate_passed"]) for r in stats] == [(1199, 1206), (140, 140)]
    np.testing.assert_allclose([r["historical_method_one_sided95_lower"] for r in stats],
                               [-0.007862836822258338, -0.03334931214093126])
    assert all(r["familywise_one_sided95_lower"] <= r["historical_method_one_sided95_lower"] for r in stats)
    path = args.receipt.resolve()
    if not path.is_relative_to(ROOT / "results" / "raw") or path.exists():
        raise ValueError("Write a fresh CPU evidence receipt in the Phase II raw tree")
    save_json(path, dict(
        historical_inputs_sha256=file_digest(source), preflight_sha256=check_sha, audited_context=context,
        covered_prompts=1483, batch_groups=94, raw_cap_and_stop_validation=proof,
        recomputation_of_frozen_historical_scores=stats, new_sglang_generation=False,
        verified_and_rejected_altered_full_arm_receipts=True,
        checked_source_sha256={path.name: file_digest(path) for path in sorted(Path(__file__).parent.glob("gsm_he_regression*.py"))},
    ))
    print(f"Verified 1483 prompts in 94 batches, context {context}, strict EOS/cap and both paired-score contracts", flush=True)


if __name__ == "__main__":
    main()

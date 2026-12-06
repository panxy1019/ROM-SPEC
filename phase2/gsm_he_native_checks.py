"""CPU regression checks for Native/Q6 candidate reuse; no new model outputs."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import gsm_he_native_regression as native


def rejected(name, check, log):
    try:
        check()
    except ValueError:
        log.append(name)
    else:
        raise AssertionError(f"Accepted a modified reuse input: {name}")


def check_panel_mutations(panel, check, original, plan):
    raw = (panel / "requests.json").read_bytes()
    original_bytes = (native.ORIGINAL_PANEL / "requests.json").read_bytes()
    bad = []
    rejected("same JSON with changed serialization", lambda: native.assert_same_requests(
        check, original, plan, raw + b"\n", original_bytes), bad)
    mutations = (
        ("candidate Q", ("deployments", "rom", "argv"), []),
        ("candidate switches", ("deployments", "rom", "execution_switches"), {}),
        ("candidate recipe fingerprint", ("deployments", "rom", "source_fingerprints"), {}),
        ("target source manifest", ("runtime_sources", "config_source_sha256"), "changed"),
        ("engine pin", ("runtime_sources", "sglang_commit"), "changed"),
        ("original WASI scorer", ("scorer", "wasm_image_sha256"), "changed"),
        ("common context", ("model_context_tokens",), native.CONTEXT + 1),
        ("Native graph", ("deployments", "target", "graph"), False),
        ("original prompt template", ("protocol", "chat_template_sha256"), "changed"),
    )
    for name, fields, value in mutations:
        changed = deepcopy(check)
        parent = changed
        for field in fields[:-1]:
            parent = parent[field]
        parent[fields[-1]] = value
        rejected(name, lambda: native.assert_same_requests(changed, original, plan, raw, original_bytes), bad)
    mismatches = {"greedy": False, "eos_ids": [151643], "budgets": dict.fromkeys(native.COUNTS, 512)}
    for field, value in mismatches.items():
        altered_native, altered_original = deepcopy(check), deepcopy(original)
        altered_native["protocol"][field] = altered_original["protocol"][field] = value
        rejected(f"both panels change {field}", lambda: native.assert_same_requests(
            altered_native, altered_original, plan, raw, original_bytes), bad)
    return bad


def check_score_fixture(original, digest):
    """Use an artificial scoring receipt, never historical or generated candidate code."""
    bad = []
    with TemporaryDirectory(prefix="native-quality-score-check-", dir=native.RAW) as temp:
        directory = Path(temp)
        with patch.object(native, "ORIGINAL_SCORE", directory):
            path = directory / "predictions.rom.jsonl"
            path.write_bytes(b"digest-only CPU fixture\n")
            fingerprint = native.file_digest(path)
            candidate = dict(predictions_sha256=fingerprint, deployment=native.ROM)
            arm = dict(complete=True, settings=original["deployments"]["rom"], predictions_sha256=fingerprint)
            (directory / "status").write_text("passed\n")
            manifest = dict(complete=True, protocol=original["protocol"], protocol_sha256=original["protocol_sha256"],
                            quality_preflight_sha256=digest,
                            arms={"target": {"settings": original["deployments"]["target"]}, "rom": arm})
            manifest_path = directory / "manifest.json"
            native.save_json(manifest_path, manifest)
            score_path = directory / "scores.json"
            native.save_json(score_path, dict(complete=True, predictions_sha256={"rom": fingerprint},
                                              sandbox={"version": original["scorer"]["version"]}))
            summary_path = directory / "quality_paired_regression.json"
            summary = dict(source_preflight_sha256=digest, source_generation={"rom": candidate},
                           scoring_sha256=native.file_digest(score_path))
            native.save_json(summary_path, summary)

            def verify():
                return native.check_original_score(original, digest, arm, candidate)

            assert verify()["manifest_sha256"] == native.file_digest(manifest_path)
            native.save_json(manifest_path, dict(manifest, quality_preflight_sha256="wrong panel"))
            rejected("original scoring manifest links wrong panel", verify, bad)
            native.save_json(manifest_path, manifest)
            native.save_json(summary_path, dict(summary, scoring_sha256="wrong scoring digest"))
            rejected("original score result has changed digest", verify, bad)
            native.save_json(summary_path, summary)
            path.write_bytes(b"changed copy\n")
            rejected("original scoring copy has changed predictions", verify, bad)
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preflight", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    panel = args.preflight.resolve()
    receipt = args.receipt.resolve()
    if not receipt.is_relative_to(panel) or receipt.exists():
        raise ValueError("Write a fresh CPU-check receipt in the Native panel")
    proof, (check, plan, digest), (original, _, original_digest) = native.proof_for_pair(
        panel, panel, native.read_json(panel / native.LINK))
    bad = check_panel_mutations(panel, check, original, plan)
    bad.extend(check_score_fixture(original, original_digest))
    native.save_json(receipt, dict(
        native_preflight_sha256=digest, original_preflight_sha256=original_digest,
        requests_file_sha256=proof["request_sha256"], requests_bytes=proof["request_bytes"],
        verified_same_frozen_recipe=True, rejected_mutations=bad,
        new_sglang_generation=False, new_quality_scores=False,
    ))
    print(f"Verified Native/Q6 reuse and rejected {len(bad)} modified CPU fixtures.", flush=True)


if __name__ == "__main__":
    main()

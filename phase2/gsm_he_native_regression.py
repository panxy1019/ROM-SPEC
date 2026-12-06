"""Compare the selected Native Graph with the exact Q6 predictions from the DFlash panel."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

from benchmarks.paired_rom import file_digest, save_json
from . import gsm_he_regression as historical
from . import gsm_he_regression_scoring as scoring
from .serving_selection import check_frozen_source

ROOT, RAW = historical.ROOT, historical.RAW
ORIGINAL_PANEL = RAW / "P2-Q-gsm-he-preflight-001"
ORIGINAL_CANDIDATE = RAW / "P2-Q-gsm-he-candidate-001"
ORIGINAL_SCORE = RAW / "P2-Q-gsm-he-score-001"
SELECTION = RAW / "P2-R3-serving-selection-001" / "serving_selection.json"
NATIVE = "P2-R2-graph-native-s1-001"
ROM = "P2-R2-rom6-cumulative-n1-001"
LINK = "native_reuse_preflight.json"
COUNTS = {"gsm8k": 1319, "humaneval": 164}
CONTEXT = 1459
RUNTIME_FILES = (
    "benchmarks/next_sglang_smoke.py", "benchmarks/next_sglang_rom.py",
    "benchmarks/next_sglang_compat.py", "benchmarks/paired_rom.py",
    "phase2/proposer.py", "phase2/device_geometry.py",
    "phase2/gsm_he_regression.py", "phase2/natural_service.py", "phase2/variant_load.py",
    "reproduce/env.sh", "reproduce/sglang-env.sh",
    "reproduce/plugins/rom_spec_icml-0.1.dist-info/entry_points.txt",
    "reproduce/plugins/rom_phase2_proposer-0.1.dist-info/entry_points.txt",
    "src/beam.py", "src/rom.py", "src/tensor_beam.py", "src/verify.py",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_preflight():
    check, plan, digest = historical.read_preflight(ORIGINAL_PANEL)
    cpu = read_json(ORIGINAL_PANEL / "cpu_checks.json")
    if (cpu["preflight_sha256"] != digest or cpu["covered_prompts"] != sum(COUNTS.values())
            or cpu["audited_context"] != CONTEXT or not cpu["verified_and_rejected_altered_full_arm_receipts"]):
        raise ValueError("The original panel is not the completed, CPU-verified DFlash/Q6 preflight")
    for module in (historical, scoring):
        path = Path(module.__file__)
        if file_digest(path) != cpu["checked_source_sha256"][path.name]:
            raise ValueError(f"The original CPU-verified source changed: {path.name}")
    selection_digest = file_digest(SELECTION)
    digest_line = (ORIGINAL_PANEL / "frozen_serving_selection.sha256").read_text().split()
    if (digest_line != [selection_digest, SELECTION.relative_to(ROOT).as_posix()]
            or (SELECTION.parent / "status").read_text().strip() != "passed"):
        raise ValueError("The original serving selection fingerprint changed or selection is incomplete")
    selection = read_json(SELECTION)
    if (selection["selected"]["native"] != NATIVE or selection["selected"]["rom"] != ROM
            or check["deployments"]["target"]["source"] != selection["selected"]["dflash"]
            or check["deployments"]["rom"]["source"] != ROM):
        raise ValueError("The selected Native Graph, Q6 or original DFlash deployment changed")
    return check, plan, digest, selection, selection_digest


def assert_same_requests(native, original, plan, native_bytes, original_bytes):
    """Only the target deployment entry may differ between the two preflight receipts."""
    compatible = dict(native, deployments=dict(native["deployments"], target=original["deployments"]["target"]))
    if compatible != original or native_bytes != original_bytes:
        raise ValueError("Requests, scoring protocol, candidate recipe, runtime or context differ between panels")
    protocol = original["protocol"]
    sampling = historical.sampling(protocol["eos_ids"])
    if ({key: len(rows) for key, rows in plan.items()} != COUNTS or original["examples"] != COUNTS
            or original["request_groups"] != 94 or original["model_context_tokens"] != CONTEXT
            or protocol["thinking"] or not protocol["greedy"] or protocol["limit_per_dataset"] is not None
            or protocol["batch_size"] != 16 or protocol["budgets"] != dict.fromkeys(COUNTS, 1024)
            or sampling != dict(temperature=0, max_new_tokens=1024, ignore_eos=False,
                                stop_token_ids=[151645, 151643], no_stop_trim=True)):
        raise ValueError("Not the complete original no-thinking greedy EOS/cap protocol")
    native_deploy, rom_deploy = (native["deployments"][a] for a in historical.ARMS)
    argv = native_deploy["argv"]
    rom_argv = rom_deploy["argv"]
    if (native_deploy["source"] != NATIVE or native_deploy["mode"] != "native" or not native_deploy["graph"]
            or historical.value(argv, "--speculative-algorithm") is not None
            or "--disable-overlap-schedule" in argv or "--disable-cuda-graph" in argv or native_deploy["execution_switches"]
            or rom_deploy["source"] != ROM or historical.value(rom_argv, "--speculative-algorithm") != "ROMNEXT"
            or historical.value(rom_argv, "--speculative-num-draft-tokens") != "6"):
        raise ValueError("Expected the frozen Native Graph/overlap and Q6 ROM pair")
    return sampling


def file_identity(path):
    state = path.stat()
    return dict(bytes=state.st_size, inode=state.st_ino, device=state.st_dev,
                mtime_ns=state.st_mtime_ns, ctime_ns=state.st_ctime_ns)


def check_revision(revision, sources):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid registered runtime code revision")
    for name, digest in sources.items():
        blob = subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"The registered runtime code differs at {name}")


def checked_weights(check, sealed):
    # The original preflight pins the baseline. Rehash the live weights once, then also
    # require unchanged file identity at generation and scoring without re-reading 16 GB.
    baseline_path = RAW / "P2-R0-manifest-001" / "PHASE2_BASELINE_MANIFEST.json"
    source = check["runtime_sources"]
    model = historical.engine.MODEL.resolve()
    if (file_digest(baseline_path) != source["phase2_baseline_sha256"]
            or file_digest(model / ".source-manifest.json") != source["config_source_sha256"]):
        raise ValueError("The original target and draft weight manifests changed")
    baseline = read_json(baseline_path)
    draft = baseline["draft_checkpoints"]["rom"]
    if (model != Path(baseline["target_source"]).resolve()
            or baseline["engine_commit"] != source["sglang_commit"]):
        raise ValueError("The selected target or engine differs from the original baseline")
    shards = [row for row in baseline["target_files"] if row["file"].endswith(".safetensors")]
    index = model / "model.safetensors.index.json"
    if ({row["file"] for row in shards} != set(read_json(index)["weight_map"].values())
            or len(shards) != 5
            or historical.official.model_files(model) != check["protocol"]["model_config_sha256"]):
        raise ValueError("The selected target shard index, config or tokenizer changed")
    wanted = [(model / r["file"], r["bytes"], r["published_sha256"]) for r in shards]
    wanted.append((ROOT / "artifacts" / "qwen-scaled.pt", draft["bytes"], draft["sha256"]))
    rom_reference = ROOT / "assets" / "legacy" / "paired-qwen-refined-original-b1.json"
    if (wanted[-1][0].resolve() != Path(draft["path"]).resolve()
            or read_json(rom_reference)["rom_settings"]["sha256"] != draft["sha256"]):
        raise ValueError("The Q6 checkpoint or its launch-time integrity check differs from the original baseline")
    weights = {}
    for path, size, digest in wanted:
        path = path.resolve(strict=True)
        before = file_identity(path)
        item = dict(identity=before, sha256=digest)
        if size != before["bytes"] or not digest:
            raise ValueError(f"Frozen target or ROM checkpoint changed: {path.name}")
        if sealed is None:
            with path.open("rb") as contents:
                actual = hashlib.file_digest(contents, "sha256").hexdigest()
            matches = actual == digest and file_identity(path) == before
        else:
            matches = sealed.get(str(path)) == item
        if not matches:
            raise ValueError(f"Frozen target or ROM checkpoint changed: {path.name}")
        weights[str(path)] = item
    return weights


def proof_for_pair(panel, out, sealed=None):
    orig, orig_plan, orig_sha, selection, selection_digest = original_preflight()
    check, plan, digest = historical.read_preflight(panel)
    native_bytes = (panel / "requests.json").read_bytes()
    sampling = assert_same_requests(check, orig, plan, native_bytes, (ORIGINAL_PANEL / "requests.json").read_bytes())
    for alias in historical.ARMS:
        recipe = check["deployments"][alias]
        frozen = check_frozen_source(recipe["source"], selection)
        _, _, current = historical.resolve_deployment(recipe["source"], out)
        if recipe["source_fingerprints"] != frozen or current != recipe:
            raise ValueError(f"Frozen serving recipe changed for {alias}")
    sources = {name: file_digest(ROOT / name) for name in RUNTIME_FILES}
    if sealed is None:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        check_revision(head, sources)
    weights = checked_weights(check, None if sealed is None else sealed["weights"])
    evidence = dict(
        original_preflight_sha256=orig_sha, native_preflight_sha256=digest,
        original_cpu_checks_sha256=file_digest(ORIGINAL_PANEL / "cpu_checks.json"),
        original_selection_sha256=selection_digest, companion_sha256=file_digest(__file__),
        canonical_requests_byte_identical=True, request_sha256=orig["plan_file_sha256"],
        request_bytes=len(native_bytes), prompt_counts=COUNTS, groups=94, context_tokens=CONTEXT,
        sampling=sampling, candidate_recipe=orig["deployments"]["rom"], runtime_sources=orig["runtime_sources"],
        source_files=sources,
        original_wasi=orig["scorer"], weights=weights,
    )
    if sealed is not None and sealed != evidence:
        raise ValueError("The CPU Native preflight or linked reuse inputs changed")
    return evidence, (check, plan, digest), (orig, orig_plan, orig_sha)


def check_launch(path, check, alias, evidence):
    launch_path = path / "quality_launch.json"
    launch = read_json(launch_path)
    recipe = check["deployments"][alias]
    actual = launch["argv"].copy()
    port = int(historical.value(actual, "--port"))
    if not 1 <= port <= 65535 or historical.value(actual, "--context-length") != str(CONTEXT):
        raise ValueError(f"Invalid loopback port or historical context in {alias} launch")
    actual[actual.index("--port") + 1] = "0"
    actual[actual.index("--context-length") + 1] = str(recipe["original_context"])
    if (actual != recipe["argv"] or launch["source"] != recipe or launch["cpu_wasi"] != check["scorer"]
            or launch["request_hash"] != check["plan_sha256"]
            or launch["resume_batches"] != 0 or launch["resume_from"] is not None):
        raise ValueError(f"The {alias} launch did not use the audited standalone recipe")
    configured = read_json(path / "server_info.json")["configured"]
    argv = launch["argv"]
    expected = dict(context_length=CONTEXT, dtype="bfloat16", max_running_requests=16, mem_fraction_static=0.60,
                    disable_cuda_graph=not recipe["graph"], disable_overlap_schedule="--disable-overlap-schedule" in argv,
                    attention_backend=historical.value(argv, "--attention-backend"),
                    sampling_backend=historical.value(argv, "--sampling-backend"),
                    speculative_algorithm=historical.value(argv, "--speculative-algorithm", ""))
    live = {**configured, "context_length": int(configured["context_length"]),
            "max_running_requests": int(configured["max_running_requests"]),
            "mem_fraction_static": float(configured["mem_fraction_static"]),
            "speculative_algorithm": str(configured["speculative_algorithm"] or "")}
    if {k: live[k] for k in expected} != expected:
        raise ValueError(f"The {alias} live engine settings disagree with the preflight")
    receipt = read_json(path / "quality_generation_receipt.json")
    if (receipt["completed_examples"] != sum(COUNTS.values()) or not receipt["server_sha256"]
            or receipt["started_from_batches"] != 0
            or (recipe["graph"] and not receipt["graph_decode_samples"]["replayed"])):
        raise ValueError(f"The selected {alias} generation is missing its full live receipt")
    if recipe["execution_switches"].get("ROM_PHASE2_DRAFT_GRAPH") == "1":
        if not receipt["drafter_graph_sha256"] or file_digest(path / "drafter_graph.jsonl") != receipt["drafter_graph_sha256"]:
            raise ValueError("The Q6 replay receipt changed")
    if any(item["identity"]["ctime_ns"] > launch_path.stat().st_mtime_ns for item in evidence["weights"].values()):
        raise ValueError("An audited checkpoint or target shard changed after generation was launched")
    revision = (path / "code_commit.txt").read_text().strip()
    check_revision(revision, evidence["source_files"])
    return dict(launch_sha256=file_digest(launch_path), server_info_sha256=file_digest(path / "server_info.json"),
                code_commit=revision)


def check_original_score(original, original_sha, arm, candidate):
    scoring_run = ORIGINAL_SCORE
    manifest_path = scoring_run / "manifest.json"
    summary_path = scoring_run / "quality_paired_regression.json"
    score_path = scoring_run / "scores.json"
    if (scoring_run / "status").read_text().strip() != "passed":
        raise ValueError("The original DFlash/Q6 CPU scoring run must have passed before candidate reuse")
    manifest, summary, scores = (read_json(p) for p in (manifest_path, summary_path, score_path))
    prediction_sha = candidate["predictions_sha256"]
    if (not manifest["complete"] or manifest["protocol"] != original["protocol"]
            or manifest["protocol_sha256"] != original["protocol_sha256"]
            or manifest["quality_preflight_sha256"] != original_sha
            or set(manifest["arms"]) != set(historical.ARMS) or manifest["arms"]["rom"] != arm
            or manifest["arms"]["target"]["settings"] != original["deployments"]["target"]
            or summary["source_preflight_sha256"] != original_sha or summary["source_generation"]["rom"] != candidate
            or summary["scoring_sha256"] != file_digest(score_path)
            or not scores["complete"] or scores["predictions_sha256"]["rom"] != prediction_sha
            or file_digest(scoring_run / "predictions.rom.jsonl") != prediction_sha
            or scores["sandbox"]["version"] != original["scorer"]["version"]):
        raise ValueError("The original DFlash scoring manifest does not bind these exact Q6 predictions")
    return dict(run=scoring_run.name, manifest_sha256=file_digest(manifest_path),
                summary_sha256=file_digest(summary_path), scoring_sha256=summary["scoring_sha256"])


def score(panel, control, out):
    evidence, (check, plan, digest), (origin, origin_plan, origin_sha) = proof_for_pair(
        panel, out, read_json(panel / LINK))
    sources, launches, predictions = {}, {}, {}
    manifest = dict(complete=True, protocol=check["protocol"], protocol_sha256=check["protocol_sha256"],
                    quality_preflight_sha256=digest, arms={})
    for alias, path, preflight, request_plan, seal in (
        ("target", control, check, plan, digest),
        ("rom", ORIGINAL_CANDIDATE, origin, origin_plan, origin_sha),
    ):
        pred, arm, sources[alias] = scoring.verify_arm(path, alias, preflight, historical.batches(request_plan), seal)
        launches[alias] = check_launch(path, preflight, alias, evidence)
        predictions[alias], manifest["arms"][alias] = pred, arm
    reused = check_original_score(origin, origin_sha, manifest["arms"]["rom"], sources["rom"])
    for alias, pred in predictions.items():
        dest = out / pred.name
        shutil.copyfile(pred, dest)
        if file_digest(dest) != sources[alias]["predictions_sha256"]:
            raise ValueError("Read-back found a changed prediction")
    save_json(out / "manifest.json", manifest)
    result = out / "scores.json"
    with historical.wasi_environment() as env, (out / "score-wasi.log").open("w", encoding="utf-8") as log:
        subprocess.run([
            str(historical.WASI), "-B", "-u", "-m", "benchmarks.downstream", "score",
            "--input-dir", str(out), "--output", str(result), "--arms", *historical.ARMS,
        ], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=7200)
    scored = read_json(result)
    if (scored["predictions_sha256"] != {alias: item["predictions_sha256"] for alias, item in sources.items()}
            or scored["sandbox"]["version"] != check["scorer"]["version"]):
        raise ValueError("Official CPU/WASI scoring did not use the verified exact predictions or runtime")
    comparisons = scoring.paired_results(scored, plan)
    save_json(out / "quality_paired_regression.json", dict(
        scope="Historical full official GSM8K and HumanEval regression, Native Graph versus frozen Q6",
        source_preflight_sha256=digest, reuse_preflight_sha256=file_digest(panel / LINK),
        original_candidate_scoring=reused, source_generation=sources, source_launch=launches,
        scoring_sha256=file_digest(result), sandbox=scored["sandbox"],
        familywise_alpha=scoring.ALPHA, family_size=len(COUNTS), margin_per_endpoint=scoring.MARGIN,
        primary_method="Exact paired discordance bounds, Bonferroni across the two historical endpoints",
        historical_regression_passes=all(r["meets_historical_regression_margin"] for r in comparisons),
        independent_quality_claim=False, comparisons=comparisons,
    ))
    print(json.dumps(comparisons), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("preflight", help="Reproduce the Native/Q6 panel and anchor candidate reuse on CPU")
    prepare.add_argument("--out", type=Path)
    generate = commands.add_parser("generate", help="Generate the Native Graph control only")
    generate.add_argument("--preflight", type=Path, required=True)
    paired = commands.add_parser("score", help="Pair the new Native Graph run with the verified original Q6 arm")
    paired.add_argument("--preflight", type=Path, required=True)
    paired.add_argument("--control", type=Path, required=True)
    paired.add_argument("--out", type=Path)
    generate.set_defaults(out=None)
    args = parser.parse_args()
    out = historical.output_directory(args.out)
    protected = {p.resolve() for p in (ORIGINAL_PANEL, ORIGINAL_CANDIDATE, ORIGINAL_SCORE, SELECTION.parent)}
    if args.stage == "score":
        protected.update(p.resolve() for p in (args.preflight, args.control))
    if out in protected:
        parser.error("Use a fresh result location for the separate Native Graph comparison")
    if args.stage == "preflight":
        historical.preflight(SimpleNamespace(control=NATIVE, candidate=ROM), out)
        evidence, _, _ = proof_for_pair(out, out)
        save_json(out / LINK, evidence)
        print("Verified exact Native Graph/Q6 requests, the original WASI scorer and frozen model bytes.", flush=True)
    elif args.stage == "generate":
        if "ROM_NEXT_RUN" not in os.environ or (out / "status").read_text().strip() != "running":
            parser.error("Native generation requires a registered active GPU run")
        proof_for_pair(args.preflight, out, read_json(args.preflight / LINK))
        historical.generate(SimpleNamespace(preflight=args.preflight, arm="target", resume=None), out)
    else:
        score(args.preflight, args.control, out)


if __name__ == "__main__":
    main()

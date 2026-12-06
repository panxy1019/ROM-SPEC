"""Collect the frozen Phase V evidence after the independently measured runs finish."""

import argparse
from functools import cache
import json
import os
from pathlib import Path
import shlex

from benchmarks.paired_rom import file_digest, save_json
from phase5.comparative_evidence import combined
from phase5.learning_curves import write as write_learning_curves


RAW = Path("results/raw")
ROUTES = ("independent", "parallel", "recursive")
MAIN_BASELINES = {"native", "rom", "rom_ft", "v3", "c2", "dflash", "eagle3", "eagle3_official", "dspark"}
CONTEXT_BASELINES = {"native", "dflash", "eagle3", "eagle3_official", "dspark"}
TABLES = dict(mixed=("002", "openloop_comparison.json"),
              natural=("002", "openloop_comparison.json"),
              fixed=("002", "paired_horizons.json"),
              context=("003", "paired_horizons.json"),
              context512=("001", "paired_horizons.json"))
EVIDENCE = {
    "target": ("P5-R3-public-target-reference-001", "pinned_target.json"),
    "generated_dataset": ("P5-R4-D20-generation-receipt-001", "d20_generation.json"),
    "public_independence": ("P5-R5-public-independence-001", "public_independence.json"),
    "paired_training_index": ("P5-R4-shared-late-index-001", "shared_data_index.json"),
    "full_d20_index": ("P5-R4-full-d20-index-001", "shared_data_index.json"),
    "full_d20_c2": ("P5-R4-full-d20-fit-c2-001", "fit_protocol.json"),
    "full_d20_c2_summary": ("P5-R4-full-d20-fit-c2-001", "fit_summary.json"),
    "full_d20_dspark": ("P5-R4-full-d20-fit-dspark-001", "student_fit.json"),
    "full_d20_eagle": ("P5-R4-full-d20-fit-eagle-001", "student_fit.json"),
    "paired_confirmation_index": ("P5-R4-confirm-shared-index-001", "shared_data_index.json"),
    "full_d20_c2_confirmation": ("P5-R4-confirm-full-d20-C2-memory-pair-001", "evaluation.json"),
    "full_d20_dspark_confirmation": ("P5-R4-paired-full-dspark-acceptance-001", "paired_acceptance.json"),
    "full_d20_eagle_confirmation": ("P5-R4-paired-full-eagle-acceptance-001", "paired_acceptance.json"),
    "c2_memory": ("P5-R4-confirm-C2-memory-pair-001", "evaluation.json"),
    "dspark_initialization": ("P5-R4-paired-dspark-acceptance-001", "paired_acceptance.json"),
    "eagle_initialization": ("P5-R4-paired-eagle_shifted-acceptance-001", "paired_acceptance.json"),
    "dspark_late_direction": ("P5-R4-paired-late-dspark-acceptance-001", "paired_acceptance.json"),
    "eagle_late_initialization": ("P5-R4-paired-late-eagle-acceptance-001", "paired_acceptance.json"),
    "verifier_geometry": ("P5-R1-geometry-paired-001", "paired_horizons.json"),
    "full_d20_c2_geometry": ("P5-R4-full-d20-pair-c2-q6-chain-001", "paired_horizons.json"),
    "full_d20_eagle_geometry": ("P5-R4-full-d20-pair-eagle-graph-geometry-001", "paired_horizons.json"),
    "development_round_cost": ("P5-R4-development-round-cost-001", "round_cost.json"),
    "dspark_development_widths": ("P5-R3-dspark-q4-paired-001", "paired_horizons.json"),
    "dspark_q4_round_cost": ("P5-R4-dspark-q4-round-cost-001", "round_cost.json"),
    "full_d20_dspark_q8_round_cost": ("P5-R4-full-d20-dspark-q8-round-cost-001", "round_cost.json"),
    "full_d20_matched_round_cost": ("P5-R4-full-d20-matched-round-cost-001", "round_cost.json"),
    "original_rom_fixed_comparison": ("P5-R4-fixed-rom-control-pair-001", "paired_horizons.json"),
    "long_input_actual_eos": ("P5-R4-context-eos-pair-001", "paired_horizons.json"),
    "official_eagle_fixed_comparison": ("P5-R4-fixed-official-eagle-pair-001", "paired_horizons.json"),
    "compact_eagle_426_comparison": ("P5-R3-eagle-426-dev-pair-001", "paired_horizons.json"),
    "adaptive_load": ("P5-R4-mixed-v4_c2_adapt-001", "openloop_results.json"),
    "adaptive_comparison": ("P5-R4-adaptive-mixed-pair-001", "openloop_comparison.json"),
    "adaptive_widths": ("P5-R4-adaptive-mixed-pair-001", "adaptive_width_witness.json"),
    "dspark_output": ("P5-R1-dspark-teacher-head-001", "teacher_capture.json"),
    "eagle_output": ("P5-R1-eagle-teacher-head-001", "eagle_capture.json"),
    "eagle_head_runtime": ("P5-R3-eagle-exact-head-pair-001", "paired_horizons.json"),
    "first_divergence": ("P5-R3-first-divergence-002", "first_divergence.json"),
    "c2_same_prefix": ("P5-R2-prefix-replay-C2-001", "prefix_attribution.json"),
    "ar3_same_prefix_control": ("P5-R2-prefix-replay-AR3-001", "prefix_attribution.json"),
    "cache_prefix_integrity": ("P5-R3-live-prefix-integrity-001", "live_prefix_integrity.json"),
    "dspark_same_prefix": ("P5-R4-dspark-serving-prefix-replay-001", "serving_prefix_replay.json"),
    "eagle_same_prefix": ("P5-R4-eagle-serving-prefix-replay-001", "eagle_serving_prefix_replay.json"),
    "eagle_target_graph": ("P5-R4-eagle-targetgraph-pair-001", "paired_horizons.json"),
    "device_memory": ("P5-R4-density-pair-002", "paired_density.json"),
    "full_d20_dspark_memory": ("P5-R4-density-pair-full-d20-dspark-001", "paired_density.json"),
    "context_calibration": ("P5-R4-joint-context-calibration-001", "shared_context_calibration.json"),
    "context_promotion": ("P5-R4-joint-context-promotion-001", "context_promotion.json"),
    "candidate_quality": ("P5-R5-quality-finalists-001", "finalist_quality.json"),
    "reference_quality": ("P5-R5-expanded-ifeval-controls-001", "ifeval_paired.json"),
    "public_reference": ("P5-R5-public-dspark-reference-002", "public_quality_reference.json"),
    "public_native_reference": ("P5-R5-public-native-reference-001", "public_quality_reference.json"),
    "public_reference_pair": ("P5-R5-public-baseline-pair-001", "public_reference_pair.json"),
}
WEIGHT_HASHES = {
    "--v3-checkpoint": ("v3", "checkpoint_sha256"),
    "--v3-basis": ("v3", "basis_sha256"),
    "--phase5-policy": ("phase5_policy", "sha256"),
    "--phase5-dspark-student": ("phase5_dspark_student", "weight_sha256"),
    "--phase5-dspark-basis": ("phase5_dspark", "basis_sha256"),
    "--phase5-dspark-shortlist": ("phase5_dspark_shortlist", "sha256"),
    "--phase5-eagle-student": ("phase5_eagle_student", "checkpoint_sha256"),
    "--phase5-eagle-basis": ("phase5_eagle_student", "basis_sha256"),
    "--phase5-eagle-official": ("phase5_eagle_official", "weights_sha256"),
    "--phase5-official-eagle-head-basis": ("phase5_eagle_official", "projected_head", "basis_sha256"),
}
IDENTITY_KEYS = {value[0] for value in WEIGHT_HASHES.values()} | {
    "phase5_target_graph", "phase5_dspark_verify_width",
}


def required():
    runs = {tag for tag,_ in EVIDENCE.values()} | {"P5-R4-native-official-eagle-select-001"}
    for route in ROUTES:
        runs.add(f"P5-R4-select-{route}-001")
        runs.update(f"P5-R5-{panel}-summary-{route}-{edition}" for panel,(edition,_) in TABLES.items())
    return sorted(runs)


def status(run):
    path = RAW/run/"status"
    return path.read_text().strip() if path.is_file() else "not_dispatched"


@cache
def artifact(path):
    path = path.resolve(strict=True)
    return dict(path=str(path), sha256=file_digest(path), bytes=path.stat().st_size)


def read(tag, filename):
    folder = RAW/tag
    if status(tag) != "passed":
        raise ValueError(f"Required run {tag} is {status(tag)}")
    path = folder/filename
    return json.loads(path.read_text()), dict(
        **artifact(path), run=tag, code_commit=(folder/"code_commit.txt").read_text().strip(),
        command_sha256=artifact(folder/"command.txt")["sha256"],
    )


def deployment_identity(protocol):
    """Use only activation-time model, topology and verifier fields."""
    fields = {key: protocol[key] for key in sorted(IDENTITY_KEYS) if key in protocol}
    if not fields:
        raise ValueError("The selected deployment has no recorded model activation")
    return dict(graph=protocol["graph"], **fields)


def expected_hash(identity, selectors):
    value = identity
    for field in selectors:
        value = value[field]
    return value


def checked_artifact(path, sha):
    actual = artifact(path)
    if actual["sha256"] != sha:
        raise ValueError(f"Recorded deployment bytes differ from {path}")
    return actual


def verify_target_runtime(path, dtype, pinned):
    if Path(path).resolve(strict=True) != Path(pinned).resolve(strict=True) or dtype != "bfloat16":
        raise ValueError(f"Expected the frozen BF16 target at {pinned}")


def verify_target_command(protocol, pinned):
    argv = protocol["argv"]
    verify_target_runtime(argv[argv.index("--model-path") + 1], argv[argv.index("--dtype") + 1], pinned)


def verify_target_files(report, generation):
    root = Path(report["target"])
    for tape in generation["evidence"].values():
        spec = tape["target"]
        verify_target_runtime(spec["--model-path"], spec["--dtype"], root)
    files = {}
    for name, expected in report["files"].items():
        path = root / name
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"The frozen target file has a different length at {path}")
        files[name] = checked_artifact(path, expected["sha256"])
    return files


def model_artifacts(flags, identity):
    weights = {}
    arguments = {key: Path(flags[i + 1]) for i, key in enumerate(flags) if key in WEIGHT_HASHES}
    for key, path in arguments.items():
        sha = expected_hash(identity, WEIGHT_HASHES[key])
        if key == "--phase5-dspark-student":
            manifest = read(path.parent.name, "model/p5_export.json")
            export, receipt = manifest
            if export != identity["phase5_dspark_student"]:
                raise ValueError("The archived DSpark export is a different student than the measured arm")
            command = shlex.split((path.parent / "command.txt").read_text())
            if command[1:3] != ["-m", "phase5.export_dspark"]:
                raise ValueError("The DSpark deployment must have a recorded export command")
            config = artifact(path / "config.json")
            if "config_sha256" in export and config["sha256"] != export["config_sha256"]:
                raise ValueError("The archived DSpark architecture config has changed")
            weights[key] = {
                "config.json": config,
                "model.safetensors": checked_artifact(path / "model.safetensors", sha),
                "export": receipt,
                "training_checkpoint": checked_artifact(Path(command[3]), export["checkpoint_sha256"]),
                "training_context_basis": checked_artifact(
                    Path(command[command.index("--context-basis") + 1]), export["context_basis_sha256"]),
            }
        elif key == "--phase5-eagle-official":
            package, receipt = read(path.parent.name, "official_eagle.json")
            if (package["weights_sha256"], package["revision"]) != (sha, identity["phase5_eagle_official"]["revision"]):
                raise ValueError("The official EAGLE package does not match the activated teacher")
            weights[key] = {"config.json": checked_artifact(path / "config.json", package["config_sha256"]),
                            "model.safetensors": checked_artifact(path / "model.safetensors", sha),
                            "package": receipt}
        else:
            weights[key] = checked_artifact(path, sha)
    if "--v3-checkpoint" in weights:
        import torch

        checkpoint = torch.load(weights["--v3-checkpoint"]["path"], map_location="cpu", mmap=True, weights_only=True)
        config = checkpoint["config"]
        if config["basis_sha256"]:
            actual_basis = Path(arguments.get("--v3-basis") or config["basis_path"])
            weights["rom_basis"] = checked_artifact(actual_basis, config["basis_sha256"])
        weights["original_rom_basis_and_coefficients"] = checked_artifact(
            Path("artifacts/qwen-scaled.pt"), config["base_sha256"])
    return weights


def selected(route, tag, pinned):
    data, source = read(tag, "selected.json")
    choice = data["selection"][route]["winner"]
    measured, receipt = read(choice["run"], "horizon_results.json")
    if receipt["sha256"] != choice["measured_sha256"]:
        raise ValueError(f"Development selection changed beneath {route}")
    verify_target_command(measured["protocol"], pinned)
    identity = deployment_identity(measured["protocol"])
    weights = model_artifacts(choice["flags"], identity)
    if not weights:
        raise ValueError(f"No reproducible weights for the frozen {route} deployment")
    return choice | dict(receipt=source, development=receipt, identity=identity, weights=weights)


def verify_recipe(path, flags):
    options = shlex.split((path/"command.txt").read_text())
    if not flags or options[-len(flags):] != flags:
        raise ValueError(f"Frozen development recipe differs from the actual command at {path}")


def verify_cells(report, panel):
    if panel in ("mixed", "natural"):
        expected = 3 if panel == "mixed" else 5
        if len(report["rates"]) != expected or any(len(x["trace_ids"]) < 3 for x in report["rates"]):
            raise ValueError(f"Incomplete independent arrival blocks for {panel}")
        return
    dims = {(x["batch"],x["output_tokens_each"],x.get("input_tokens_each")) for x in report["cells"]}
    if panel == "fixed":
        expected = {(b,h,None) for b in (1,4,16) for h in (128,1024)}
    elif panel == "context_eos":
        expected = {(b,512,8192) for b in (1,4,16)}
        if report["output_contract"] != "Natural EOS up to the stated cap":
            raise ValueError("The long-input completion test must obey natural EOS")
        for cell in report["cells"]:
            batch = cell["batch"]
            if set(cell["paired_elapsed_speedup"]) != set(cell["arms"]) - {report["candidate"]}:
                raise ValueError("The actual EOS test must compare end-to-end time against every control")
            for row in cell["arms"].values():
                if (row["elapsed_ms"]["paired_groups"] != 16 // batch or row["reference_cases"] != 16
                        or row["sequences"] != 16 or row["output_tokens_after_first_eos"] != 0):
                    raise ValueError("The actual EOS test needs measured completion and reference outcomes")
    else:
        h = 128 if panel == "context" else 512
        expected = {(b,h,n) for b in (1,4,16) for n in (512,2048,8192)}
    if dims != expected or len(report["cells"]) != len(dims):
        raise ValueError(f"Incomplete final physical workload cells for {panel}")


def verify_compact_eagle_runtime(reports, teacher):
    from phase4.horizon_report import align, index, median_ci, runtime
    from phase4.qualify import sample_ci
    from phase5.comparative_evidence import horizon_slot_cost
    from phase5.replay_dspark_service import exact_inputs
    from phase5.replay_eagle_service import report as replay_summary
    from phase5.round_cost import compare

    graph = reports["eagle_target_graph"]
    replay = reports["eagle_same_prefix"]
    cost = next(row for row in reports["development_round_cost"]["results"] if row["contrast"] == "eagle")
    graph_arms = dict(graph="pod_eagle_graph", compact="pod_eagle_eager", native="native")
    paths = {name: Path(graph["receipts"][arm]["path"]) for name, arm in graph_arms.items()}
    paths["official"] = Path(cost["receipts"]["reference"]["path"])
    raw, receipts = {}, {}
    for name, path in paths.items():
        raw[name], receipts[name] = read(path.name, "horizon_results.json")
    if any(receipts[name]["sha256"] != graph["receipts"][arm]["result_digest"] for name, arm in graph_arms.items()):
        raise ValueError("The EAGLE target graph contrast must link its original measured packets")
    if replay["inputs"] != {name: receipts[name]["sha256"] for name in ("native", "compact", "official")}:
        raise ValueError("The EAGLE prefix replay must use the exact eager and teacher serving requests")
    graph_spec, eager_spec = (raw[name]["protocol"] for name in ("graph", "compact"))
    student = eager_spec["phase5_eagle_student"]
    official = raw["official"]["protocol"]["phase5_eagle_official"]
    if (runtime(graph_spec) != runtime(eager_spec) or not graph_spec["graph"] or eager_spec["graph"]
            or graph_spec["phase5_eagle_student"] != student
            or graph_spec["cap"] != 4 or eager_spec["cap"] != 4 or student["tree"] != [3, 1, 4]
            or "True" not in raw["graph"]["sampled_target_graph"] or "True" in raw["compact"]["sampled_target_graph"]
            or not all(raw[name]["draft_graph_replay_shapes"] for name in ("graph", "compact"))
            or replay["checkpoint_sha256"] != student["checkpoint_sha256"]
            or replay["context_basis_sha256"] != student["basis_sha256"]
            or replay["official_weights_sha256"] != official["weights_sha256"]
            or replay["official_revision"] != official["revision"]
            or (official["weights_sha256"], official["revision"]) != (teacher["weights_sha256"], teacher["revision"])):
        raise ValueError("EAGLE runtime attribution needs the frozen shifted student, official teacher and actual Q4 graph")
    if compare("eagle", paths["graph"], paths["official"]) != cost:
        raise ValueError("The same-graph EAGLE slot cost no longer matches its raw pairs")
    panel = RAW / "P4-R2-dev-service-panel-001" / "dev_horizon_panel.json"
    prompts = exact_inputs(panel, paths["native"], paths["compact"], paths["official"])
    effects = replay_summary(replay["records"], prompts)
    if effects != replay["effects"]:
        raise ValueError("EAGLE same-prefix effects differ from the original recorded rows")
    for offset, result in effects.items():
        parents = {}
        for record in replay["records"]:
            if record["prior_output"] == int(offset):
                group = parents.setdefault(record["document"], [0, 0])
                accepted = record["accepted"]
                group[0] += accepted["official"] - accepted["training"]
                group[1] += 1
        result["official_minus_compact_training"] = sample_ci(parents, 6217 + int(offset), replicates=6000)
    _, graph_cases, _ = index(paths["graph"])
    _, eager_cases, _ = index(paths["compact"])
    if graph_cases.keys() != eager_cases.keys():
        raise ValueError("Fixed Q4 graph and eager request groups differ")
    graph_pairs = []
    for cell in graph["cells"]:
        keys = sorted(key for key in graph_cases if key[:2] == (cell["batch"], cell["output_tokens_each"]))
        alignments = [align(graph_cases[k], eager_cases[k]) for k in keys]
        speed = median_ci([graph_cases[k]["raw_tokens_s"] / eager_cases[k]["raw_tokens_s"] for k in keys])
        if speed != cell["paired_speedup"]["pod_eagle_eager"]:
            raise ValueError("The paired target graph speedup differs from the original groups")
        graph_pairs.append(dict(batch=cell["batch"], paired_graph_speedup=speed,
                               slot_cost=horizon_slot_cost(graph_cases, eager_cases, keys),
                               exact_outputs=sum(a for a, _ in alignments), sequences=sum(n for _, n in alignments)))
    return dict(development_checkpoint=student["checkpoint_sha256"], inputs=receipts,
                target_graph_vs_eager=graph_pairs, compact_vs_official_graph=cost, matched_prefix_effects=effects)


def verify_eagle_mechanisms(reports, teacher):
    from phase5.round_cost import compare

    head = reports["eagle_head_runtime"]
    selected = teacher["identity"]["phase5_eagle_official"]
    capture = reports["eagle_output"]
    directories, receipts, variants = {}, {}, {}
    projection = None
    for name in ("eagle3_projected", "eagle3_official"):
        source = head["receipts"][name]
        folder = Path(source["path"])
        raw, receipt = read(folder.name, "horizon_results.json")
        if receipt["sha256"] != source["result_digest"]:
            raise ValueError(f"EAGLE head comparison refers to different raw data at {folder}")
        protocol = raw["protocol"]
        identity = dict(protocol["phase5_eagle_official"])
        projected = identity.pop("projected_head", None)
        if name == head["candidate"]:
            argv = shlex.split((folder / "command.txt").read_text())
            path = Path(argv[argv.index("--phase5-official-eagle-head-basis") + 1])
            if projected["basis_sha256"] != capture["draft_basis_sha256"]:
                raise ValueError("The measured EAGLE output projection differs from the recorded teacher basis")
            projection = dict(rank=projected["rank"], basis=checked_artifact(path, projected["basis_sha256"]))
        elif projected is not None:
            raise ValueError("The original EAGLE head control must use the full output head")
        directories[name], receipts[name], variants[name] = folder, receipt, identity
    if (projection is None or variants["eagle3_projected"] != variants["eagle3_official"]
            or selected["weights_sha256"] != capture["teacher_weight_sha256"]
            or variants["eagle3_official"]["weights_sha256"] != selected["weights_sha256"]):
        raise ValueError("The EAGLE output comparison must hold the teacher weights and verifier geometry fixed")
    costs = compare("EAGLE projected output head", directories["eagle3_projected"],
                    directories["eagle3_official"])
    auxiliary_path = Path("results/derived/phase5_aux_eagle_kv_receipt.json")
    auxiliary = json.loads(auxiliary_path.read_text())
    if auxiliary["teacher_sha256"] != selected["weights_sha256"]:
        raise ValueError("The auxiliary KV study uses a different EAGLE teacher")
    return dict(compact_runtime=verify_compact_eagle_runtime(reports, selected),
                output_head=dict(projection=projection, serving_receipts=receipts,
                                 measured=head["cells"], paired_cost=costs),
                auxiliary_verified_kv=dict(receipt=artifact(auxiliary_path), **auxiliary))


def dspark_model_identity(protocol):
    argv = protocol["argv"]
    path = Path(argv[argv.index("--speculative-draft-model-path") + 1]).resolve()
    if protocol.get("zero_correction"):
        raise ValueError("Expected the original trained DSpark draft")
    return dict(path=str(path), revision=protocol["dspark_revision"],
                weights_sha256=protocol["dspark_weight_sha256"])


def verify_dspark_widths(reports, identity):
    from phase4.horizon_report import align, index, median_ci, runtime

    report = reports["dspark_development_widths"]
    runs, raw, config = {}, {}, {}
    for width in (4, 8):
        receipt = report["receipts"][f"official_q{width}"]
        run = Path(receipt["path"])
        spec, cases, packet = index(run)
        _, source = read(run.name, "horizon_results.json")
        if (source["sha256"] != receipt["result_digest"] or spec["family"] != "dspark"
                or spec["cap"] != width or spec["workload_role"] != "development"
                or not spec["graph"] or "True" not in packet["sampled_target_graph"]
                or dspark_model_identity(spec) != identity):
            raise ValueError(f"Official DSpark Q{width} geometry differs from the frozen teacher")
        runs[width], raw[width], config[width] = source, cases, runtime(spec)
    if config[4] != config[8] or raw[4].keys() != raw[8].keys():
        raise ValueError("The measured official widths must use the same target resources and request groups")
    for key, case in raw[8].items():
        align(case, raw[4][key])
    cells = []
    for cell in report["cells"]:
        batch, horizon = cell["batch"], cell["output_tokens_each"]
        keys = sorted(key for key in raw[8] if key[:2] == (batch, horizon))
        rows = {width: cell["arms"][f"official_q{width}"]["throughput"] for width in (4, 8)}
        if not keys or any(row["paired_groups"] != len(keys) for row in rows.values()):
            raise ValueError("The official verifier-width timing summary differs from the raw groups")
        ratios = [raw[8][key]["raw_tokens_s"] / raw[4][key]["raw_tokens_s"] for key in keys]
        cells.append(dict(batch=batch, output_tokens_each=horizon, throughput=rows,
                          paired_q8_over_q4=median_ci(ratios)))
    by_width = {
        4: reports["dspark_q4_round_cost"]["results"][0],
        8: next(row for row in reports["development_round_cost"]["results"] if row["contrast"] == "dspark"),
    }
    for width, cost in by_width.items():
        if (cost["physical_width"] != width or not cost["target_graph"]
                or cost["receipts"]["reference"]["sha256"] != runs[width]["sha256"]):
            raise ValueError("DSpark slot-cost attribution must use the observed same-width official target graph")
    return dict(receipts=runs, development=cells, same_width_student_cost=by_width)


def verify_official_dspark(reports):
    fixed_report = reports["original_rom_fixed_comparison"]["receipts"]["dspark"]
    fixed, fixed_receipt = read(Path(fixed_report["path"]).name, "horizon_results.json")
    if fixed_receipt["sha256"] != fixed_report["result_digest"]:
        raise ValueError("The official DSpark fixed reference differs from its measured receipt")
    identity = dspark_model_identity(fixed["protocol"])
    path = Path(identity["path"])
    teacher = reports["dspark_output"]
    if path != Path(teacher["teacher_path"]).resolve():
        raise ValueError("The official DSpark deployment and trajectory teacher must use the same model")
    weights = checked_artifact(path / "model.safetensors", identity["weights_sha256"])
    config = checked_artifact(path / "config.json", teacher["teacher_config_sha256"])
    quality = reports["reference_quality"]["receipts"]["dspark"]
    ifeval, ifeval_receipt = read(Path(quality["path"]).parent.name, "openloop_results.json")
    public, public_receipt = read("P5-R5-public-dspark-001", "quality_protocol.json")
    if (ifeval_receipt["sha256"] != quality["result_sha256"]
            or public != reports["public_reference"]["receipt"]
            or dspark_model_identity(ifeval["protocol"]["deployment"]) != identity
            or dspark_model_identity(public["checkpoint"]) != identity):
        raise ValueError("Official DSpark service and quality evidence must refer to the same draft model")
    auxiliary_path = Path("results/derived/phase5_aux_dspark_prefix_readout_receipt.json")
    auxiliary = json.loads(auxiliary_path.read_text())
    if auxiliary["teacher_sha256"] != identity["weights_sha256"]:
        raise ValueError("The auxiliary prefix training diagnostic uses a different DSpark teacher")
    service_path = Path("results/derived/phase5_aux_dspark_prefix_service_receipt.json")
    service = json.loads(service_path.read_text())
    if (service["teacher_sha256"] != identity["weights_sha256"]
            or service["fit_sha256"] != auxiliary["report"]["sha256"]
            or service["head_sha256"] != auxiliary["arms"]["token_kd"]["checkpoint_sha256"]
            or (service["count"], service["prefix_tokens"], service["output_tokens"],
                service["physical_target_queries"]) != (16, 512, 512, 8)):
        raise ValueError("The independent auxiliary Q8 run must deploy the recorded token-KD readout")
    return dict(identity=identity, config=config, weights=weights, fixed=fixed_receipt, ifeval=ifeval_receipt,
                public=public_receipt, development_verifier_width=verify_dspark_widths(reports, identity),
                auxiliary_prefix_readout=dict(receipt=artifact(auxiliary_path), **auxiliary),
                auxiliary_prefix_service=dict(receipt=artifact(service_path), **service))


def verify_full_d20_dspark_memory(reports, dspark_identity):
    original = reports["device_memory"]
    full = reports["full_d20_dspark_memory"]
    if any(full[name] != original[name] for name in
           ("official_sha256", "measured_device_cap_bytes", "context_tokens", "gpu", "verifier_width")):
        raise ValueError("Full D20 must use the measured 8K official DSpark memory control")
    official, receipt = read("P5-R4-density-official-001", "horizon_results.json")
    if (receipt["sha256"] != full["official_sha256"]
            or dspark_model_identity(official["protocol"]) != dspark_identity):
        raise ValueError("The fixed-capacity official controls use different teacher weights")
    measured = full["results"]["r2048_full_d20"]
    raw, raw_receipt = read(measured["raw_run"], "horizon_results.json")
    exported, exported_receipt = read("P5-R4-full-d20-export-dspark-001", "model/p5_export.json")
    aliases = ("checkpoint_sha256", "context_basis_sha256", "weight_sha256")
    identity = raw["protocol"]["phase5_dspark_student"]
    checkpoints = {arm["weights_sha256"] for arm in reports["full_d20_dspark"]["arms"].values()}
    if (raw_receipt["sha256"] != measured["receipt_sha256"] or not raw["memory_budget"]["qualified"]
            or raw["memory_budget"]["cap_bytes"] != full["measured_device_cap_bytes"]
            or exported["checkpoint_sha256"] not in checkpoints
            or any(identity[key] != exported[key] for key in aliases)):
        raise ValueError("The fixed-capacity compact result did not load the verified full-D20 export")
    return dict(comparison=full, candidate=raw_receipt, export=exported_receipt, official=receipt)


def verify_results(report, panel, winner, route, teacher, pinned, dspark_identity):
    name = winner["arm"]
    if report["candidate"] != name:
        raise ValueError(f"Wrong selected deployment for {route}/{panel}")
    if panel in ("mixed", "natural"):
        if report["diagnostic"] or (report["ttft_slo_s"],report["tpot_slo_s"]) != (1.,.080):
            raise ValueError(f"Different same-engine continuous service protocol for {route}/{panel}")
        path_key, sha_key = "path", "result_sha256"
    else:
        path_key, sha_key = "path", "result_digest"
    verify_cells(report,panel)
    controls = MAIN_BASELINES if panel in ("mixed", "natural", "fixed") else CONTEXT_BASELINES
    if panel == "context_eos":
        controls = controls - {"eagle3"}
    receipts = report["receipts"]
    if set(receipts) != controls | {name}:
        raise ValueError(f"Missing strong comparison arms for {route}/{panel}")
    outputs = {}
    for arm,metadata in receipts.items():
        if panel in ("mixed", "natural"):
            live = metadata["runtime"]
            verify_target_runtime(live["target"], live["dtype"], pinned)
        else:
            verify_target_command(metadata["args"], pinned)
        raw = Path(metadata[path_key])
        if panel not in ("mixed", "natural"):
            raw = raw/"horizon_results.json"
        if panel == "context_eos":
            protocol = metadata["args"]
            expected_run = f"P5-R4-context-eos-{arm}-001"
            frozen = RAW / "P5-R2-source-context-002" / "source_context_confirm.json"
            if (not protocol.get("respect_eos") or protocol["inputs_sha256"] != artifact(frozen)["sha256"]
                    or protocol["input_context_lengths"] != [8192] or raw.parent.name != expected_run):
                raise ValueError(f"The actual EOS result does not use the sealed 8K requests for {arm}")
        if status(raw.parent.name) != "passed" or artifact(raw)["sha256"] != metadata[sha_key]:
            raise ValueError(f"Missing or changed paired raw output at {raw}")
        if (panel != "context_eos" and arm == name
                and raw.parent.name != f"P5-R4-confirm-{panel}-{route}-001"):
            raise ValueError("Serving comparisons must use the sealed confirmation per route")
        selected_arm = winner if arm == name else teacher if arm == "eagle3_official" else None
        if selected_arm is not None or arm == "dspark":
            packet = json.loads(raw.read_text())["protocol"]
            measured = packet["deployment"] if panel in ("mixed", "natural") else packet
            if arm == "dspark" and dspark_model_identity(measured) != dspark_identity:
                raise ValueError(f"The official DSpark comparison used different draft weights at {raw}")
            if selected_arm is not None:
                verify_recipe(raw.parent, selected_arm["flags"])
                if deployment_identity(measured) != selected_arm["identity"]:
                    raise ValueError(f"The measured {arm} activation changed beneath {raw}")
        outputs[arm] = artifact(raw)
    return outputs


def compact(report, panel):
    if panel in ("mixed","natural"):
        return [dict(rate=row["rate"], independent_traces=len(row["trace_ids"]),
                     fastest_control=row["strongest_control"],
                     candidate=row["arms"][report["candidate"]]["median"],
                     strongest_control_ratio_ci95=row["strongest_goodput_ratio_ci95"],
                     paired={name: row["paired"][name]["effects"]["slo_tokens_s"]["ratio"]
                             for name in row["paired"]}) for row in report["rates"]]
    return [dict(B=row["batch"],output=row["output_tokens_each"],context=row.get("input_tokens_each"),
                 fastest_control=row["strongest_control_by_median"],
                 candidate=row["arms"][report["candidate"]],paired=row["paired_speedup"],
                 strongest_control_ratio_ci95=row["strongest_selection_adjusted_ci95"])
            for row in report["cells"]]


def verify_geometry_shapes(report, draft_field, shapes, pairs):
    from phase4.horizon_report import align, index, median_ci, runtime
    from phase5.comparative_evidence import horizon_slot_cost

    signature = None
    cases, receipts = {}, {}
    for name, shape in shapes.items():
        source = report["receipts"][name]
        path = Path(source["path"])
        _, receipt = read(path.name, "horizon_results.json")
        spec, cases[name], packet = index(path)
        draft = dict(spec[draft_field])
        if draft_field == "v3":
            observed = tuple(draft.pop(key) for key in ("depth", "lanes", "physical_width"))
        else:
            observed = tuple(draft.pop("tree"))
        recipe = (draft, runtime(spec), spec["graph"])
        if signature is None:
            signature = recipe
        if (observed != shape or spec["cap"] != shape[-1] or recipe != signature
                or receipt["sha256"] != source["result_digest"] or spec["workload_role"] != "development"
                or not packet["draft_graph_replay_shapes"]
                or (spec["graph"] and ("True" not in packet["sampled_target_graph"]
                     or spec.get("phase5_target_graph", {}).get("physical_width") != shape[-1]))):
            raise ValueError(f"Shape {name} does not use the same trained draft and measured target runtime")
        receipts[name] = receipt
    comparisons = []
    for candidate, reference in pairs:
        a, b = cases[candidate], cases[reference]
        if a.keys() != b.keys():
            raise ValueError("The verifier geometries require the same independent request groups")
        cells = []
        for batch in (1, 4, 16):
            keys = sorted(key for key in a if key[:2] == (batch, 128))
            alignment = [align(a[key], b[key]) for key in keys]
            speed = median_ci([a[key]["raw_tokens_s"] / b[key]["raw_tokens_s"] for key in keys])
            slot_cost = horizon_slot_cost(a, b, keys)
            if not keys or slot_cost is None:
                raise ValueError("Required a measured speculative slot count in every benchmark cell")
            physical = [a[key]["nominal_target_query_rows"] / b[key]["nominal_target_query_rows"] for key in keys]
            cells.append(dict(batch=batch, throughput_ratio=speed, physical_query_rows_ratio=median_ci(physical),
                              slot_cost=slot_cost,
                              exact_outputs=sum(x for x, _ in alignment), sequences=sum(n for _, n in alignment)))
        comparisons.append(dict(candidate=candidate, reference=reference, cells=cells))
    return dict(checkpoint_sha256=signature[0]["checkpoint_sha256"], target_graph=signature[2],
                shapes=shapes, inputs=receipts, comparisons=comparisons)


def verify_full_development_geometry(reports, sources):
    import subprocess
    import sys

    from phase4.horizon_report import index
    from phase5.select import REFERENCE, choose

    c2 = verify_geometry_shapes(reports["full_d20_c2_geometry"], "v3",
                               {"tree": (4, 2, 6), "chain": (5, 1, 6)}, (("chain", "tree"),))
    native, pairs, _ = index(RAW / REFERENCE)
    best = choose("independent", ("P5-R4-full-d20-dev-c2local-001", "P5-R4-full-d20-dev-c2g-001"), native, pairs)["winner"]
    c2_arms = reports["full_d20_c2_summary"]["arms"]
    if (c2["inputs"]["tree"]["run"] != best["run"]
            or c2["checkpoint_sha256"] not in {a["periodic_best_dev"]["weights_sha256"] for a in c2_arms.values()}):
        raise ValueError("The C2 chain must use the faster full-D20 local or global tree checkpoint")
    eagle = verify_geometry_shapes(reports["full_d20_eagle_geometry"], "phase5_eagle_student",
                                  {"q4": (3, 1, 4), "chain": (5, 1, 6), "tree": (4, 2, 6)},
                                  (("chain", "q4"), ("tree", "q4"), ("tree", "chain")))
    fit = RAW / sources["full_d20_eagle"]["run"]
    path = subprocess.check_output([sys.executable, "reproduce/phase5-best-student.py", str(fit)], text=True).strip()
    arm = Path(path).stem.removesuffix("-best")
    if (eagle["checkpoint_sha256"] != reports["full_d20_eagle"]["arms"][arm]["weights_sha256"]
            or not (eagle["target_graph"] and c2["target_graph"])):
        raise ValueError("The full-D20 geometry comparisons must use development-selected checkpoints and actual target graphs")
    return dict(independent=c2, recursive=eagle,
                scope="Only matched development requests. Geometry and query rows are isolated for each selected checkpoint.")


def verify_full_training(reports, sources):
    coverage = reports["full_d20_index"]["full_d20"]
    if coverage["native_receipt_sha256"] != sources["generated_dataset"]["sha256"]:
        raise ValueError("The expanded training cohort differs from the verified native data")
    size = coverage["original_all_routes"] + coverage["supplemental_all_routes"]
    index = sources["full_d20_index"]["sha256"]
    c2 = reports["full_d20_c2"]
    c2_curves = reports["full_d20_c2_summary"]["arms"]
    if ((c2["train_index_sha256"], c2["eligible_train_prompts"], c2["updates"]) != (index, size, 6300)
            or set(c2_curves) != {"C2Local", "C2G"}
            or any(arm["curve"][-1]["update"] != 6300 for arm in c2_curves.values())):
        raise ValueError("C2 did not train on the same full observed data with the declared update budget")
    batch = c2["batch"]
    draws = c2["updates"] * batch
    c2_run = sources["full_d20_c2"]["run"]
    local, local_receipt = read(c2_run, "C2Local-exposure.json")
    global_memory, global_receipt = read(c2_run, "C2G-exposure.json")
    late = str(local["late_min_offset"])
    if (local != global_memory or local["second_pool_role"] != "late"
            or local["requested_windows"] != draws
            or local["windows_by_min_offset"]["0"] != local["eligible_greedy_windows"]
            or local["windows_by_min_offset"][late] != local["second_pool"]):
        raise ValueError("C2 memory arms require the same measured exposure and training budget")
    exposure = {"c2": dict(**local, receipts={"C2Local": local_receipt, "C2G": global_receipt})}
    scored = {}
    anchors = sum(row["dspark"]["anchors"] for cohort in reports["full_d20_index"]["cohorts"]
                  for row in cohort["requests"].values()
                  if row["split"] == "train" and {"c2", "dspark", "eagle"} <= row.keys())
    for family in ("dspark", "eagle"):
        fit = reports[f"full_d20_{family}"]
        if ((fit["recipe"]["train_index_sha256"], fit["train_prompts"], fit["recipe"]["steps"]) != (index, size, 6300)
                or set(fit["arms"]) != {"operator", "learned"}
                or len({arm["trainable_parameters"] for arm in fit["arms"].values()}) != 1
                or any(arm["curves"][-1]["step"] != 6300 for arm in fit["arms"].values())):
            raise ValueError(f"{family} did not complete the equal-budget full D20 comparison")
        sampling = fit["sampling"]
        if (fit["recipe"]["batch"] != batch or sampling["requested_draws_per_arm"] != draws
                or sampling["anchors_by_min_offset"]["0"] != anchors or fit["train_anchors"] != anchors
                or str(sampling["late_min_offset"]) != late
                or sampling["late_draws_per_batch"] / batch != local["second_pool_fraction"]):
            raise ValueError(f"{family} must match the verified shared anchors and predeclared sampling budget")
        exposure[family] = sampling
        scored[family] = dict(
            self_fed_every=fit["recipe"]["self_fed_every"],
            positions_by_arm={
                name: arm["curves"][-1]["scored_training_positions"] for name, arm in fit["arms"].items()
            },
            scope="Scheduled draws and optimizer updates are shared. The self-fed prefix mask "
                  "determines each arm's actual supervised-token count.",
        )
    if exposure["dspark"] != exposure["eagle"]:
        raise ValueError("Both compact families must use the same anchor and offset exposure")
    return dict(**coverage, training_exposure=exposure, scored_student_supervision=scored)


def verify_full_confirmations(reports, sources):
    from phase4.qualify import paired
    from phase5.compare_acceptance import paired_scopes
    from phase5.markov_attribution import summarize as summarize_markov

    cohort, = reports["paired_confirmation_index"]["cohorts"]
    confirm = {key: row for key, row in cohort["requests"].items() if row["split"] == "confirm"}
    if cohort["run_ids"]["target"] != "P5-R2-D20-generate-confirm-001" or len(confirm) != 512:
        raise ValueError("Full-D20 comparisons must use the sealed 512-request confirmation cohort")
    c2_report = reports["full_d20_c2_confirmation"]
    c2_run = sources["full_d20_c2_confirmation"]["run"]
    c2_fit = sources["full_d20_c2"]["run"]
    shape = "4x2x6"
    c2_arms = ("C2G", "C2Local")
    if (c2_report["split"] != "confirm" or c2_report["shapes"] != [[4, 2, 6]]
            or set(c2_report["arms"]) != set(c2_arms)
            or c2_report["basis_sha256"] != cohort["evidence"]["c2"]["basis_sha256"]):
        raise ValueError("C2 memory comparison must pair the declared shape and POD coordinates")
    c2_rows, c2_artifacts = {}, {}
    for name in c2_arms:
        model = c2_report["arms"][name]
        checkpoint = RAW / c2_fit / f"{name}-periodic-best.pt"
        fitted = reports["full_d20_c2_summary"]["arms"][name]["periodic_best_dev"]
        if (Path(model["checkpoint"]) != checkpoint or model["sha256"] != fitted["weights_sha256"]
                or model["independent_tasks"] != cohort["coverage"]["confirm"]["c2"]):
            raise ValueError(f"C2 confirmation did not load the full-D20 checkpoint for {name}")
        rows = RAW / c2_run / f"{name}.jsonl"
        with rows.open() as stream:
            c2_rows[name] = [json.loads(line) for line in stream]
        score = model["scores"][shape]
        metrics = score["metrics"]["all"]
        count = len(c2_rows[name])
        if (not count or score["cap"] != 6 or metrics["anchors"] != count
                or metrics["tree_accepted"] != sum(row["accepted"] for row in c2_rows[name]) / count):
            raise ValueError("C2 summary does not match its raw Q6 observations")
        for row in c2_rows[name]:
            native = confirm[row["prompt_id"]]
            if row["setting"] != shape or row["group"] != native["document"] or row["domain"] != native["domain"]:
                raise ValueError("C2 acceptance rows differ from the frozen confirmation source")
        c2_artifacts[name] = dict(weights=checked_artifact(checkpoint, model["sha256"]), rows=artifact(rows))
    c2_pair = paired(c2_rows["C2G"], c2_rows["C2Local"], 8, 9415)
    if c2_report["pairwise"] != {"C2Local": {shape: c2_pair}}:
        raise ValueError("C2 paired intervals differ from the recorded raw observations")
    gate_off_path = RAW / c2_run / f"C2G-{shape}-global-off.jsonl"
    with gate_off_path.open() as stream:
        gate_off = [json.loads(line) for line in stream]
    global_effect = paired(c2_rows["C2G"], gate_off, 8, 9415)
    intervention = c2_report["arms"]["C2G"]["global_memory_ablation"][shape]
    if global_effect != intervention["paired"] or any(row["setting"] != shape for row in gate_off):
        raise ValueError("Global-memory attribution must pair the same C2G checkpoint, geometry and exact anchors")
    c2_artifacts["C2G"]["global_off_rows"] = artifact(gate_off_path)
    result = dict(independent=dict(artifacts=c2_artifacts, cap=6, paired=c2_pair,
                                   paired_global_memory_effect=global_effect))
    for route, family in (("parallel", "dspark"), ("recursive", "eagle")):
        key = f"full_d20_{family}"
        fit, fit_run = reports[key], sources[key]["run"]
        summary = reports[f"{key}_confirmation"]
        teacher_file = "confirm-draft-teacher.pt" if family == "dspark" else "confirm-eagle-teacher.pt"
        teacher_sha = cohort["evidence"][family]["files"][teacher_file]
        shared_sha = cohort["evidence"]["dspark"]["manifest_sha256"]
        eligible = [row for row in confirm.values() if family in row]
        parents = {row["document"] for row in eligible}
        anchor_count = sum(row[family]["anchors"] for row in eligible)
        observations, retained = {}, {}
        for name, side in (("operator", "candidate"), ("learned", "reference")):
            tag = f"P5-R4-confirm-full-{family}-{name}-acceptance-001"
            observed, receipt = read(tag, "confirm_acceptance.json")
            model = fit["arms"][name]
            selected = summary[side]
            if (selected != dict(arm=name, step=model["best_step"], receipt_sha256=receipt["sha256"])
                    or observed["checkpoint_sha256"] != model["weights_sha256"]
                    or observed["training_step"] != model["best_step"]
                    or observed["model"] != fit["architecture"]
                    or observed["training_history"] != fit["recipe"]["history"]
                    or observed["shared_trajectory_receipt"] != shared_sha
                    or observed["teacher_trajectory_sha256"] != teacher_sha
                    or len(observed["records"]) != anchor_count
                    or set(observed["parent_documents"]) != parents
                    or observed["scopes"]["all"]["prompts"] != len(eligible)):
                raise ValueError(f"Full-D20 {family}/{name} was evaluated on different weights or prefixes")
            checkpoint = RAW / fit_run / f"{name}-best.pt"
            retained[name] = dict(confirmation=receipt, weights=checked_artifact(checkpoint, model["weights_sha256"]))
            observations[name] = observed
        replay = paired_scopes(observations["operator"], observations["learned"], summary["bootstrap_seed"])
        if (summary["effect"] != "initialization" or summary["bootstrap_unit"] != "source document"
                or summary["completed_training_updates"] != fit["recipe"]["steps"]
                or {item["trainable_parameters"] for item in fit["arms"].values()} != {summary["trainable_parameters"]}
                or summary["scopes"] != replay):
            raise ValueError(f"Full-D20 {family} is not an equal-budget paired initialization comparison")
        result[route] = dict(artifacts=retained, paired=replay)
        if family == "dspark":
            markov, receipt = read("P5-R4-confirm-full-dspark-markov-001", "markov_attribution.json")
            history = str(fit["recipe"]["history"])
            measured = markov["window_results"][history]
            replay = summarize_markov(markov["rows"], fit["architecture"]["steps"])[history]
            if (markov["split"] != "confirm"
                    or markov["checkpoint_sha256"] != fit["arms"][markov["arm"]]["weights_sha256"]
                    or set(markov["archives_sha256"].values()) != {teacher_sha}
                    or set(markov["parent_documents"]) != parents or measured["all"]["anchors"] != anchor_count
                    or "first_token_oracle" not in measured["all"] or measured != replay):
                raise ValueError("DSpark Markov attribution differs from the frozen full-D20 confirmation")
            result[route]["markov_control"] = dict(receipt=receipt, arm=markov["arm"], scopes=measured)
    return result


def verify_public_task_sources(independence, generation, generation_sha, protocols):
    counts = dict(train=generation["requested_prompts"]["train"] + generation["supplemental_requests"],
                  dev=generation["requested_prompts"]["dev"])
    if (independence["training_receipt_sha256"] != generation_sha
            or independence["records"] != counts
            or independence["direct_task_id_matches"] or independence["exact_task_text_matches"]):
        raise ValueError("Expected independent public tasks against the exact D20 training corpus")
    for protocol in protocols:
        if (protocol["evaluator_source_sha256"] != independence["public_source_sha256"]
                or protocol["tokenization_sha256"] != independence["tokenizer_sha256"]):
            raise ValueError("Public results must use the task and tokenizer bytes checked for independence")


def verify_quality_winners(winners, scores, pinned, public_independence, generation, generation_sha):
    routes = sorted(((item["score"], route) for route, item in winners.items()), reverse=True)[:2]
    finalists = {winners[route]["arm"]: route for _, route in routes}
    if set(scores["finalists"]) != finalists.keys():
        raise ValueError("Quality candidates differ from the predeclared two best development deployments")
    ifeval, ir = read("P5-R5-expanded-ifeval-paired-001", "ifeval_paired.json")
    public, pr = read("P5-R5-public-qualification-paired-001", "public_quality_paired.json")
    if (scores["ifeval_sha256"], scores["public_sha256"]) != (ir["sha256"], pr["sha256"]):
        raise ValueError("Final quality statistics refer to other raw scoring receipts")
    verify_public_task_sources(public_independence, generation, generation_sha, public["receipts"].values())

    checks = {}
    for arm, route in finalists.items():
        winner = winners[route]
        raw = Path(ifeval["receipts"][arm]["path"])
        if (raw.parent.name != f"P5-R5-ifeval-{route}-001" or status(raw.parent.name) != "passed"
                or artifact(raw)["sha256"] != ifeval["receipts"][arm]["result_sha256"]):
            raise ValueError(f"The IFEval raw output for {arm} differs from the reported scoring")
        verify_recipe(raw.parent, winner["flags"])
        protocol = json.loads(raw.read_text())["protocol"]
        live = protocol["runtime"]
        verify_target_runtime(live["target"], live["dtype"], pinned)
        if deployment_identity(protocol["deployment"]) != winner["identity"]:
            raise ValueError(f"IFEval used a different loaded model for {arm}")
        run = f"P5-R5-public-{route}-001"
        measured, receipt = read(run, "quality_protocol.json")
        verify_target_command(measured, pinned)
        if measured != public["receipts"][arm] or deployment_identity(measured["checkpoint"]) != winner["identity"]:
            raise ValueError(f"Public coding and math tests used a different deployment for {arm}")
        verify_recipe(RAW / run, winner["flags"])
        generation, generation_receipt = read(run, "quality_generation.json")
        checked = {name: checked_artifact(RAW / run / name, sha) for name, sha in generation["artifacts"].items()}
        checks[arm] = dict(route=route, ifeval=artifact(raw), public=receipt, public_generation=generation_receipt,
                           public_artifacts=checked)
    return dict(finalists=checks, paired_ifeval=ir, paired_public=pr)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--required-runs", action="store_true")
    args = cli.parse_args()
    if args.required_runs:
        print(*required(),sep="\n")
        return
    reports, sources = {}, {}
    for key,(tag,file) in EVIDENCE.items():
        reports[key], sources[key] = read(tag,file)
    if reports["generated_dataset"]["requested_prompts"]["train"] != 20_000:
        raise ValueError("D20 evidence does not cover all unique frozen training inputs")
    training = verify_full_training(reports, sources)
    full_geometry = verify_full_development_geometry(reports, sources)
    independent_acceptance = verify_full_confirmations(reports, sources)
    controls = reports["reference_quality"]
    quality = reports["candidate_quality"]
    if (controls["reference"] != "native" or quality["nominal_margin"] != .02
            or quality["ifeval_controls_sha256"] != sources["reference_quality"]["sha256"]
            or tuple(quality["reference_public"]) != ("native", "dspark")
            or any(row["nominal_margin"] != .02 for row in controls["endpoints"].values())):
        raise ValueError("The finalized artifact must retain the declared absolute quality margin")
    if reports["public_reference_pair"]["comparisons"] != quality["public_dspark_vs_native"]:
        raise ValueError("Reference scores must agree across public pairing and finalist qualification")
    adaptive = reports["adaptive_comparison"]
    if (adaptive["receipts"]["v4_c2_adapt"]["result_sha256"] != sources["adaptive_load"]["sha256"]
            or reports["adaptive_widths"]["paired_report_sha256"] != sources["adaptive_comparison"]["sha256"]):
        raise ValueError("Adaptive physical row receipts must refer to the measured adaptive deployment")
    pinned = reports["target"]["target"]
    dspark_reference = verify_official_dspark(reports)
    winners = {route: selected(route, f"P5-R4-select-{route}-001", pinned) for route in ROUTES}
    teacher = selected("official_eagle", "P5-R4-native-official-eagle-select-001", pinned)
    eagle_mechanisms = verify_eagle_mechanisms(reports, teacher)
    public_independence = reports["public_independence"]
    native_data = reports["generated_dataset"]
    native_digest = sources["generated_dataset"]["sha256"]
    verify_public_task_sources(public_independence, native_data, native_digest,
                               (reports[key]["receipt"] for key in ("public_native_reference", "public_reference")))
    quality_deployments = verify_quality_winners(winners, quality, pinned, public_independence, native_data, native_digest)
    by_route = {}
    combined_panels = {panel: {} for panel in TABLES}
    for route,winner in winners.items():
        results = {}
        for panel,(edition,name) in TABLES.items():
            report, source = read(f"P5-R5-{panel}-summary-{route}-{edition}",name)
            combined_panels[panel][route] = report
            results[panel] = dict(
                receipt=source, raw=verify_results(report,panel,winner,route,teacher,pinned,dspark_reference["identity"]),
                measured=compact(report,panel),
            )
        by_route[route] = dict(winner=winner, results=results)
    actual_eos = reports["long_input_actual_eos"]
    actual_eos_raw = verify_results(actual_eos, "context_eos", winners["parallel"], "parallel",
                                    teacher, pinned, dspark_reference["identity"])
    target_files = verify_target_files(reports["target"], reports["generated_dataset"])
    out = Path(os.environ["ROM_NEXT_RUN"])
    learning = write_learning_curves(out, "full")
    save_json(out/"phase5_evidence.json",dict(
        development_learning_curves=learning,
        routes=by_route, official_eagle_selection=teacher, official_dspark_reference=dspark_reference,
        eagle_projection_and_kv=eagle_mechanisms,
        receipts=sources, frozen_target_files=target_files,
        comparative_serving=combined(combined_panels, controls["endpoints"], quality["public_dspark_vs_native"]),
        long_input_actual_eos=dict(raw=actual_eos_raw, cells=actual_eos["cells"]),
        observed_device_memory=reports["device_memory"],
        full_d20_dspark_fixed_memory=verify_full_d20_dspark_memory(reports, dspark_reference["identity"]),
        full_d20_independent_acceptance=independent_acceptance,
        full_d20_verifier_geometry=full_geometry,
        full_d20_round_cost=dict(dspark_q8=reports["full_d20_dspark_q8_round_cost"],
                                 matched_width=reports["full_d20_matched_round_cost"]),
        candidate_quality=quality["comparisons"], quality_references=controls["endpoints"],
        public_dspark_vs_native=quality["public_dspark_vs_native"], quality_deployments=quality_deployments,
        public_task_independence=public_independence,
        d20=dict(prompts=reports["generated_dataset"]["requested_prompts"],
                 tokens=reports["generated_dataset"]["generated_tokens"],
                 actual_common_training=training),
        scope="Required same-engine evidence and selected immutable artifacts. The faster measured "
              "reference and its independent quality evidence remain visible together. "
              "Actual research interpretation uses the underlying paired cases.",
    ))
    print("Verified three frozen route selections, five serving panels per route, and independent quality",flush=True)


if __name__ == "__main__":
    main()

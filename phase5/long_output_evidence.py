"""Bind the natural long-output replay to the frozen deployments and Native cohort."""

import json
from pathlib import Path

from phase4.horizon_report import median_ci
from phase5.density_report import accelerator
from phase5.evidence_bundle import (
    checked_artifact, deployment_identity, dspark_model_identity, read, status,
    verify_recipe, verify_target_command,
)


PANEL = "P5-R8-eos1024-panel-001"
FIT = "P5-R6-eagle-fit-d50-001"
SHAPE = "P5-R6-eagle-scaling-select-001"
BASELINE_OPTIONS = (
    "--speculative-algorithm", "--speculative-draft-model-path", "--speculative-num-steps",
    "--speculative-eagle-topk", "--speculative-num-draft-tokens",
    "--attention-backend", "--sampling-backend",
)


def baseline_signature(protocol):
    argv = protocol["argv"]
    flags = tuple(argv[argv.index(flag) + 1] if flag in argv else None for flag in BASELINE_OPTIONS)
    return tuple(protocol[key] for key in ("family", "cap", "graph", "zero_correction", "checkpoint_sha256")), flags


def confirm(report, known):
    d20, d20_receipt = read("P5-R5-complete-evidence-001", "phase5_evidence.json")
    panel, panel_receipt = read(PANEL, "native_long_output.json")
    fit, fit_receipt = read(FIT, "student_fit.json")
    geometry, shape_receipt = read(SHAPE, "selected.json")
    target, _ = read("P5-R3-public-target-reference-001", "pinned_target.json")
    selected = {row["winner"]["arm"]: row["winner"] for row in d20["routes"].values()}
    selected["eagle3_official"] = d20["official_eagle_selection"]
    original = d20["routes"]["parallel"]["results"]["fixed"]["raw"]
    baselines = {"native", "rom", "dflash", "dspark"}
    candidate = "d50_operator"
    if (set(known) != selected.keys() | baselines | {candidate}
            or report["candidate"] != candidate or report["published_eos_ids"] != panel["eos_ids"]):
        raise ValueError("The long replay requires the complete frozen deployment comparisons and EOS contract")

    prompts, horizon = panel["selection"], panel["output_cap"]
    expected = {(4, horizon, 0, group) for group in range(len(prompts) // 4)}
    keys = sorted(expected)
    cards, cap_counts, receipts = set(), {}, {}
    for name, (protocol, cases, graph) in known.items():
        source = report["receipts"][name]
        folder = Path(source["path"])
        if (status(folder.name) != "passed" or not protocol.get("respect_eos")
                or protocol["workload_role"] != "independent-native-long-confirmation"
                or protocol["inputs_sha256"] != panel_receipt["sha256"] or cases.keys() != expected):
            raise ValueError(f"{name} must replay all frozen long B4 groups with EOS enabled")
        verify_target_command(protocol, target["target"])
        cards.add(accelerator(folder))
        for key in keys:
            rows = cases[key]["input_and_length"]
            start = 4 * key[3]
            if [(r["problem"], r["input_ids"], r["output_length"]) for r in rows] != [
                    (row["id"], row["input_ids"], horizon) for row in prompts[start:start + 4]]:
                raise ValueError("The replay request order must match the sealed task-balanced groups")

        if name in selected:
            deployment = selected[name]
            verify_recipe(folder, deployment["flags"])
            if deployment_identity(protocol) != deployment["identity"]:
                raise ValueError(f"{name} changed its frozen development deployment")
        elif name == candidate:
            flags = geometry["winner"]["flags"]
            verify_recipe(folder, flags)
            shape = flags.index("--phase5-eagle-tree") + 1
            measured = protocol["phase5_eagle_student"]
            if (measured["tree"] != list(map(int, flags[shape:shape + 3]))
                    or measured["checkpoint_sha256"] != fit["arms"]["operator"]["weights_sha256"]
                    or not graph["draft_graph_replay_shapes"]):
                raise ValueError("Serve the selected D50 weights and graph shape")
        else:
            raw = checked_artifact(Path(original[name]["path"]), original[name]["sha256"])
            previous = json.loads(Path(raw["path"]).read_text())["protocol"]
            if baseline_signature(protocol) != baseline_signature(previous):
                raise ValueError(f"{name} differs from its established deployment")
            if name == "dspark" and dspark_model_identity(protocol) != d20["official_dspark_reference"]["identity"]:
                raise ValueError("The full DSpark control must retain its official checkpoint")

        receipts[name] = checked_artifact(folder / "horizon_results.json", source["result_digest"])
        cap_counts[name] = {key: sum(len(row["output_ids"]) == horizon for row in cases[key]["rows"]) for key in keys}

    if len(cards) != 1:
        raise ValueError("Compare all replay arms on the same recorded A40 configuration")
    long_groups = [key for key in keys if cap_counts["native"][key] == 4]
    equal_work = {
        name: median_ci([cases[key]["seconds"] / known[candidate][1][key]["seconds"]
                         for key in long_groups if cap_counts[candidate][key] == cap_counts[name][key] == 4])
        for name, (_, cases, _) in known.items() if name != candidate
    }
    return dict(panel=panel_receipt, d20_deployments=d20_receipt, d50_fit=fit_receipt,
                d50_geometry=shape_receipt, raw=receipts, gpu=cards.pop(), groups=len(keys),
                sequences_at_cap={name: sum(counts.values()) for name, counts in cap_counts.items()},
                native_full_length_groups=len(long_groups), same_cap_elapsed_speedup=equal_work,
                scope="The primary measurements include all sealed Native-selected groups. The elapsed-time "
                      "sensitivity subset requires Native and both comparator arms to emit the full cap for "
                      "all four sequences. Report the available group count for every contrast.")

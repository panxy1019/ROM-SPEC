"""Connect measured A40 draft-cache allocations to whole-device peaks."""

import argparse
import json
import os
from pathlib import Path
import re

from benchmarks.paired_rom import save_json
from phase4.horizon_report import align, index, median_ci, runtime
from phase5.density_report import accelerator
from phase5.evidence_bundle import RAW, artifact, checked_artifact, read


POOL = re.compile(r"KV Cache is allocated\. #tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB")
MIB = 1024 ** 2
PACKAGE = "P5-R2-eagle-official-package-001"
OFFICIAL_SELECTION = "P5-R4-native-official-eagle-select-001"


def pools(folder):
    log = (folder / "server.log").read_text()
    if "Using KV cache dtype: torch.bfloat16" not in log:
        raise ValueError(f"Expected BF16 KV storage at {folder}")
    return [dict(slots=int(count), logged_K=float(key), logged_V=float(value))
            for count, key, value in POOL.findall(log)]


def matched_width(volume, width, config, package, best_official_run, best_official_tape):
    candidate = f"{volume}_operator"
    control = "matched_official_eagle"
    pair, pair_receipt = read(f"P5-R6-eagle-{volume}-pair-q{width}-001", "paired_horizons.json")
    left, right = (Path(pair["receipts"][arm]["path"]) for arm in (candidate, control))
    a, lcases, la = index(left)
    b, rcases, rb = index(right)
    gpu = accelerator(left)
    if (runtime(a) != runtime(b) or lcases.keys() != rcases.keys() or gpu != accelerator(right)
            or any(p["cap"] != width or not p["graph"] or "True" not in x["sampled_target_graph"]
                   for p, x in ((a, la), (b, rb)))):
        raise ValueError("Use matched request groups, verifier geometry and actual A40 graph replay")

    _, best_cases, _ = best_official_tape
    dspark = Path(pair["receipts"]["dspark"]["path"])
    dspark_spec, dspark_cases, dspark_packet = index(dspark)
    if (any(runtime(p) != runtime(a) or cases.keys() != lcases.keys()
            or not p["graph"] or "True" not in packet["sampled_target_graph"]
            for p, cases, packet in (best_official_tape, (dspark_spec, dspark_cases, dspark_packet)))
            or accelerator(best_official_run) != gpu or accelerator(dspark) != gpu):
        raise ValueError("The deployment-selected EAGLE and full DSpark need the same measured runtime and groups")

    model = a["phase5_eagle_student"]
    teacher = b["phase5_eagle_official"]
    if (model["tree"] != teacher["tree"] or teacher["weights_sha256"] != package["weights_sha256"]
            or teacher["revision"] != package["revision"] or "projected_head" in teacher):
        raise ValueError("The geometry or full official teacher identity differs")

    graph = left / "drafter_graph.jsonl"
    with graph.open() as stream:
        loaded, = (row for row in map(json.loads, stream) if row.get("event") == "loaded")
    if (loaded["checkpoint_sha256"] != model["checkpoint_sha256"]
            or loaded["architecture"] != model["architecture"]):
        raise ValueError("The compact drafter graph receipt has a different checkpoint")

    target_compact, = pools(left)
    target_official, draft_official = pools(right)
    draft_payload = (draft_official["slots"] * config["draft_num_hidden_layers"]
                     * config["num_key_value_heads"] * config["head_dim"] * 2 * 2)
    cells = []
    for batch in (1, 4, 16):
        keys = sorted(key for key in lcases if key[0] == batch)
        controls = dict(matched_official_eagle=rcases, selected_official_eagle=best_cases, dspark=dspark_cases)
        for cases in controls.values():
            for key in keys:
                align(lcases[key], cases[key])
        speedup = {name: median_ci([lcases[key]["raw_tokens_s"] / cases[key]["raw_tokens_s"] for key in keys])
                   for name, cases in controls.items()}
        sealed = next(row for row in pair["cells"] if row["batch"] == batch)["paired_speedup"]
        if any(speedup[name] != sealed[name] for name in ("matched_official_eagle", "dspark")):
            raise ValueError("The serving ratios must reconcile with the original paired report")
        a_peaks = [lcases[key]["peak_nvml_bytes"] / MIB for key in keys]
        b_peaks = [rcases[key]["peak_nvml_bytes"] / MIB for key in keys]
        cells.append(dict(batch=batch, compact_max_mib=max(a_peaks), official_max_mib=max(b_peaks),
                          paired_throughput_ratio=speedup, paired_nvml_peak_delta_mib=median_ci(
                              [x - y for x, y in zip(a_peaks, b_peaks, strict=True)])))
    return dict(width=width, tree=model["tree"], gpu=gpu, pair=pair_receipt,
                compact_graph_receipt=artifact(graph),
                raw={name: checked_artifact(path / "horizon_results.json", pair["receipts"][name]["result_digest"])
                     for name, path in ((candidate, left), (control, right), ("dspark", dspark))},
                target_kv=target_compact, official_target_kv=target_official,
                equal_target_kv_capacity=target_compact["slots"] == target_official["slots"],
                official_draft_kv=draft_official,
                official_draft_logical_bf16_bytes=draft_payload, compact_history=model["history"],
                compact_parameters_bf16_bytes=loaded["parameter_bytes"],
                compact_committed_state_bytes=loaded["committed_ring_bytes"], cells=cells)


def measure(volume):
    package, receipt = read(PACKAGE, "official_eagle.json")
    config_file = RAW / PACKAGE / "model/config.json"
    config_source = checked_artifact(config_file, package["config_sha256"])
    config = json.loads(config_file.read_text())
    selected, selection_receipt = read(OFFICIAL_SELECTION, "selected.json")
    chosen = selected["selection"]["official_eagle"]["winner"]
    best_official_run = RAW / chosen["run"]
    best_source = checked_artifact(best_official_run / "horizon_results.json", chosen["measured_sha256"])
    best_official_tape = index(best_official_run)
    official = best_official_tape[0]["phase5_eagle_official"]
    if (official["weights_sha256"] != package["weights_sha256"] or official["revision"] != package["revision"]
            or "projected_head" in official):
        raise ValueError("Deployment selection must use the complete official EAGLE teacher")
    return dict(volume=volume, teacher_package=receipt, teacher_config=config_source,
                selected_official_eagle=dict(selection=selection_receipt, raw=best_source, tree=official["tree"]),
                widths=[matched_width(volume, width, config, package, best_official_run, best_official_tape)
                        for width in (4, 6)],
                scope="Closed-loop 128-token development measurements on A40. Official draft KV payload uses "
                      "the recorded pool capacity and BF16 shape. Compact committed state comes from live "
                      "allocated tensors and covers a bounded 512-position history. Whole-device NVML includes "
                      "weights, graph workspace and all pools.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", choices=("d20", "d50"), required=True)
    result = measure(parser.parse_args().volume)
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "cache_attribution.json", result)
    print("Verified matched Q4 and Q6 cache geometry, activation, and whole-device NVML peaks", flush=True)

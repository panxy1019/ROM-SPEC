"""Seal the actual historical inputs before replaying the Phase II controls."""

import json
import os
from pathlib import Path
import subprocess

import torch

from benchmarks.next_sglang_load import TTFT_SLO, TPOT_SLO
from benchmarks.next_sglang_smoke import INPUTS, MODEL, MODES, PANEL
from benchmarks.paired_rom import file_digest, save_json


PHASE_I = Path.cwd().parent / "icml_next"
PHASE_I_COMMIT = "4bde9676baa7f64548d46870fba9e2fac056d5b5"
PLAN_DIGEST = "20b52a5756857c5d44c7e84d98575da6870f4aa69f9347064825e8ac46e2f2ac"
TRACE = Path("results/raw/E2-Q8-native-capacity-eager-001/paired_traces.json")
REPORT = "E2-Q8-openloop-eager-width-report-001"
ENGINE_COMMIT = "127b9e3283f7c2a43234b852ff5c9f1796d53624"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=file_digest(path))


def main():
    if subprocess.check_output(["git", "-C", PHASE_I, "rev-parse", "refs/heads/codex/icml-next"],
                               text=True).strip() != PHASE_I_COMMIT:
        raise ValueError("Phase I branch moved since the preservation checkpoint")
    base = PHASE_I / "results/raw"
    report_dir = base / REPORT
    report = read(report_dir / "report_manifest.json")
    if set(report["files"]) != set(MODES):
        raise ValueError("Historical and registered serving arms disagree")
    for name, digest in report["artifacts"].items():
        if file_digest(report_dir / name) != digest:
            raise ValueError(f"The historical aggregate has changed: {name}")

    trace = read(TRACE)
    inputs = read(INPUTS)
    hashes = {k: fingerprint(path) for k, path in (("trace", TRACE), ("inputs", INPUTS), ("development", PANEL))}
    if trace["graph"] or trace["input_sha256"] != hashes["inputs"]["sha256"]:
        raise ValueError("Trace manifest is not the Phase I eager input contract")
    if inputs["panel_sha256"] != hashes["development"]["sha256"]:
        raise ValueError("Input panel receipt differs from the original cohort")
    if len(trace["traces"]) != 9:
        raise ValueError("Expected all nine registered trace repetitions")
    workload = [dict(id=t["trace"], requests=len(t["requests"]), rate=t["rate"],
                     output_limits=sorted({r["output_length"] for r in t["requests"]}))
                for t in trace["traces"]]
    if any(t["requests"]!=64 or t["output_limits"]!=[32,64,96,128] for t in workload):
        raise ValueError("Unexpected frozen workload dimensions")

    modes = {}
    for mode, record in report["files"].items():
        path = base / record["run"] / "load_results.json"
        actual = fingerprint(path)
        if actual["sha256"] != record["sha256"]:
            raise ValueError(f"Historical load receipt changed for {mode}")
        results = read(path)
        config = results["protocol"]
        if (config["graph"] or config["trace_sha256"] != hashes["trace"]["sha256"]
                or (config["ttft_slo"], config["tpot_slo"]) != (TTFT_SLO, TPOT_SLO)):
            raise ValueError(f"{mode} used a different historical serving protocol")
        modes[mode] = dict(run=record["run"], receipt=actual, argv=config["argv"],
                           role="historical_common_eager", observed_kv=record["reported_kv_token_capacity"])

    published = read(base / "E1-candidate-qualification-002/baseline_manifest.json")["candidates"]
    target = read(MODEL / ".source-manifest.json")
    target_files = []
    for item in target["files"]:
        path = MODEL / item["Name"]
        if not path.is_file():
            continue
        expected = item.get("Sha256")
        size = path.stat().st_size
        if size != item.get("Size"):
            raise ValueError(f"Frozen target file size has changed: {path.name}")
        verified_digest = None if path.suffix == ".safetensors" else file_digest(path)
        if expected and verified_digest and verified_digest.lower() != expected.lower():
            raise ValueError(f"Frozen target file digest has changed: {path.name}")
        target_files.append(dict(file=path.name, bytes=size, published_sha256=expected,
                                 rehashed_sha256=verified_digest, revision=item.get("Revision")))
    actual_rom = fingerprint(Path("artifacts/qwen-scaled.pt"))
    rom_expected = read(Path("assets/legacy/paired-qwen-refined-original-b1.json"))["rom_settings"]["sha256"]
    if actual_rom["sha256"] != rom_expected:
        raise ValueError("ROM checkpoint changed")
    drafter = {"rom": actual_rom}
    for arm, name in (("eagle3", "eagle3-safetensors"), ("dflash", "dflash")):
        p = Path("assets/upstream") / name
        weights = fingerprint(p / "model.safetensors")
        if arm == "dflash" and weights["sha256"] != published[arm]["weights"]["sha256"]:
            raise ValueError("The released DFlash weights changed")
        drafter[arm] = dict(source=published[arm]["public_model"], config=fingerprint(p / "config.json"),
                            loaded_weights=weights, release_receipt=published[arm]["weights"]["sha256"])
    external = Path("../../results/icml-upgrade/external")
    plan = read(external / "replay_plan_receipt.json")
    if plan["windows"] != 533765:
        raise ValueError("Archived replay has a different window schedule")
    archive = dict(replay_plan=fingerprint(external / "replay_plan_receipt.json"),
                   exact_window_digest=plan["exact_window_ids_sha256"], legal_windows=plan["windows"],
                   replay_shards=[fingerprint(f) for f in sorted(external.glob("dense_full_state_?.json"))])
    if len(archive["replay_shards"]) != 4:
        raise ValueError("Four provenance receipts are required")
    proc = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,compute_cap",
                                    "--format=csv,noheader"], text=True).strip()
    out = Path(os.environ["ROM_NEXT_RUN"])
    save_json(out / "PHASE2_BASELINE_MANIFEST.json", dict(
        phase_i_commit=PHASE_I_COMMIT, phase_ii_plan_sha256=PLAN_DIGEST,
        hardware=proc, glibc=os.confstr("CS_GNU_LIBC_VERSION"), torch=torch.__version__,
        cuda=torch.version.cuda, engine_commit=ENGINE_COMMIT,
        engine_rope_receipt=fingerprint(base / "E1-sglang-rope-build-002/jit_receipt.json"),
        target_files=target_files, target_source=str(MODEL.resolve()), draft_checkpoints=drafter,
        serving_inputs=hashes, historical_modes=modes, workload=workload, fit_archive=archive,
        contract=dict(ttft_s=TTFT_SLO, tpot_s=TPOT_SLO, temperature=0, ignore_eos=True,
                      cap_running_requests=16, decode_backend="triton", target_dtype="bfloat16",
                      goodput="SLO-qualified generated tokens per scheduled-start-to-drain second"),
        frozen_pdf=fingerprint(PHASE_I / "results/derived/E7-Q8-icml-next-paper-001/rom_spec_icml_next.pdf"),
        frozen_latex=fingerprint(PHASE_I / "results/derived/E7-Q8-icml-next-paper-001/rom_spec_icml_next_source.zip"),
        engine_scope="Verified isolated Phase I build. Best-qualified Phase II configurations evaluated separately.",
        full_target_weights_scope="Recorded upstream digests and current file sizes. Large target shards are read by the target loader.",
    ))
    print("Verified Phase I commit, archives, weights, six historical configurations and nine frozen traces", flush=True)


if __name__ == "__main__":
    main()

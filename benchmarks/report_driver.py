"""Run the predeclared paired and B=16 quality jobs in fair GPU lock grants."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.paired_rom import ROOT, file_digest, project_output, save_json


LOCK = ROOT / "runtime" / "gpu.lock"
TOTAL = {"gsm8k": 1319, "humaneval": 164}


def note(message):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


def locked_main(args):
    samples = Path(args.samples)
    log = Path(args.log)
    samples.parent.mkdir(parents=True, exist_ok=True)
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    with samples.open("a", encoding="utf-8") as telemetry, log.open("a", encoding="utf-8") as detail:
        sampler = subprocess.Popen([
            "nvidia-smi", "-i", str(args.gpu),
            "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used",
            "--format=csv,noheader,nounits", "--loop-ms=1000",
        ], stdout=telemetry, stderr=detail, text=True)
        try:
            environ = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)}
            subprocess.run(command, stdout=detail, stderr=subprocess.STDOUT, env=environ, check=True)
        finally:
            sampler.terminate()
            try:
                sampler.wait(timeout=4)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait()


def locked(plan, name, command):
    stage = project_output(plan["result_dir"])
    logs = stage / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    attempt = time.time_ns()
    before = time.perf_counter()
    note(f"waiting for GPU lock {name}")
    timeout = plan.get("lock_request_timeout")
    lock_options = ["-E", "75", "-w", str(timeout)] if timeout is not None else []
    invocation = [
        "flock", *lock_options, str(LOCK), sys.executable, "-B", "-m", "benchmarks.report_driver", "_locked",
        "--gpu", str(plan["gpu"]), "--samples", str(logs / f"{name}.gpu-{attempt}.csv"),
        "--log", str(logs / f"{name}.log"), "--", *command,
    ]
    while True:
        result = subprocess.run(invocation)
        if timeout is None or result.returncode != 75:
            result.check_returncode()
            break
        note(f"renewing a pending GPU lock request for {name}")
        time.sleep(0.5)
    note(f"released GPU lock {name} after {time.perf_counter() - before:.1f}s including wait")
    time.sleep(plan["pause_between_grants_seconds"])


def base(plan, item):
    return [
        "--model", item["model"], "--dtype", plan["target_dtype"],
        "--frozen-source-dir", plan["frozen_source_dir"],
    ]


def rom_flags(plan, item):
    return [
        "--rom", item["rom"], "--rom-dtype", plan["rom_dtype"], "--gate", str(plan["margin"]),
        "--k", str(plan["k"]), "--tree", "--adaptive",
    ]


def quality_path(plan, item):
    return project_output(Path(plan["result_dir"]) / f"quality-{item['key']}")


def status(path, arm):
    manifest = path / "manifest.json"
    config = json.loads(manifest.read_text()) if manifest.is_file() else {}
    complete = config.get("arms", {}).get(arm, {}).get("complete", False)
    counts = dict.fromkeys(TOTAL, 0)
    output = path / f"predictions.{arm}.jsonl"
    if output.exists():
        with output.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    break
                item = json.loads(line)
                counts[item["dataset"]] += len(item["rows"])
    return complete, counts


def quality_step(plan, item, arm):
    output = quality_path(plan, item)
    complete, before = status(output, arm)
    if complete:
        return True
    flags = rom_flags(plan, item) if arm == "rom" else []
    locked(plan, f"quality-{item['key']}-{arm}", [
        sys.executable, "-B", "-u", "-m", "benchmarks.downstream", "predict",
        *base(plan, item), *flags, "--arms", arm, "--output-dir", str(output),
        "--batch-size", str(plan["quality_batch_size"]), "--chunk-size", str(plan["chunk_size"]),
        "--gsm8k-budget", str(plan["gsm8k_budget"]), "--humaneval-budget", str(plan["humaneval_budget"]),
    ])
    complete, after = status(output, arm)
    if after == before and not complete:
        raise RuntimeError(f"No progress in {item['key']} {arm}")
    note(f"{item['key']} {arm} GSM8K {after['gsm8k']}/{TOTAL['gsm8k']} "
         f"HumanEval {after['humaneval']}/{TOTAL['humaneval']}")
    return complete


def score(plan, item, arms, *, output=None):
    output = quality_path(plan, item) if output is None else project_output(output)
    score_path = output / ("scores.json" if len(arms) == 2 else f"scores.{arms[0]}.json")
    if score_path.exists() and json.loads(score_path.read_text()).get("complete"):
        return
    log_path = output / f"score-{'-'.join(arms)}.log"
    scorer = ROOT / "runtime" / "score_env" / "bin" / "python"
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
    environment.pop("PYTHONPATH", None)
    with log_path.open("a", encoding="utf-8") as handle:
        subprocess.run([
            str(scorer), "-B", "-u", "-m", "benchmarks.downstream", "score",
            "--input-dir", str(output), "--output", str(score_path), "--arms", *arms,
        ], env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
    data = json.loads(score_path.read_text())
    assert data["complete"]
    for dataset, value in data["scores"].items():
        tally = ", ".join(f"{arm} {entry['passed']}/{value['examples']}"
                          for arm, entry in value["methods"].items())
        note(f"saved {item['key']} {dataset} {tally}")


def complete_artifact(path):
    return path.is_file() and json.loads(path.read_text()).get("complete") is True


def paired(plan, item, batch_size):
    destination = project_output(Path(plan["result_dir"]) / f"paired-{item['key']}-b{batch_size}.json")
    if complete_artifact(destination):
        return
    locked(plan, f"paired-{item['key']}-b{batch_size}", [
        sys.executable, "-B", "-u", "-m", "benchmarks.paired_rom",
        *base(plan, item), *rom_flags(plan, item), "--output", str(destination),
        "--batch-size", str(batch_size), "--limit-per-dataset", str(plan["timing_items_per_domain"]),
        "--max-new-tokens", str(plan["timing_budget"]), "--repeats", str(plan["timing_repeats"]),
        "--warmup", "2", "--profile-batches", "2", "--progress-every", "4",
    ])
    if not complete_artifact(destination):
        raise RuntimeError(f"Incomplete paired output {destination}")


def native(plan, item):
    destination = project_output(Path(plan["result_dir"]) / f"native-{item['key']}.json")
    if destination.is_file():
        return
    locked(plan, f"native-{item['key']}", [
        sys.executable, "-B", "-u", "-m", "benchmarks.report_native",
        *base(plan, item), "--output", str(destination), "--max-new-tokens", "512",
    ])
    value = json.loads(destination.read_text())
    note(f"{item['key']} native control {value['exact_sequences']}/{value['examples']} exact "
         f"with {value['native_eos_cases']} native EOS examples")


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    stage = project_output(plan["result_dir"])
    stage.mkdir(parents=True, exist_ok=True)
    for file, expected in plan["source_sha256"].items():
        assert file_digest(Path(plan["frozen_source_dir"]) / file) == expected
    for item in plan["models"]:
        assert file_digest(item["rom"]) == item["rom_sha256"]
    with (stage / ".driver.lock").open("a+b") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models = plan["models"]
        quality = [item for item in models if item["quality"]]
        for item in quality:
            quality_step(plan, item, "target")
        for item in quality:
            native(plan, item)
        for item in models:
            for batch in (1, 4):
                paired(plan, item, batch)
        for item in quality:
            while not quality_step(plan, item, "target"):
                pass
            score(plan, item, ["target"])
            while not quality_step(plan, item, "rom"):
                pass
            score(plan, item, ["target", "rom"])
        save_json(stage / "complete.json", {"complete": True, "plan_sha256": file_digest(plan_path)})
        note("Completed all predeclared paired and downstream jobs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    declared = sub.add_parser("run")
    declared.add_argument("--plan", type=Path, required=True)
    child = sub.add_parser("_locked")
    child.add_argument("--gpu", type=int, required=True)
    child.add_argument("--samples", type=Path, required=True)
    child.add_argument("--log", type=Path, required=True)
    child.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.plan)
    else:
        locked_main(args)


if __name__ == "__main__":
    main()

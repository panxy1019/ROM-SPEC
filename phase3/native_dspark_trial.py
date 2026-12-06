"""Upstream-only v0.5.16 DSpark compatibility and measured SPS alternatives.

These are cross-version diagnostics, not members of the v0.5.12 comparison.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import save_json
from phase2.long_horizon_service import measure
from phase2.natural_service import monitor_memory
from phase3.serving_horizon import panel

TARGET = "/data/panxy/deim-anderson-20261202/models/Qwen3-8B"
DRAFT = Path("checkpoints/dspark_qwen3_8b_block7")
ARRIVALS = Path("results/raw/P3-R3-holdout-002/phase3_natural_arrivals.json")


def launcher(module):
    bootstrap = "import sys, pyarrow, runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__')"
    run = 'source reproduce/phase3-native-dspark-env.sh && exec "$python" -c "$1" "$2" "${@:3}"'
    return ["bash", "-c", run, "phase3-upstream-dspark", bootstrap, module]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("static", "compact"))
    p.add_argument("--sps", type=Path)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--workload", default=ARRIVALS, type=Path)
    args = p.parse_args()
    if args.mode == "compact" and args.calibrate and not args.sps:
        p.error("The static SPS seed table is needed to activate budget exploration in compact mode")

    out = Path(os.environ["ROM_NEXT_RUN"])
    port = engine.port_number()
    command = launcher("sglang.launch_server") + [
        "--model-path", TARGET, "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--context-length", "2048", "--mem-fraction-static", "0.60",
        "--max-running-requests", "16", "--attention-backend", "fa3", "--sampling-backend", "pytorch",
        "--disable-radix-cache", "--skip-server-warmup", "--decode-log-interval", "20",
        "--cuda-graph-max-bs", "16", "--cuda-graph-bs", "1", "2", "4", "8", "16",
        "--speculative-algorithm", "DSPARK", "--speculative-draft-model-path", str(DRAFT.resolve()),
        "--speculative-dspark-block-size", "7", "--speculative-draft-attention-backend", "triton",
    ]
    if args.sps:
        command += ["--speculative-dspark-sps-table-path", str(args.sps.resolve(strict=True))]
    child = os.environ.copy()
    child.update(SGLANG_RAGGED_VERIFY_MODE=args.mode, SGLANG_PREP_IN_CUDA_GRAPH="1")
    if args.calibrate:
        child.update(SGLANG_DSPARK_ENABLE_SPS_RECORD="1", SGLANG_SIMULATE_ACC_LEN="1.0")
    else:
        child.pop("SGLANG_DSPARK_ENABLE_SPS_RECORD", None)
        child.pop("SGLANG_SIMULATE_ACC_LEN", None)
    protocol = dict(command=command, mode=args.mode, calibrate=args.calibrate,
                    sps_path=str(args.sps) if args.sps else None,
                    comparability="Diagnostic only. Upstream SGLang v0.5.16 and FA3, not the main v0.5.12 Triton engine.")
    save_json(out / "upstream_protocol.json", protocol)
    with (out / "server.log").open("x") as handle:
        server = subprocess.Popen(command, env=child, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            protocol["ready_s"] = engine.wait_ready(server, port, 440)
            if args.calibrate:
                profile_cmd = launcher("sglang.benchmark.dspark_sps_profiler") + [
                    "all", "--base-url", f"http://127.0.0.1:{port}", "--batch-size", "1", "4", "8", "16",
                    "--input-len", "512", "--temperature", "0", "--no-plot", "--min-steady-steps", "60",
                    "--min-steady-seconds", "1.0", "--round-timeout", "45", "--out", str(out / "sps.json"),
                ]
                if args.mode == "compact":
                    profile_cmd += ["--fracs", "0.25", "0.50", "0.75", "1.0"]
                subprocess.run(profile_cmd, env=child, timeout=480, check=True)
                if not (out / "sps.json").is_file():
                    raise ValueError("The official SPS profiler produced no fitted cost table")
            else:
                prompts = json.loads(args.workload.read_text())["selection"][:16]
                results = []
                for b in (1, 4, 16):
                    warm = next(panel(prompts, 0, b, b, 12, 0))
                    for req in warm:
                        req["id"] = "p3-native-warm-" + req["id"]
                    measure(port, warm)
                    for group, requests in enumerate(panel(prompts, 0, 16, b, 128, 0)):
                        with monitor_memory() as samples:
                            measured = measure(port, requests)
                        results.append(dict(width=b, group=group,
                                            peak_nvml_bytes=max((item[1] for item in samples), default=None),
                                            **measured))
                        save_json(out / "upstream_serving_progress.json", results)
                save_json(out / "upstream_serving.json", dict(protocol=protocol, results=results))
        finally:
            engine.stop_server(server)


if __name__ == "__main__":
    main()

"""Prepare and collect the historical full GSM8K and HumanEval protocol via SGLang."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from importlib.metadata import version
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from benchmarks import downstream as official
from benchmarks import next_sglang_smoke as engine
from benchmarks.next_v0_quality_pair import ARCHIVE
from benchmarks.paired_rom import ROOT, chat_ids, decode_text, file_digest, pad_id_for, save_json, sha256, stop_ids
from phase2.baseline_manifest import ENGINE_COMMIT
from phase2.natural_service import deployment

RAW = ROOT / "results" / "raw"
PROJECT = ROOT.parents[1]
WASI = PROJECT / "runtime" / "score_env" / "bin" / "python"
WASI_CACHE = PROJECT / "runtime" / "cache" / "eryx"
ENGINE = ROOT / "assets" / "serving" / "sglang-v0.5.12" / "source"
BUDGET = 1024
BATCH_SIZE = 16
BATCH_TIMEOUT = 240
STARTUP_TIMEOUT = 480
ARMS = ("target", "rom")
STATUSES = {"running", "planned", "waiting_for_a40"}
SHELL = ["bash", "-c", 'source reproduce/sglang-env.sh; exec "$python" -m sglang.launch_server "$@"', "local_sglang"]
SCHEDULER_FILES = (
    "python/sglang/srt/managers/tokenizer_manager.py",
    "python/sglang/srt/managers/tp_worker.py",
    "python/sglang/srt/managers/scheduler.py",
    "python/sglang/srt/managers/schedule_batch.py",
    "python/sglang/srt/speculative/spec_info.py",
)


def output_directory(value):
    env = os.environ.get("ROM_NEXT_RUN")
    if value is None and env is None:
        raise ValueError("Use a registered run or supply a fresh --out for CPU preflight")
    if value is not None and env and value.resolve() != Path(env).resolve():
        raise ValueError("An explicit output must match ROM_NEXT_RUN")
    path = Path(env).resolve() if env else value.resolve()
    if not path.is_relative_to(RAW) or path == RAW:
        raise ValueError("Write only under the Phase II raw result tree")
    if env is None:
        path.mkdir(parents=True)
    return path


def runtime_env(mode):
    original = engine.serving_env(mode)
    drop = ("ROM_PHASE2_", "ROM_NEXT_LIFECYCLE", "ROM_NEXT_SERVING_PROFILE", "ROM_NEXT_SERVING_TRACE",
            "SGLANG_ENABLE_SPEC_V2")
    return {key: value for key, value in original.items() if not key.startswith(drop)}


def value(argv, flag, default=None):
    if argv.count(flag) > 1:
        raise ValueError(f"Duplicate option {flag} in the selected deployment")
    return argv[argv.index(flag) + 1] if flag in argv else default


def context_reserve(argv):
    # The pinned worker reserves two scheduler positions. EAGLE can reserve more in the tokenizer.
    kind = value(argv, "--speculative-algorithm")
    if kind in {"EAGLE", "EAGLE3", "FROZEN_KV_MTP"}:
        topk = int(value(argv, "--speculative-eagle-topk"))
        steps = int(value(argv, "--speculative-num-steps"))
        cap = int(value(argv, "--speculative-num-draft-tokens"))
        return max(2, topk * steps, cap)
    return 2


def resolve_deployment(reference, out):
    if not re.fullmatch(r"P2-[A-Za-z0-9_-]+", reference):
        raise ValueError("Expected a registered Phase II serving run ID")
    argv, env, receipt = deployment(reference, 0, out, base_environment=runtime_env)
    if argv[:len(SHELL)] != SHELL or value(argv, "--host") != "127.0.0.1":
        raise ValueError("Quality generation requires the pinned loopback SGLang launcher")
    if value(argv, "--dtype") != "bfloat16" or "--allow-auto-truncate" in argv:
        raise ValueError("Preserve target BF16 and reject input truncation")
    model = Path(value(argv, "--model-path"))
    if model.resolve() != engine.MODEL.resolve():
        raise ValueError("The serving deployment has a different target")
    directory = RAW / reference
    variant = directory / "variant_protocol.json"
    receipt.update(
        original_context=int(value(argv, "--context-length")),
        required_context_reserve=context_reserve(argv),
        variant_protocol_sha256=file_digest(variant) if variant.is_file() else None,
        engine_launch_sha256=file_digest(ROOT / "reproduce" / "sglang-env.sh"),
        gpu_clocks={name: flag_snapshot(directory / name) for name in ("gpu_before.csv", "gpu_after.csv")},
        execution_switches={
            key: value for key, value in sorted(env.items())
            if key in ("ROM_NEXT_LOAD_SERVING_PLUGIN", "SGLANG_ENABLE_SPEC_V2")
            or (key.startswith("ROM_PHASE2_") and key != "ROM_PHASE2_CAPTURE_LOG")
        },
    )
    return argv, env, receipt


def flag_snapshot(path):
    with path.open() as handle:
        values, = csv.DictReader(handle, skipinitialspace=True)
    return dict(record=values, sha256=file_digest(path))


def historical_telemetry():
    fields = ("timestamp", "gpu_index", "gpu_util_percent", "memory_util_percent", "memory_used_mib")
    files = sorted((ARCHIVE / "logs").glob("*.csv"))
    samples = []
    for path in files:
        with path.open() as handle:
            samples.extend(csv.DictReader(handle, fieldnames=fields, skipinitialspace=True))
    busy = [r for r in samples if int(r["gpu_util_percent"]) > 0]
    if not busy:
        raise ValueError("The archived ROM accelerator utilization file is unavailable")
    return dict(
        scope="Historical ROM generation, one-second telemetry. Clock fields were not recorded.",
        files={p.name: file_digest(p) for p in files}, samples=len(samples), busy_samples=len(busy),
        timestamp_first=min(r["timestamp"] for r in samples), timestamp_last=max(r["timestamp"] for r in samples),
        busy_gpu_utilization_median=median(int(r["gpu_util_percent"]) for r in busy),
        maximum_device_memory_used_mib=max(int(r["memory_used_mib"]) for r in samples),
        telemetry_schema_source_sha256=file_digest(ROOT / "benchmarks" / "report_driver.py"),
    )


def frozen_task_plan():
    from transformers import AutoTokenizer, __version__ as transformers_version

    legacy_manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    legacy_scores = json.loads((ARCHIVE / "scores.json").read_text())
    legacy = legacy_manifest["protocol"]
    if not legacy_manifest["complete"] or not legacy_scores["complete"]:
        raise ValueError("Historical protocol and scores receipts must be complete")
    if (legacy["version"], legacy["batch_size"], legacy["limit_per_dataset"], legacy["budgets"]) != (
        official.PROTOCOL, BATCH_SIZE, None, dict.fromkeys(official.DATASETS, BUDGET),
    ):
        raise ValueError("The historical full-cohort or decode budget changed")
    if legacy["thinking"] or not legacy["greedy"] or legacy["dtype"] != "bfloat16":
        raise ValueError("The historical Qwen text protocol changed")
    if official.protocol_digest(legacy) != legacy_scores["protocol_sha256"]:
        raise ValueError("Historical source protocol no longer matches its score receipt")
    if official.model_files(engine.MODEL) != legacy["model_config_sha256"]:
        raise ValueError("The selected target configuration or tokenizer hashes changed")
    tokenizer = AutoTokenizer.from_pretrained(engine.MODEL, local_files_only=True)
    generation_config = json.loads((engine.MODEL / "generation_config.json").read_text())
    eos = stop_ids(SimpleNamespace(generation_config=SimpleNamespace(**generation_config)), tokenizer)
    template = sha256(json.dumps(tokenizer.chat_template, sort_keys=True, ensure_ascii=False).encode())
    if (template, eos, pad_id_for(tokenizer, eos)) != (
        legacy["chat_template_sha256"], legacy["eos_ids"], legacy["pad_id"],
    ):
        raise ValueError("Qwen's no-thinking chat, EOS or padding differs from the historical protocol")

    plan = {}
    for name in official.DATASETS:
        expected = legacy["sources"][name]
        if sha256(official.INSTRUCTIONS[name].encode()) != legacy["instruction_sha256"][name]:
            raise ValueError(f"The historical instruction changed for {name}")
        tasks = official.prompts_only(name, None)
        if len(tasks) != expected["selected"] or expected["total"] != len(tasks):
            raise ValueError(f"The historical cohort is missing official {name} IDs")
        plan[name] = []
        for identifier, prompt in tasks:
            ids = chat_ids(tokenizer, [{"role": "user", "content": prompt}])
            plan[name].append(dict(
                id=identifier, prompt_sha256=sha256(prompt.encode()),
                prompt_token_count=len(ids), prompt_ids_sha256=prompt_digest(ids), input_ids=ids,
            ))

    history = {}
    for arm in ARMS:
        source = ARCHIVE / f"predictions.{arm}.jsonl"
        digest = file_digest(source)
        if digest != legacy_scores["predictions_sha256"][arm]:
            raise ValueError(f"The sealed historical {arm} predictions changed")
        rows = {dataset: [] for dataset in official.DATASETS}
        times = Counter()
        with source.open() as handle:
            for line in handle:
                batch = json.loads(line)
                name = batch["dataset"]
                times[name] += batch["work"]["wall_seconds"]
                rows[name].extend(batch["rows"])
        totals = {}
        for name in official.DATASETS:
            lengths, stops = [], Counter()
            for original, local in zip(rows[name], plan[name], strict=True):
                if {key: val for key, val in original.items() if key != "predictions"} != prompt_identity(local):
                    raise ValueError(f"Prompt ID or token hash differs from history at {local['id']}")
                item = original["predictions"][arm]
                n = item["generated_tokens"]
                if n != len(item["token_ids"]):
                    raise ValueError("Historical length accounting differs from its tokens")
                lengths.append(n)
                stops[item["stop"]] += 1
            totals[name] = dict(
                requests=len(lengths), emitted_tokens=sum(lengths), largest_generation=max(lengths),
                stops=dict(stops), observed_batch_wall_seconds=times[name],
            )
        history[arm] = dict(datasets=totals, predictions_sha256=digest)

    protocol = dict(legacy, torch_version=version("torch"), transformers_version=transformers_version,
                    attention_backend="recorded per selected SGLang deployment",
                    generation_engine="pinned SGLang native target verification")
    return protocol, plan, history


def prompt_digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode())


def prompt_identity(row):
    return {key: val for key, val in row.items() if key != "input_ids"}


def plan_digest(plan):
    return official.protocol_digest(plan)


def batches(plan):
    return list(official.expected_batches(
        {dataset: [(row["id"], row) for row in rows] for dataset, rows in plan.items()}, BATCH_SIZE,
    ))


@contextmanager
def wasi_environment():
    # Copy the pre-existing verified WASI runtime so its historical cache is read only.
    with TemporaryDirectory(prefix="official-quality-wasi-", dir="/tmp") as directory:
        shutil.copytree(WASI_CACHE, Path(directory) / "eryx")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                   XDG_CACHE_HOME=directory, PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        yield env


def prove_wasi():
    expression = (
        "from benchmarks.downstream import HumanEvalScorer, source_rows; "
        "task = source_rows('humaneval')[0]; s = HumanEvalScorer(); "
        "print(s.version, s.evaluate(task, task['prompt'] + task['canonical_solution']))"
    )
    with wasi_environment() as env:
        result = subprocess.run([str(WASI), "-B", "-c", expression], cwd=ROOT, env=env,
                                check=True, capture_output=True, text=True, timeout=45)
    if result.stdout.strip() != f"{official.SANDBOX_VERSION} passed":
        raise ValueError("The pinned WASI scorer did not pass the official canonical solution")
    compiled, = sorted(WASI_CACHE.glob(f"runtime-python-{official.SANDBOX_VERSION}-*.cwasm"))
    return dict(
        interpreter=str(WASI), scorer_sha256=file_digest(official.__file__),
        runtime_cache=str(compiled), wasm_image_sha256=file_digest(compiled),
        backend="PyEryx Wasmtime WASI", version=official.SANDBOX_VERSION,
        no_network=True, no_host_path_grants=True, no_host_callbacks=True, canonical_witness="HumanEval/0",
    )


def preflight(args, out):
    if args.control == args.candidate:
        raise ValueError("Select distinct completed serving runs for candidate and control")
    protocol, plan, history = frozen_task_plan()
    deployments = {}
    for arm, reference in zip(ARMS, (args.control, args.candidate), strict=True):
        _, _, found = resolve_deployment(reference, out)
        deployments[arm] = found
    maximum = max(r["prompt_token_count"] for rows in plan.values() for r in rows)
    context = maximum + BUDGET + max(r["required_context_reserve"] for r in deployments.values())
    if context > json.loads((engine.MODEL / "config.json").read_text())["max_position_embeddings"]:
        raise ValueError("The common quality context exceeds the target context")
    for arm, r in deployments.items():
        if context < r["original_context"]:
            raise ValueError(f"The quality context would lower the original {arm} context")
    frozen_engine = RAW / "P2-R0-manifest-001" / "PHASE2_BASELINE_MANIFEST.json"
    if json.loads(frozen_engine.read_text())["engine_commit"] != ENGINE_COMMIT:
        raise ValueError("The original Phase II engine pin changed")
    save_json(out / "requests.json", plan)
    n_tokens = sum(t["emitted_tokens"] for r in history.values() for t in r["datasets"].values())
    save_json(out / "quality_preflight.json", dict(
        protocol=protocol, protocol_sha256=official.protocol_digest(protocol),
        deployments=deployments, model_context_tokens=context, largest_prompt_tokens=maximum,
        plan_sha256=plan_digest(plan), plan_file_sha256=file_digest(out / "requests.json"),
        source_hashes={name: file_digest(ENGINE / name) for name in SCHEDULER_FILES},
        runtime_sources=dict(sglang_release="0.5.12", sglang_commit=ENGINE_COMMIT,
                             phase2_baseline_sha256=file_digest(frozen_engine),
                             config_source_sha256=file_digest(engine.MODEL / ".source-manifest.json"),
                             quality_transport_sha256=file_digest(__file__)),
        historical_rom_telemetry=historical_telemetry(),
        scorer=prove_wasi(), historical_predictions=history,
        historical_score_sha256=file_digest(ARCHIVE / "scores.json"),
        historical_manifest_sha256=file_digest(ARCHIVE / "manifest.json"),
        planning_only_gpu_seconds={str(rate): n_tokens / rate for rate in (150, 200, 300)},
        request_groups=len(batches(plan)), examples={dataset: len(rows) for dataset, rows in plan.items()},
        scope="Full paired historical regression over official IDs, outside serving throughput and independent quality certification",
    ))
    print(f"Verified {sum(map(len, plan.values()))} exact official prompts; common context {context}; WASI witness passed", flush=True)


def read_preflight(directory):
    root = directory.resolve()
    receipt = json.loads((root / "quality_preflight.json").read_text())
    path = root / "requests.json"
    plan = json.loads(path.read_text())
    if file_digest(path) != receipt["plan_file_sha256"] or plan_digest(plan) != receipt["plan_sha256"]:
        raise ValueError("The verified request plan has changed")
    if official.protocol_digest(receipt["protocol"]) != receipt["protocol_sha256"]:
        raise ValueError("The scoring protocol changed")
    if (file_digest(__file__) != receipt["runtime_sources"]["quality_transport_sha256"]
            or version("torch") != receipt["protocol"]["torch_version"]
            or version("transformers") != receipt["protocol"]["transformers_version"]):
        raise ValueError("The verified quality transport or client environment changed")
    if file_digest(official.__file__) != receipt["scorer"]["scorer_sha256"]:
        raise ValueError("The verified downstream scorer source changed")
    if file_digest(receipt["scorer"]["runtime_cache"]) != receipt["scorer"]["wasm_image_sha256"]:
        raise ValueError("The verified WASI runtime image changed")
    if any(file_digest(ENGINE / name) != digest for name, digest in receipt["source_hashes"].items()):
        raise ValueError("The pinned engine's acceptance or length guards changed")
    return receipt, plan, file_digest(root / "quality_preflight.json")


def http_json(port, method, path, body=None, timeout=BATCH_TIMEOUT):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path, body=None if body is None else json.dumps(body),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        packet = response.read()
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}: {packet[:250]!r}")
        return json.loads(packet)
    finally:
        connection.close()


def sampling(eos):
    return dict(temperature=0, max_new_tokens=BUDGET, ignore_eos=False, stop_token_ids=eos, no_stop_trim=True)


def parse_prediction(row, request, tokenizer, eos):
    fields = row["meta_info"]
    output = row["output_ids"]
    length = len(output)
    expected = request["prompt_token_count"]
    if fields["prompt_tokens"] != expected or fields["completion_tokens"] != length:
        raise ValueError(f"Engine changed prompt or completion token accounting for {request['id']}")
    if not 1 <= length <= BUDGET or any(token in eos for token in output[:-1]):
        raise ValueError(f"Engine generated past the requested cap or first EOS for {request['id']}")
    kind = fields["finish_reason"]
    at_eos = output[-1] in eos
    natural = kind == {"type": "stop", "matched": output[-1]} and at_eos
    length_bound = kind == {"type": "length", "length": BUDGET} and length == BUDGET
    if not natural and not length_bound:
        raise ValueError(f"Engine returned an unexpected finish reason for {request['id']}: {kind}")
    return dict(text=decode_text(tokenizer, output, eos), token_ids=output, generated_tokens=length,
                stop="eos" if at_eos else "budget", engine_finish_reason=kind)


def collect_batch(port, arm, dataset, start, group, tokenizer, eos):
    items = [row for _, row in group]
    rids = [f"p2-quality-{arm}-{r['id']}" for r in items]
    payload = dict(input_ids=[r["input_ids"] for r in items], rid=rids, stream=False,
                   sampling_params=[sampling(eos) for _ in items])
    begin = perf_counter()
    responses = http_json(port, "POST", "/generate", payload)
    if not isinstance(responses, list) or len(responses) != len(rids):
        raise ValueError("SGLang did not complete the configured batch")
    index = {r["meta_info"]["id"]: r for r in responses}
    if set(index) != set(rids):
        raise ValueError("SGLang returned different request IDs than the canonical plan")
    rows = []
    for rid, task in zip(rids, items, strict=True):
        result = index[rid]
        predictions = parse_prediction(result, task, tokenizer, eos)
        rows.append({**prompt_identity(task), "predictions": {arm: predictions}})
    work = dict(wall_seconds=perf_counter() - begin,
                emitted_tokens=sum(r["predictions"][arm]["generated_tokens"] for r in rows))
    return dict(dataset=dataset, start=start, rows=rows, work=work)


def server_capacity(info, expected_context, maximum_prompt, argv):
    if int(info["context_length"]) != expected_context or info["allow_auto_truncate"]:
        raise ValueError("SGLang did not honor the common context without auto-truncation")
    if (Path(info["model_path"]).resolve() != engine.MODEL.resolve()
            or info["dtype"] != "bfloat16" or int(info["max_running_requests"]) != BATCH_SIZE):
        raise ValueError("The running SGLang target, dtype or active-batch limit drifted")
    # The pinned worker reports max_req_input_len = max_req_len - 5.
    page = int(info.get("page_size") or 1)
    padded = -(-maximum_prompt // page) * page
    if (int(info["max_req_input_len"]) + 5 - maximum_prompt - 1 < BUDGET
            or int(info["max_total_num_tokens"]) < padded + BUDGET + page + 1):
        raise ValueError("The live SGLang capacity would shorten the frozen decode budget")
    if info["disable_cuda_graph"] != ("--disable-cuda-graph" in argv):
        raise ValueError("SGLang graph settings differ from the selected deployment")
    if str(info.get("speculative_algorithm") or "") != value(argv, "--speculative-algorithm", ""):
        raise ValueError("SGLang initialized a different speculative worker")
    if (info["attention_backend"] != value(argv, "--attention-backend")
            or info["sampling_backend"] != value(argv, "--sampling-backend")
            or float(info["mem_fraction_static"]) != float(value(argv, "--mem-fraction-static"))
            or info["disable_overlap_schedule"] != ("--disable-overlap-schedule" in argv)):
        raise ValueError("SGLang attention, sampling, memory or overlap settings differ from the selected run")
    fields = ("version", "context_length", "max_running_requests", "max_req_input_len",
              "max_total_num_tokens", "page_size", "attention_backend", "sampling_backend", "dtype",
              "disable_cuda_graph", "disable_overlap_schedule", "speculative_algorithm", "mem_fraction_static")
    return {key: info.get(key) for key in fields}


def load_partial(source, destination, plan, arm, preflight_hash):
    if source is None:
        return []
    if (source / "status").read_text().strip() in STATUSES:
        raise ValueError("A partial prediction source must have finished its previous run")
    previous = json.loads((source / "manifest.json").read_text())
    if previous["quality_preflight_sha256"] != preflight_hash or list(previous["arms"]) != [arm]:
        raise ValueError("Resume requires the exact prior arm and request/engine receipt")
    old = source / destination.name
    if previous["complete"]:
        official.checked_arm(source, arm, previous["arms"][arm])
    if old.exists():
        shutil.copyfile(old, destination)
    done = official.read_predictions(destination, plan, allow_unfinished=True)
    for existing, (_, _, group) in zip(done, plan):
        for row, (_, wanted) in zip(existing["rows"], group, strict=True):
            if {key: val for key, val in row.items() if key != "predictions"} != prompt_identity(wanted):
                raise ValueError("A copied partial prediction lost its prompt identity")
            if set(row["predictions"]) != {arm}:
                raise ValueError("A copied partial row has a different arm")
    return done


def generate(args, out):
    from transformers import AutoTokenizer

    check, plan, check_hash = read_preflight(args.preflight)
    alias = args.arm
    requested = check["deployments"][alias]
    argv, env, receipt = resolve_deployment(requested["source"], out)
    if receipt != requested:
        raise ValueError("The selected deployment source changed after preflight")
    port = engine.port_number()
    argv[argv.index("--port") + 1] = str(port)
    context = check["model_context_tokens"]
    argv[argv.index("--context-length") + 1] = str(context)
    tokenizer = AutoTokenizer.from_pretrained(engine.MODEL, local_files_only=True)
    if official.model_files(engine.MODEL) != check["protocol"]["model_config_sha256"]:
        raise ValueError("The verified tokenizer weights or target configs changed")
    eos = check["protocol"]["eos_ids"]
    plan = batches(plan)
    state = dict(
        complete=False, quality_preflight_sha256=check_hash, protocol=check["protocol"],
        protocol_sha256=check["protocol_sha256"], arms={alias: dict(complete=False, settings=requested)},
    )
    predictions = out / f"predictions.{alias}.jsonl"
    done = load_partial(args.resume, predictions, plan, alias, check_hash)
    save_json(out / "manifest.json", state)
    save_json(out / "quality_launch.json", dict(
        argv=argv, source=requested, resume_batches=len(done), request_hash=check["plan_sha256"],
        resume_from=None if args.resume is None else str(args.resume.resolve()), cpu_wasi=check["scorer"],
    ))
    log = out / "server.log"
    begin = perf_counter()
    if len(done) < len(plan):
        with log.open("w") as server_out:
            child = subprocess.Popen(argv, env=env, stdout=server_out, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                ready = engine.wait_ready(child, port, STARTUP_TIMEOUT)
                info = server_capacity(http_json(port, "GET", "/server_info", timeout=15),
                                       context, check["largest_prompt_tokens"], argv)
                save_json(out / "server_info.json", dict(ready_seconds=ready, configured=info))
                with predictions.open("a", encoding="utf-8") as stream:
                    for i, (name, start, group) in enumerate(plan[len(done):], len(done)):
                        try:
                            result = collect_batch(port, alias, name, start, group, tokenizer, eos)
                        except Exception as error:
                            save_json(out / "failed_request_batch.json", dict(
                                batch=i, dataset=name, ordinal=start, ids=[k for k, _ in group],
                                type=type(error).__name__, detail=str(error),
                            ))
                            raise
                        stream.write(json.dumps(result, ensure_ascii=True, allow_nan=False) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                        if (i + 1) % 5 == 0 or i + 1 == len(plan):
                            print(f"{alias} {i + 1}/{len(plan)} completed quality batches", flush=True)
            finally:
                engine.stop_server(child)
    records = official.read_predictions(predictions, plan)
    if len(records) != len(plan):
        raise ValueError("The generated predictions are incomplete")
    hits = re.findall(r"Decode batch,.*?cuda graph: (True|False)", log.read_text(errors="replace")) if log.exists() else []
    if log.exists() and requested["graph"] and "True" not in hits:
        raise ValueError("The server did not log a target graph replay for the selected graph deployment")
    events = out / "drafter_graph.jsonl"
    expected_draft_graph = requested["execution_switches"].get("ROM_PHASE2_DRAFT_GRAPH") == "1"
    if log.exists() and expected_draft_graph and not (
        events.exists() and any(json.loads(line).get("event") == "first_replay" for line in events.read_text().splitlines())
    ):
        raise ValueError("The selected draft graph did not record a first replay")
    state["arms"][alias].update(complete=True, predictions_sha256=file_digest(predictions))
    state["complete"] = True
    save_json(out / "manifest.json", state)
    save_json(out / "quality_generation_receipt.json", dict(
        arm=alias, started_from_batches=len(done), completed_batches=len(records),
        completed_examples=sum(len(r["rows"]) for r in records),
        emitted_tokens=sum(r["work"]["emitted_tokens"] for r in records),
        wall_seconds=perf_counter() - begin, manifest_sha256=file_digest(out / "manifest.json"),
        predictions_sha256=file_digest(predictions), server_sha256=file_digest(log) if log.is_file() else None,
        graph_decode_samples={"replayed": hits.count("True"), "eager": hits.count("False")},
        drafter_graph_sha256=file_digest(events) if events.is_file() else None,
        source_preflight_sha256=check_hash, disposition="historical regression prediction, greedy natural EOS",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("preflight", help="Verify all prompts, both deployments and the WASI witness on CPU")
    prepare.add_argument("--control", required=True)
    prepare.add_argument("--candidate", required=True)
    prepare.add_argument("--out", type=Path)
    emit = commands.add_parser("generate", help="Produce one full registered prediction arm on the selected deployment")
    emit.add_argument("--preflight", type=Path, required=True)
    emit.add_argument("--arm", choices=ARMS, required=True)
    emit.add_argument("--resume", type=Path, help="Copy completed batches from an inactive prior run")
    emit.set_defaults(out=None)
    args = parser.parse_args()
    out = output_directory(args.out)
    if args.stage == "generate":
        if "ROM_NEXT_RUN" not in os.environ or (out / "status").read_text().strip() != "running":
            parser.error("Generation requires a registered active GPU run")
        generate(args, out)
    else:
        preflight(args, out)


if __name__ == "__main__":
    main()

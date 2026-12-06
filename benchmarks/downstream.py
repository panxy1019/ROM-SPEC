"""Frozen downstream prediction and separate CPU scoring for GSM8K and HumanEval."""

import argparse
import gzip
import inspect
import json
import os
import random
import re
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from benchmarks.report_format import provenance as format_provenance, secondary_answer

from benchmarks.paired_rom import (
    ARMS, COUNTERS, DATA, ROOT, build_shortlist, chat_ids, check_token_counts, decode_text,
    file_digest, load_model,
    load_rom, pad_id_for, padded, project_output, rom_arguments, save_json, sha256,
    stop_ids, sync, validate_rom_arguments, configure_tree, tree_arguments, validate_tree_arguments, verifier_decoder,
)


PROTOCOL = "rom-spec-downstream-v2"
DATASETS = ("gsm8k", "humaneval")
SOURCES = {
    "gsm8k": ("gsm8k_test.jsonl", 1319, "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "humaneval": ("HumanEval.jsonl.gz", 164, "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"),
}
INSTRUCTIONS = {
    "gsm8k": (
        "Solve the grade-school math problem. Show the reasoning needed to solve it. "
        "Put the final numeric answer on its own line in the form #### <number>.\n\n"
    ),
    "humaneval": (
        "Complete the Python function below. Return the complete Python source, including the "
        "function signature and necessary imports, in one Python code block. Do not include tests.\n\n"
    ),
}
MARKER = re.compile(
    r"(?m)^[ \t]*####[ \t]*\$?[ \t]*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?(?:[ \t]*/[ \t]*[+-]?\d+)?)[ \t]*\.?[ \t]*\r?$"
)
FENCE = re.compile(
    r"^[ \t]*\x60\x60\x60[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)"
    r"^[ \t]*\x60\x60\x60[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
SANDBOX_VERSION = "0.16.4"
REPLY_PREFIX = "ROM_HE_RESULT="
OUTPUT_CAP = 262144


def source_rows(dataset):
    filename, expected, digest = SOURCES[dataset]
    content = (DATA / "raw" / filename).read_bytes()
    if sha256(content) != digest:
        raise ValueError(f"Pinned source checksum failed for {filename}")
    if filename.endswith(".gz"):
        content = gzip.decompress(content)
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if len(rows) != expected:
        raise ValueError(f"{dataset} has {len(rows)} rows, expected {expected}")
    return rows


def task_id(dataset, index, raw):
    return f"gsm8k/test/{index}" if dataset == "gsm8k" else raw["task_id"]


def prompts_only(dataset, limit):
    field = "question" if dataset == "gsm8k" else "prompt"
    return [
        (task_id(dataset, index, row), INSTRUCTIONS[dataset] + row[field])
        for index, row in enumerate(source_rows(dataset)[:limit])
    ]


def protocol_digest(protocol):
    return sha256(json.dumps(protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def model_files(path):
    directory = Path(path)
    candidates = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
                  "chat_template.jinja", "model.safetensors.index.json")
    return {file: file_digest(directory / file) for file in candidates if (directory / file).is_file()}


def expected_batches(tasks, batch_size):
    for dataset, rows in tasks.items():
        for start in range(0, len(rows), batch_size):
            yield dataset, start, rows[start:start + batch_size]


def read_predictions(path, expected, allow_unfinished=False):
    if not path.exists():
        return []
    result = []
    with path.open("r+b" if allow_unfinished else "rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if allow_unfinished:
                    handle.truncate(offset)
                    break
                raise ValueError("Incomplete prediction record")
            if len(result) >= len(expected):
                raise ValueError("Unexpected additional prediction batch")
            record = json.loads(line)
            dataset, start, group = expected[len(result)]
            if record["dataset"] != dataset or record["start"] != start:
                raise ValueError("Prediction batch order does not match the pinned prompt plan")
            if [item["id"] for item in record["rows"]] != [identifier for identifier, _ in group]:
                raise ValueError("Prediction IDs do not match the pinned prompt plan")
            result.append(record)
    return result


def initiated_manifest(args, model, tokenizer, tasks, eos_ids, pad_id, torch_version, transformers_version):
    model_path = Path(args.model).absolute()
    return {
        "version": PROTOCOL,
        "model": str(model_path), "model_config_sha256": model_files(model_path),
        "dtype": args.dtype, "device_type": args.device.split(":")[0],
        "torch_version": torch_version, "transformers_version": transformers_version,
        "attention_backend": getattr(model.config, "_attn_implementation", None),
        "chat_template_sha256": sha256(
            json.dumps(tokenizer.chat_template, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ),
        "instruction_sha256": {name: sha256(INSTRUCTIONS[name].encode()) for name in tasks},
        "thinking": False, "greedy": True, "seed": args.seed,
        "eos_ids": eos_ids, "pad_id": pad_id, "batch_size": args.batch_size,
        "limit_per_dataset": args.limit_per_dataset,
        "budgets": {"gsm8k": args.gsm8k_budget, "humaneval": args.humaneval_budget},
        "sources": {
            name: {"sha256": SOURCES[name][2], "selected": len(rows), "total": SOURCES[name][1]}
            for name, rows in tasks.items()
        },
    }


def completion_records(tokenizer, tokens, stats, count, budget, eos_ids):
    lengths = stats["lengths"]
    if hasattr(lengths, "tolist"):
        lengths = lengths.tolist()
    if len(lengths) != count:
        raise ValueError("Verifier did not report one length for each prompt")
    if tuple(tokens.shape) not in {(count, budget), (count, max(lengths))}:
        raise ValueError("Verifier returned an unexpected completion shape")
    records = []
    for output, length in zip(tokens.cpu().tolist(), lengths):
        length = int(length)
        if not 1 <= length <= budget:
            raise ValueError(f"Invalid verifier length {length}")
        output = output[:length]
        eos = output[-1] in eos_ids
        if any(token in eos_ids for token in output[:-1]) or (not eos and length < budget):
            raise ValueError("Verifier length does not agree with EOS")
        records.append({
            "text": decode_text(tokenizer, output, eos_ids),
            "token_ids": output, "generated_tokens": length,
            "stop": "eos" if eos else "budget",
        })
    return records


def generate_batch(model, tokenizer, decode, rom, group, dataset, start, protocol, device, arm, settings,
                   tree_certificate=None, target_graph=None):
    import torch

    prompt_ids = [chat_ids(tokenizer, [{"role": "user", "content": prompt}]) for _, prompt in group]
    batch = padded(prompt_ids, protocol["pad_id"])
    ids, mask = (tensor.to(device) for tensor in batch)
    budget = protocol["budgets"][dataset]
    context_limit = getattr(model.config, "max_position_embeddings", None)
    if context_limit and ids.shape[1] + budget > context_limit:
        raise ValueError("Prompt and requested completion exceed the model context limit")
    gate = settings.get("gate")
    sync(device)
    started = time.perf_counter()
    with torch.inference_mode():
        fixed = settings.get("shortlist_source") == "Pinned fit-frequency token IDs"
        shortlist = build_shortlist(rom, batch, settings.get("shortlist_requested_size"), fixed)
        options = {} if target_graph is None else {"target_graph": target_graph}
        if tree_certificate is not None:
            tree_config = settings["tree_certificate"]
            options.update(tree_certificate=tree_certificate, tree_prune_ratio=tree_config["prune_ratio"],
                           tree_protected_depth=tree_config["protected_depth"],
                           tree_rank_routing=tree_config["rank_routing"])
        tokens, stats = decode(
            model, ids, mask, budget, rom=rom, k=settings["k"], tree=settings["tree"],
            gate=True if gate == "calibrated" else gate, shortlist=shortlist,
            adaptive=settings.get("adaptive", False),
            eos_token_id=protocol["eos_ids"], pad_token_id=protocol["pad_id"], **options,
        )
    sync(device)
    elapsed = time.perf_counter() - started
    records = completion_records(tokenizer, tokens, stats, len(group), budget, protocol["eos_ids"])
    check_token_counts(stats, len(group), sum(item["generated_tokens"] for item in records))
    return {
        "dataset": dataset, "start": start,
        "effective_shortlist_size": shortlist.numel() if shortlist is not None else None,
        "work": {
            "wall_seconds": elapsed, "emitted_tokens": sum(record["generated_tokens"] for record in records),
            **{key: int(stats[key]) for key in COUNTERS if key in stats},
        },
        "rows": [
            {
                "id": identifier, "prompt_sha256": sha256(prompt.encode()),
                "prompt_token_count": len(prompt_ids[index]),
                "prompt_ids_sha256": sha256(json.dumps(prompt_ids[index], separators=(",", ":")).encode()),
                "predictions": {arm: records[index]},
            }
            for index, (identifier, prompt) in enumerate(group)
        ],
    }


def select_device(device_name):
    import torch

    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    return device


def checked_arm(directory, arm, entry):
    path = directory / f"predictions.{arm}.jsonl"
    if entry["complete"] and (not path.is_file() or file_digest(path) != entry["predictions_sha256"]):
        raise ValueError(f"Sealed {arm} predictions are missing or modified")
    return path


def predict(args):
    import fcntl
    import torch
    import transformers
    decode, verifier_hash = verifier_decoder(args)

    if min(args.batch_size, args.k, args.gsm8k_budget, args.humaneval_budget) < 1:
        raise ValueError("Batch size, block size and both decode budgets must be positive")
    if args.limit_per_dataset is not None and args.limit_per_dataset < 1:
        raise ValueError("A supplied dataset limit must be positive")
    output = project_output(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected = args.arms or (ARMS if args.rom else ("target",))
    arms = [arm for arm in ARMS if arm in selected]
    if "rom" in arms and not args.rom:
        raise ValueError("The ROM arm requires --rom")
    graph_mode = getattr(args, "target_graph", None)
    if graph_mode is not None and (
        "rom" not in arms or args.device.startswith("cpu") or args.frozen_source_dir is not None
        or not args.target_graph_capacity or not args.target_graph_widths
    ):
        raise ValueError("Captured downstream verification requires a live CUDA ROM arm, capacity and query widths")
    if args.chunk_size is not None and args.chunk_size < args.batch_size:
        raise ValueError("--chunk-size must fit one configured batch")
    written = 0
    with (output / ".prediction.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = {name: prompts_only(name, args.limit_per_dataset)
                 for name in DATASETS if name in args.datasets}
        plan = list(expected_batches(tasks, args.batch_size))
        torch.manual_seed(args.seed)
        device = select_device(args.device)
        model, tokenizer = load_model(args.model, args.dtype, device, args.attn_implementation)
        eos_ids = stop_ids(model, tokenizer)
        if not eos_ids:
            raise ValueError("Checkpoint has no EOS token IDs")
        pad_id = pad_id_for(tokenizer, eos_ids)
        protocol = initiated_manifest(args, model, tokenizer, tasks, eos_ids,
                                     pad_id, torch.__version__, transformers.__version__)

        manifest_path = output / "manifest.json"
        digest = protocol_digest(protocol)
        manifest = {"complete": False, "protocol": protocol, "protocol_sha256": digest, "arms": {}}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["protocol"] != protocol or manifest.get("protocol_sha256", digest) != digest:
                raise ValueError("Existing output has a different frozen prediction protocol")
            manifest["protocol_sha256"] = digest
        elif list(output.glob("predictions*.jsonl")):
            raise ValueError("Prediction output is missing its manifest")
        for arm, item in manifest["arms"].items():
            checked_arm(output, arm, item)

        for arm in arms:
            rom = certificate = None
            settings = {"kind": "target", "k": 1, "tree": False, "verifier_sha256": verifier_hash}
            if arm == "rom":
                rom, meta = load_rom(args, device)
                if args.tree_certificate is not None:
                    torch.set_float32_matmul_precision("highest")
                certificate = configure_tree(rom, meta, args, device)
                settings = {"kind": "rom", **meta, "verifier_sha256": verifier_hash}
                if graph_mode is not None:
                    if rom.requires_middle or not args.tree or not args.compile_drafter:
                        raise ValueError("Captured downstream verification requires a compiled final-state ROM tree")
                    settings["target_graph"] = {
                        "mode": graph_mode, "capacity": args.target_graph_capacity,
                        "widths": list(sorted(set(args.target_graph_widths))),
                        "source_sha256": file_digest(ROOT / "src/target_graph.py"),
                    }
            existing = manifest["arms"].get(arm)
            if existing:
                if existing["settings"] != settings:
                    raise ValueError(f"Existing {arm} arm has a different decoder configuration")
                if existing["complete"]:
                    print(f"{arm} already complete", flush=True)
                    continue
            else:
                if (output / f"predictions.{arm}.jsonl").exists():
                    raise ValueError(f"Unexpected existing prediction file for {arm}")
                manifest["arms"][arm] = {"complete": False, "settings": settings}

            path = checked_arm(output, arm, manifest["arms"][arm])
            manifest["complete"] = False
            save_json(manifest_path, manifest)
            done = read_predictions(path, plan, allow_unfinished=True)
            graphs = {}
            with path.open("a", encoding="utf-8") as handle:
                for index in range(len(done), len(plan)):
                    dataset, start, group = plan[index]
                    if args.chunk_size is not None and written + len(group) > args.chunk_size:
                        print(f"{arm} checkpoint after {index}/{len(plan)} batches", flush=True)
                        return
                    if "target_graph" in settings and len(group) not in graphs:
                        from src.target_graph import TargetGraphArena

                        options = {}
                        if args.stacked_kv:
                            from src.stacked_cache import LayerStackCache
                            options["cache_type"] = LayerStackCache
                        graph = settings["target_graph"]
                        graphs[len(group)] = TargetGraphArena(model, len(group), graph["capacity"], graph["widths"], **options)
                    result = generate_batch(
                        model, tokenizer, decode, rom, group, dataset, start, protocol, device, arm, settings,
                        certificate, graphs.get(len(group)),
                    )
                    handle.write(json.dumps(result, ensure_ascii=True, allow_nan=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    written += len(group)
                    if (index + 1) % 10 == 0 or index + 1 == len(plan):
                        print(f"{arm} {dataset} {index + 1}/{len(plan)} prediction batches", flush=True)
            manifest["arms"][arm].update(complete=True, predictions_sha256=file_digest(path))
            manifest["complete"] = all(item["complete"] for item in manifest["arms"].values())
            save_json(manifest_path, manifest)


def answer_number(text):
    markers = MARKER.findall(text)
    if not markers:
        return None
    value = markers[-1].replace(",", "").replace(" ", "").replace("\t", "")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def solution_source(text):
    block = FENCE.search(text)
    return (block.group(1) if block else text).strip("\n") + "\n"


def wire_pack(value, depth=0):
    if depth > 40:
        raise ValueError("Result nesting exceeds the protocol limit")
    kind = type(value).__name__
    if type(value) in (bool, int, float, str) or value is None:
        return [kind, value]
    if type(value) in (list, tuple, set, frozenset):
        return [kind, [wire_pack(item, depth + 1) for item in value]]
    if type(value) is dict:
        return [kind, [[wire_pack(k, depth + 1), wire_pack(v, depth + 1)] for k, v in value.items()]]
    if type(value) is bytes:
        return [kind, value.hex()]
    raise TypeError("Unsupported HumanEval result type")


def wire_unpack(pair, depth=0):
    if depth > 40 or type(pair) is not list or len(pair) != 2:
        raise ValueError("Malformed HumanEval result")
    kind, payload = pair
    types = {"bool": bool, "int": int, "float": float, "str": str, "NoneType": type(None)}
    if kind in types and type(payload) is types[kind]:
        return payload
    containers = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}
    if kind in containers and type(payload) is list:
        return containers[kind](wire_unpack(item, depth + 1) for item in payload)
    if kind == "dict" and type(payload) is list:
        return {wire_unpack(k, depth + 1): wire_unpack(v, depth + 1) for k, v in payload}
    if kind == "bytes" and type(payload) is str:
        return bytes.fromhex(payload)
    raise ValueError("Malformed HumanEval result type")


class CandidateFailure(Exception):
    pass


class HumanEvalScorer:
    """Trusted official tests call a WASI-only candidate through tagged JSON values."""

    def __init__(self):
        from importlib.metadata import version
        import eryx

        observed = version("pyeryx")
        if observed != SANDBOX_VERSION:
            raise ValueError(f"Expected PyEryx {SANDBOX_VERSION}, found {observed}")
        self.eryx = eryx
        self.version = observed
        self.limits = eryx.ResourceLimits(
            execution_timeout_ms=1500, max_memory_bytes=128 * 1024 * 1024,
            max_callback_invocations=0,
        )
        self.wire = inspect.getsource(wire_pack) + "\n" + inspect.getsource(wire_unpack)

    def evaluate(self, task, source):
        if len(source.encode("utf-8")) > 80000:
            return "source_too_large"
        void = "class _Silent:\n    def write(self, value): return len(value)\n    def flush(self): pass\n"
        setup = (
            "import contextlib, json, random, sys\n"
            "assert sys.platform == 'wasi'\n"
            "random.seed(0)\n"
            + self.wire + "\n" + void
            + "_sink = _Silent()\n"
            + "_candidate_module = {'__name__': 'candidate'}\n"
            + "with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):\n"
            + f"    exec(compile({source!r}, '<candidate>', 'exec'), _candidate_module)\n"
            + f"_candidate = _candidate_module[{task['entry_point']!r}]\n"
            + "assert callable(_candidate)\n"
            + "def _invoke(payload):\n"
            + "    args, kwargs = wire_unpack(json.loads(payload))\n"
            + "    with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):\n"
            + "        value = wire_pack(_candidate(*args, **kwargs))\n"
            + f"    print({REPLY_PREFIX!r} + json.dumps(value, allow_nan=False))\n"
        )
        session = self.eryx.Session(resource_limits=self.limits)
        deadline = time.monotonic() + 15

        def candidate(*args, **kwargs):
            if time.monotonic() > deadline:
                raise CandidateFailure("timeout")
            payload = json.dumps(wire_pack((args, kwargs)), allow_nan=False)
            reply = session.execute(f"_invoke({payload!r})").stdout
            if len(reply) > OUTPUT_CAP:
                raise CandidateFailure("result_too_large")
            if isinstance(reply, bytes):
                try:
                    reply = reply.decode("utf-8")
                except UnicodeDecodeError as error:
                    raise CandidateFailure("malformed_result") from error
            replies = [line[len(REPLY_PREFIX):] for line in reply.splitlines() if line.startswith(REPLY_PREFIX)]
            if len(replies) != 1:
                raise CandidateFailure("malformed_result")
            try:
                return wire_unpack(json.loads(replies[0]))
            except (ValueError, TypeError, KeyError, RecursionError) as error:
                raise CandidateFailure("malformed_result") from error

        try:
            session.execute(setup)
            # The test bytes were SHA-256 checked before they entered the trusted scorer.
            checker = {"__name__": "__humaneval_tests__"}
            exec(compile(task["prompt"], task["task_id"] + "/prompt", "exec"), checker)
            checker[task["entry_point"]] = candidate
            exec(compile(task["test"], task["task_id"] + "/test", "exec"), checker)
            random.seed(0)
            checker["check"](candidate)
        except self.eryx.TimeoutError:
            return "timeout"
        except self.eryx.ExecutionError:
            return "candidate_error"
        except CandidateFailure as error:
            return str(error)
        except AssertionError:
            return "failed_tests"
        except (ValueError, TypeError, LookupError, AttributeError, ArithmeticError, RecursionError):
            return "failed_tests"
        return "passed"


def merged_arm_rows(arms, all_batches):
    merged = []
    for arm_batches in zip(*(all_batches[arm] for arm in arms)):
        section = []
        for arm_records in zip(*(batch["rows"] for batch in arm_batches)):
            item = {key: val for key, val in arm_records[0].items() if key != "predictions"}
            predictions = {}
            for arm, record in zip(arms, arm_records):
                reference = {key: val for key, val in record.items() if key != "predictions"}
                if item != reference or set(record["predictions"]) != {arm}:
                    raise ValueError("Prediction arms have different prompt hashes or labels")
                predictions.update(record["predictions"])
            section.append({**item, "predictions": predictions})
        merged.append({"dataset": arm_batches[0]["dataset"], "rows": section})
    return merged


def sum_batch_work(rows):
    totals = Counter()
    for row in rows:
        totals.update(row)
    return totals


def score(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "runtime" / "cache"))
    os.environ.setdefault("TMPDIR", str(ROOT / "runtime" / "tmp"))
    directory = project_output(args.input_dir)
    output = project_output(args.output)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    if protocol["version"] != PROTOCOL:
        raise ValueError("This scorer requires the frozen split-arm prediction protocol")
    digest = protocol_digest(protocol)
    if manifest.get("protocol_sha256", digest) != digest:
        raise ValueError("Prediction protocol digest does not match the manifest")
    requested = args.arms or manifest["arms"]
    arms = [arm for arm in ARMS if arm in requested]
    if not arms or any(not manifest["arms"].get(arm, {}).get("complete") for arm in arms):
        raise ValueError("All selected prediction arms must be complete")
    tasks = {name: prompts_only(name, protocol["limit_per_dataset"])
             for name in DATASETS if name in protocol["sources"]}
    plan = list(expected_batches(tasks, protocol["batch_size"]))
    by_arm_batches = {}
    for arm in arms:
        path = checked_arm(directory, arm, manifest["arms"][arm])
        by_arm_batches[arm] = read_predictions(path, plan)
        if len(by_arm_batches[arm]) != len(plan):
            raise ValueError(f"Completed manifest and {arm} prediction batch count differ")
    batches = merged_arm_rows(arms, by_arm_batches)
    selected = [name for name in tasks if args.datasets is None or name in args.datasets]
    if not selected:
        raise ValueError("No requested scored datasets are present in the prediction manifest")
    report = {
        "complete": False, "protocol": protocol, "protocol_sha256": digest,
        "prediction_manifest": str(directory / "manifest.json"),
        "arms": {arm: manifest["arms"][arm] for arm in arms},
        "predictions_sha256": {arm: manifest["arms"][arm]["predictions_sha256"] for arm in arms},
        "gsm8k_scoring": "Exact rational equality after parsing the last numeric #### line",
        "humaneval_scoring": "Pass@1 using pinned official tests and isolated candidate function calls",
        "sandbox": None, "scores": {}, "per_example": {},
        "secondary_format_sensitivity": format_provenance() if "gsm8k" in selected else None,
    }
    scorer = None
    sandbox_error = None
    if "humaneval" in selected:
        try:
            scorer = HumanEvalScorer()
            report["sandbox"] = {
                "backend": "PyEryx Wasmtime WASI", "version": scorer.version,
                "external_host_paths_granted": 0, "network": False, "host_callbacks": 0,
                "candidate_call_timeout_ms": 1500, "candidate_suite_wall_budget_seconds": 15,
                "wasm_memory_limit_bytes": 128 * 1024 * 1024,
            }
        except (ImportError, ValueError) as error:
            sandbox_error = f"Verified PyEryx is required for HumanEval scoring: {error}"
    for name in selected:
        if name == "humaneval" and scorer is None:
            report["scores"][name] = {"status": "unavailable", "reason": sandbox_error}
            continue
        raw = source_rows(name)
        records = [row for batch in batches if batch["dataset"] == name for row in batch["rows"]]
        by_arm = {method: Counter() for method in arms}
        lengths = {method: [] for method in arms}
        secondary = {method: dict.fromkeys(("recovery", "wrong", "abstention"), 0) for method in arms}
        stops = {method: Counter() for method in arms}
        outcomes = []
        parity = 0
        for index, (record, task) in enumerate(zip(records, raw)):
            identifier = task_id(name, index, task)
            if record["id"] != identifier:
                raise ValueError("Prediction and scoring IDs differ")
            if record["prompt_sha256"] != sha256(tasks[name][index][1].encode()):
                raise ValueError("Prediction prompt differs from the frozen protocol")
            item = {"id": identifier}
            predictions = record["predictions"]
            candidate_status = {}
            if len(arms) == 2:
                parity += predictions["target"]["token_ids"] == predictions["rom"]["token_ids"]
            for method in arms:
                prediction = predictions[method]
                lengths[method].append(prediction["generated_tokens"])
                stops[method][prediction["stop"]] += 1
                if name == "gsm8k":
                    expected = answer_number(task["answer"])
                    if expected is None:
                        raise ValueError(f"Pinned reference has no numeric answer: {identifier}")
                    observed = answer_number(prediction["text"])
                    status = "passed" if observed == expected else "unparseable" if observed is None else "wrong"
                    if status == "unparseable":
                        extraction, alternate = secondary_answer(prediction["text"])
                        diagnostic = "abstention" if alternate is None else "recovery" if alternate == expected else "wrong"
                        secondary[method][diagnostic] += 1
                        item.setdefault("secondary_format_sensitivity", {})[method] = {
                            "outcome": diagnostic, "extraction": extraction,
                        }
                else:
                    code = solution_source(prediction["text"])
                    if code not in candidate_status:
                        candidate_status[code] = scorer.evaluate(task, code)
                    status = candidate_status[code]
                by_arm[method][status] += 1
                item[method] = status
            outcomes.append(item)
            if (index + 1) % 25 == 0 or index + 1 == len(records):
                print(f"{name} {index + 1}/{len(records)} scored", flush=True)
        report["scores"][name] = {
            "examples": len(records), "official_examples": SOURCES[name][1],
            "scope": "full" if len(records) == SOURCES[name][1] else "subset",
            "metric": "accuracy" if name == "gsm8k" else "pass_at_1",
            "token_exact_sequences": parity if len(arms) == 2 else None,
            "decode_work": {
                arm: dict(sum_batch_work([batch["work"] for batch in by_arm_batches[arm]
                                          if batch["dataset"] == name]))
                for arm in arms
            },
            "methods": {
                method: {
                    "passed": by_arm[method]["passed"],
                    "score": by_arm[method]["passed"] / len(records),
                    "outcomes": dict(by_arm[method]), "stops": dict(stops[method]),
                    "generation_length_median": median(lengths[method]),
                    "generation_length_max": max(lengths[method]),
                }
                for method in arms
            },
        }
        if name == "gsm8k":
            for method in arms:
                if sum(secondary[method].values()) != by_arm[method]["unparseable"]:
                    raise ValueError("Secondary counts do not partition the primary-unparseable rows")
            report["scores"][name]["secondary_format_sensitivity"] = secondary
        report["per_example"][name] = outcomes
        save_json(output, report)
    report["complete"] = sandbox_error is None
    save_json(output, report)
    if sandbox_error:
        raise RuntimeError(sandbox_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="operation", required=True)
    pred = subs.add_parser("predict", help="Generate only and checkpoint plain-text completions")
    pred.add_argument("--model", required=True)
    pred.add_argument("--rom", type=Path)
    rom_arguments(pred)
    tree_arguments(pred)
    pred.add_argument("--arms", nargs="+", choices=ARMS)
    pred.add_argument("--output-dir", type=Path, required=True)
    pred.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    pred.add_argument("--limit-per-dataset", "--limit", type=int)
    pred.add_argument("--batch-size", type=int, default=4)
    pred.add_argument("--chunk-size", type=int, help="Maximum new examples per invocation")
    pred.add_argument("--gsm8k-budget", type=int, default=1024)
    pred.add_argument("--humaneval-budget", type=int, default=1024)
    pred.add_argument("--k", type=int, default=16)
    pred.add_argument("--tree", action="store_true")
    pred.add_argument("--seed", type=int, default=0)
    pred.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    pred.add_argument("--device", default="cuda:0")
    pred.add_argument("--attn-implementation")
    pred.add_argument("--target-graph", choices=("rom",))
    pred.add_argument("--target-graph-capacity", type=int)
    pred.add_argument("--target-graph-widths", nargs="+", type=int)
    scoring = subs.add_parser("score", help="CPU score completed predictions with WASI isolation for code")
    scoring.add_argument("--input-dir", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--datasets", nargs="+", choices=DATASETS)
    scoring.add_argument("--arms", nargs="+", choices=ARMS)
    args = parser.parse_args()
    if args.operation == "predict":
        validate_rom_arguments(pred, args)
        validate_tree_arguments(pred, args)
        predict(args)
    else:
        score(args)


if __name__ == "__main__":
    main()

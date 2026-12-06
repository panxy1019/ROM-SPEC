"""Interleaved same-input target/ROM benchmark on the pinned prior prompt suite."""

import argparse
import hashlib
import importlib
import importlib.util
import sys
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "prior"
DATASETS = ("gsm8k", "humaneval", "mt_bench")
ARMS = ("target", "rom")
COUNTERS = (
    "prefill_calls", "verify_calls", "draft_calls", "draft_rounds", "head_calls",
    "matched_draft", "committed_by_verification", "proposed_draft", "draft_tokens",
    "prefill_active_row_tokens", "verify_active_row_tokens", "draft_active_row_tokens", "head_active_row_tokens",
    "prefill_scheduled_row_tokens", "verify_scheduled_row_tokens",
    "draft_scheduled_row_tokens", "head_scheduled_row_tokens",
    "bonus_tokens", "correction_tokens", "target_only_tokens",
    "certificate_checks", "certified_top_one", "ratio_pruned_tails", "copied_kv_slots",
    "retirement_rounds", "retirement_cache_transfers",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_gate(value):
    if value == "calibrated":
        return True
    try:
        margin = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use 'calibrated' or a nonnegative numeric margin") from error
    if not math.isfinite(margin) or margin < 0:
        raise argparse.ArgumentTypeError("The gate margin must be finite and nonnegative")
    return margin


def rom_arguments(parser):
    parser.add_argument("--gate", type=parse_gate, metavar="calibrated|MARGIN")
    parser.add_argument("--shortlist-size", type=int, help="Fit-frequency IDs, unioned with unpadded input IDs")
    parser.add_argument("--rom-dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--adaptive", action="store_true", help="Stop the ROM rollout when all rows are gated")
    parser.add_argument("--stacked-kv", action="store_true", help="Pack committed ROM-arm KV slots across layers in bulk")
    parser.add_argument("--packed-stage", action="store_true", help="Stage all ROM verifier inputs with one device transfer")
    parser.add_argument("--frozen-source-dir", type=Path, help="Pinned copies of verify.py and rom.py")


def validate_rom_arguments(parser, args):
    if args.shortlist_size is not None and args.shortlist_size < 2:
        parser.error("--shortlist-size must be at least two")
    if args.gate is not None and args.shortlist_size is not None:
        parser.error("Gates use the full vocabulary. Run gated and shortlisted profiles separately.")
    if not args.rom and any(value is not None for value in (args.gate, args.shortlist_size, args.rom_dtype)):
        parser.error("ROM options require --rom")
    if (args.stacked_kv or args.packed_stage) and (not args.rom or args.frozen_source_dir is not None):
        parser.error("Stacked KV and packed stage require the live ROM verifier")


def source_module(name, directory=None, *, variant=""):
    if directory is None:
        module = importlib.import_module(f"src.{name}")
        return module, file_digest(module.__file__)
    path = project_output(Path(directory) / f"{name}.py")
    digest = file_digest(path)
    module_name = f"_rom_spec_{name}_{digest[:16]}{variant}"
    if module_name not in sys.modules:
        specification = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(specification)
        sys.modules[module_name] = module
        specification.loader.exec_module(module)
    return sys.modules[module_name], digest


def verifier_decoder(args):
    module, verifier_hash = source_module("verify", args.frozen_source_dir)
    stacked_kv = args.stacked_kv
    packed_stage = getattr(args, "packed_stage", False)
    retiring = getattr(args, "target_graph", None) == "retire"
    if not stacked_kv and not packed_stage and not retiring:
        return module.decode, verifier_hash

    variant = f"_stack{int(stacked_kv)}_stage{int(packed_stage)}_retire{int(retiring)}"
    packed, packed_hash = source_module("verify", ROOT / "src", variant=variant)
    if packed_hash != verifier_hash:
        raise ValueError("The two verifier modules use different source revisions")
    packed.StaticCache = module.StaticCache
    packed._pack = module._pack
    packed._stage = module._stage
    if stacked_kv:
        from src.stacked_cache import LayerStackCache, pack_layers

        packed.StaticCache = LayerStackCache
        packed._pack = pack_layers
    if packed_stage:
        from src.packed_stage import stage_packed

        packed._stage = stage_packed

    variant_decode = packed.decode
    if retiring:
        from src.retiring_verifier import install_retiring_decoder

        variant_decode = install_retiring_decoder(packed)
        if getattr(args, "balanced_retirement", False):
            from src.balanced_retirement import install

            install()

    def decode(model, ids, mask, budget, rom=None, **options):
        implementation = variant_decode if rom is not None else module.decode
        return implementation(model, ids, mask, budget, rom=rom, **options)

    return decode, verifier_hash


def load_rom(args, device):
    import torch

    module, source_hash = source_module("rom", args.frozen_source_dir)
    ROMSpec = module.ROMSpec

    dtype = getattr(torch, args.rom_dtype) if args.rom_dtype else None
    rom = ROMSpec.load(args.rom, device=device, dtype=dtype)
    actual_dtype = str(rom.head_weight.dtype).removeprefix("torch.")
    trained_model = rom.config.get("target_model")
    if trained_model is not None and (ROOT / trained_model).resolve() != Path(args.model).resolve():
        raise ValueError("ROM artifact was fitted for a different target checkpoint")
    calibration = rom.config.get("calibration") or {}
    if args.gate is True:
        if trained_model is None or calibration.get("dtype") != actual_dtype:
            raise ValueError("Calibrated gate requires matching target-model provenance and calibrated ROM dtype")
        thresholds = rom.error_thresholds
        if thresholds.ndim != 2 or thresholds.shape[0] < 2 or thresholds.shape[1] < args.k + 1:
            raise ValueError("Calibrated gate horizon must include the exact anchor and all requested draft steps")
        target_dtype = calibration.get("target_dtype")
        if target_dtype and target_dtype != args.dtype:
            raise ValueError("Calibrated gate requires the target dtype used for calibration")
    if args.shortlist_size is not None and not rom.config.get("shortlist_ids"):
        raise ValueError("ROM artifact does not contain fit-only token frequencies")
    return rom, {
        "path": str(args.rom.resolve()), "sha256": file_digest(args.rom),
        "dtype": actual_dtype, "requested_dtype": args.rom_dtype,
        "gate": "calibrated" if args.gate is True else args.gate,
        "gate_kind": ("calibrated_full_head" if args.gate is True else
                      "empirical_numeric_full_head" if args.gate is not None else "off"),
        "k": args.k, "tree": args.tree, "adaptive": args.adaptive,
        "rank": int(rom.head_weight.shape[1]), "rom_source_sha256": source_hash,
        "basis_mode": rom.config.get("basis_mode"), "dynamics": rom.config.get("dynamics"),
        "shortlist_requested_size": args.shortlist_size,
        "shortlist_source": ("Fit-frequency IDs unioned with the unpadded input tokens"
                             if args.shortlist_size is not None else None),
        "target_model": trained_model,
        "calibrated_rom_dtype": calibration.get("dtype"),
        "calibrated_horizon": rom.error_thresholds.shape[1] if rom.error_thresholds.ndim == 2 else 0,
    }


def tree_arguments(parser):
    parser.add_argument("--tree-certificate", type=Path, help="Fixed-shortlist directional gap certificate")
    parser.add_argument("--tree-prune-ratio", type=float, help="Cap epsilon/gamma for expanding uncertified tails")
    parser.add_argument("--tree-protected-depth", type=int, default=0,
                        help="Keep expanding the leading beam path through these early depths")
    parser.add_argument("--tree-width", type=int, choices=range(1, 9), help="Override the tree search width only")
    parser.add_argument("--tree-branch-margin", type=float, default=3.0)
    parser.add_argument("--primary-path-first", action="store_true", help="Pack the first-ranked path into contiguous slots")
    parser.add_argument("--fixed-shortlist", action="store_true", help="Use only the stored fit-frequency IDs")
    parser.add_argument("--tree-fanout", type=int, choices=(2, 4, 8),
                        help="Candidate count per lane for the query-budget tree")
    parser.add_argument("--tree-query-budget", type=int, help="Maximum target queries per row, including the anchor")
    parser.add_argument("--adaptive-tree-budget", type=Path, help="Frozen certificate-based compact or wide query policy")
    parser.add_argument("--compile-drafter", action="store_true")
    parser.add_argument("--tree-rank-routing", action="store_true",
                        help="Rank tree children with the fit-only proposal probabilities")


def validate_tree_arguments(parser, args):
    if args.fixed_shortlist and args.shortlist_size is None:
        parser.error("--fixed-shortlist requires --shortlist-size")
    if args.primary_path_first and not args.tree_width:
        parser.error("primary-path layout requires an explicit tensor tree width")
    if args.tree_width is not None and (not args.tree or args.frozen_source_dir):
        parser.error("--tree-width requires the live tree planner")
    if args.tree_certificate is not None:
        if not args.tree_width or any(value is not None for value in (getattr(args, "state_certificate", None), args.gate, args.shortlist_size)):
            parser.error("tree certificate needs the live tensor tree and its own shortlist and gate")
        if args.adaptive or args.rom_dtype not in (None, "float32"):
            parser.error("tree certificate uses fixed-shape computation and FP32")
        args.rom_dtype = "float32"
    if args.tree_protected_depth < 0 or args.tree_protected_depth > args.k or (
        args.tree_protected_depth and args.tree_prune_ratio is None
    ):
        parser.error("protected depth requires a cutoff and must be between zero and K")
    if args.tree_prune_ratio is not None and (
        args.tree_certificate is None or not math.isfinite(args.tree_prune_ratio) or args.tree_prune_ratio <= .5
    ):
        parser.error("tree cutoff requires a certificate and a finite epsilon/gamma ratio above 0.5")
    if args.tree_rank_routing and args.tree_certificate is None:
        parser.error("rank routing requires a fitted tree certificate")
    if args.tree_fanout is not None or args.tree_query_budget is not None:
        if not args.tree_rank_routing or args.tree_width is None or args.tree_fanout is None:
            parser.error("query-budget trees require an explicit fanout, width and certificate rank routing")
        limit = 1 + min(args.k, 6) * args.tree_width
        if args.tree_query_budget is None or not 2 <= args.tree_query_budget <= limit:
            parser.error("query budget must cover the anchor and fit the maximum tree verification shape")
    if getattr(args, "adaptive_tree_budget", None) is not None and (
        args.tree_query_budget is None or args.tree_prune_ratio is None or not args.compile_drafter
    ):
        parser.error("An adaptive query budget requires a compiled, certificate-pruned query tree")


def configure_tree(rom, rom_metadata, args, device):
    """Apply shared tree settings without changing archived model weights."""
    loaded_certificate = None
    if args.stacked_kv:
        rom_metadata["stacked_kv_source_sha256"] = file_digest(ROOT / "src/stacked_cache.py")
    if args.packed_stage:
        rom_metadata["packed_stage_source_sha256"] = file_digest(ROOT / "src/packed_stage.py")
    if args.fixed_shortlist:
        rom_metadata["shortlist_source"] = "Pinned fit-frequency token IDs"
    if args.tree_width is not None:
        rom.config.update(tree_beam=args.tree_width, tree_depth=min(args.k, 6),
                          tree_branch_margin=args.tree_branch_margin, tensor_beam=True, primary_first=args.primary_path_first)
        rom_metadata["tree_width"] = args.tree_width
        rom_metadata["tree_branch_margin"] = args.tree_branch_margin
        rom_metadata["primary_path_first"] = args.primary_path_first
    if args.tree_query_budget is not None:
        rom.config.update(tree_fanout=args.tree_fanout, tree_query_budget=args.tree_query_budget)
        rom_metadata.update(
            tree_fanout=args.tree_fanout, tree_query_budget=args.tree_query_budget,
            budgeted_tree_source_sha256=file_digest(ROOT / "src/budgeted_beam.py"),
        )
    if args.tree_certificate is not None:
        from src.certificate import StateCertificate
        cert = StateCertificate.load(args.tree_certificate, device=device)
        cert.validate(rom)
        if cert.metadata["rom_sha256"] != rom_metadata["sha256"]:
            raise ValueError("tree certificate and ROM archive have different digests")
        expected = cert.metadata["shortlist_ids_sha256"]
        chosen = rom.shortlist_ids(size=cert.metadata["shortlist_size"]).tolist()
        if sha256(json.dumps(chosen, separators=(",", ":")).encode()) != expected:
            raise ValueError("tree certificate expects a different shortlist")
        if args.k > cert.metadata["depth"]:
            raise ValueError("tree depth exceeds the certificate horizon")
        loaded_certificate = cert
        rom_metadata["tree_certificate"] = {
            "path": str(args.tree_certificate.resolve()), "sha256": file_digest(args.tree_certificate),
            "prune_ratio": args.tree_prune_ratio, "protected_depth": args.tree_protected_depth,
            "fixed_shortlist_size": len(chosen), "rank_routing": args.tree_rank_routing,
        }
    if args.compile_drafter:
        capacity = None if args.fixed_shortlist else (
            min(rom.head_weight.shape[0], 2 * args.shortlist_size) if args.shortlist_size else None
        )
        rom.compile_drafter(vocabulary_capacity=capacity)
        rom_metadata["compiled_draft"] = True
    policy_path = getattr(args, "adaptive_tree_budget", None)
    if policy_path is not None:
        from src.dynamic_budget import configure

        path = project_output(policy_path)
        policy = json.loads(path.read_text(encoding="utf-8"))
        if (
            policy["rom_sha256"] != rom_metadata["sha256"]
            or policy["certificate_sha256"] != rom_metadata["tree_certificate"]["sha256"]
            or (policy["width"], policy["fanout"], policy["wide_cap"], policy["horizon"]) != (
                args.tree_width, args.tree_fanout, args.tree_query_budget, args.k
            )
            or policy["prune_ratio"] != args.tree_prune_ratio
            or policy["protected_depth"] != args.tree_protected_depth
            or policy["branch_margin"] != args.tree_branch_margin
            or not 2 <= policy["compact_cap"] < args.tree_query_budget
            or not 0 <= policy["tail_fraction"] <= 1
            or not 0 < policy["incremental_cost"] < float("inf")
        ):
            raise ValueError("The dynamic query policy does not match the fixed certificate and tree")
        configure(rom, policy)
        rom_metadata["adaptive_tree_budget"] = {
            "path": str(path), "sha256": file_digest(path),
            "source_sha256": file_digest(ROOT / "src/dynamic_budget.py"),
        }
    return loaded_certificate


def build_shortlist(rom, batch, size, fixed=False):
    if rom is None or size is None:
        return None
    ids, mask = batch
    return rom.shortlist_ids(context=None if fixed else ids[mask.bool()], size=size)


def project_output(path):
    result = Path(path).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError(f"Output must be inside {ROOT}: {result}")
    return result


def save_json(path, value):
    path = project_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_model(path, dtype, device, attention_backend=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    options = {"dtype": getattr(torch, dtype), "local_files_only": True}
    if attention_backend:
        options["attn_implementation"] = attention_backend
    model = AutoModelForCausalLM.from_pretrained(path, **options).to(device).eval()
    return model, tokenizer


def stop_ids(model, tokenizer):
    configured = model.generation_config.eos_token_id
    values = configured if isinstance(configured, (list, tuple)) else [configured]
    return list(dict.fromkeys(token for token in (*values, tokenizer.eos_token_id) if token is not None))


def pad_id_for(tokenizer, eos_ids):
    pad_id = tokenizer.pad_token_id
    if pad_id is None and eos_ids:
        pad_id = eos_ids[0]
    if pad_id is None:
        raise ValueError("Tokenizer has no pad or EOS token")
    return pad_id


def padded(sequences, pad_id):
    import torch

    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for index, sequence in enumerate(sequences):
        if not sequence:
            raise ValueError("Empty tokenized prompt")
        ids[index, -len(sequence):] = torch.as_tensor(sequence, dtype=torch.long)
        mask[index, -len(sequence):] = 1
    return ids, mask


def chat_ids(tokenizer, messages):
    if not tokenizer.chat_template:
        raise ValueError("A checkpoint chat template is required")
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def decode_text(tokenizer, token_ids, eos_ids):
    sequence = []
    for token in token_ids:
        if token in eos_ids:
            break
        sequence.append(token)
    return tokenizer.decode(sequence, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def load_suites(datasets, limit, batch_sizes, offset=0):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    suites = {}
    metadata = {}
    for name, filename, sources in (
        ("gsm8k_humaneval", "gsm8k_humaneval.jsonl", DATASETS[:2]),
        ("mt_bench", "mt_bench.jsonl", DATASETS[2:]),
    ):
        selected = [source for source in sources if source in datasets]
        if not selected:
            continue
        path = DATA / filename
        data = path.read_bytes()
        digest = sha256(data)
        if digest != manifest["splits"][filename]["sha256"]:
            raise ValueError(f"Dataset checksum does not match the pinned manifest: {path}")
        source_rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        rows = []
        for source in selected:
            stop = offset + limit if limit is not None else None
            subset = [row for row in source_rows if row["dataset"] == source][offset:stop]
            if not subset or any(len(subset) % size for size in batch_sizes):
                raise ValueError(f"{source} selection must be nonempty and divisible by all batch sizes")
            rows.extend(subset)
        if len(rows) != len({row["id"] for row in rows}):
            raise ValueError(f"Repeated question ID in {path}")
        use_name = name if len(selected) > 1 else selected[0]
        suites[use_name] = rows
        metadata[use_name] = {
            "sha256": digest, "dataset_counts": dict(Counter(row["dataset"] for row in rows)),
            "example_ids": [row["id"] for row in rows],
        }
    return suites, metadata


def group_prompts(tokenizer, group, pad_id, reply=None):
    sequences = []
    for index, row in enumerate(group):
        if row["dataset"] == "mt_bench":
            messages = [{"role": "user", "content": row["turns"][0]}]
            if reply is not None:
                messages.extend((
                    {"role": "assistant", "content": reply[index]},
                    {"role": "user", "content": row["turns"][1]},
                ))
            sequence = chat_ids(tokenizer, messages)
        elif row.get("task_chat"):
            sequence = chat_ids(tokenizer, [{"role": "user", "content": row["prompt"]}])
        else:
            sequence = tokenizer.encode(row["prompt"], add_special_tokens=True)
        sequences.append(sequence)
    return padded(sequences, pad_id)


def sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def check_token_counts(stats, batch_size, emitted):
    committed = stats.get("committed_by_verification")
    if committed is None:
        return
    if emitted != batch_size + committed:
        raise ValueError("Prefill and verified token counts do not add up to emitted tokens")
    groups = ("matched_draft", "bonus_tokens", "correction_tokens", "target_only_tokens")
    if all(key in stats for key in groups) and sum(stats[key] for key in groups) != committed:
        raise ValueError("Matched, correction, bonus and target-only counts do not partition verified tokens")


def measure(model, decode, rom, batch, device, budget, k, tree, profile=False, gate=None,
            shortlist_size=None, adaptive=False, state_certificate=None,
            tree_certificate=None, tree_prune_ratio=None, fixed_shortlist=False, tree_protected_depth=0,
            tree_rank_routing=False, target_graph=None):
    import torch

    ids, mask = (tensor.to(device) for tensor in batch)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with torch.inference_mode():
        shortlist = build_shortlist(rom, batch, shortlist_size, fixed_shortlist)
        options = {"state_certificate": state_certificate} if rom is not None and state_certificate is not None else {}
        if target_graph is not None:
            options["target_graph"] = target_graph
        if rom is not None and tree_certificate is not None:
            options.update(tree_certificate=tree_certificate, tree_prune_ratio=tree_prune_ratio,
                           tree_protected_depth=tree_protected_depth, tree_rank_routing=tree_rank_routing)
        tokens, stats = decode(
            model, ids, mask, budget, rom=rom, k=k, tree=tree if rom is not None else False,
            gate=gate if rom is not None else None, shortlist=shortlist, profile=profile,
            adaptive=adaptive if rom is not None else False, **options,
        )
    sync(device)
    elapsed = perf_counter() - start
    if tuple(tokens.shape) != (len(ids), budget):
        raise ValueError(f"Expected fixed-budget tokens {(len(ids), budget)}, got {tuple(tokens.shape)}")
    check_token_counts(stats, len(ids), tokens.numel())
    observed = {
        "wall_seconds": elapsed,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        **{key: int(stats[key]) for key in COUNTERS if key in stats},
        **{key: int(value) for key, value in stats.items() if key.startswith(("target_graph_width_", "retirement_"))},
    }
    if rom is not None:
        observed["effective_shortlist_size"] = int(shortlist.numel()) if shortlist is not None else None
        if "draft_head_vocab_size" in stats:
            observed["draft_head_vocab_size"] = int(stats["draft_head_vocab_size"])
    if profile:
        for key in ("draft_wall_seconds", "verify_wall_seconds", "prefill_wall_seconds"):
            observed[key] = float(stats[key])
    return tokens.cpu(), observed


def arm_pair(model, decode, rom, batch, order, device, args, profile=False):
    results = {}
    for arm in order:
        if getattr(args, "merged_layers", ()):
            from src.merged_mlp import use_merged_projection

            use_merged_projection(args.merged_layers, arm == "rom" or args.merged_mlp == "both")
        results[arm] = measure(
            model, decode, rom if arm == "rom" else None, batch, device,
            args.max_new_tokens, args.k, args.tree, profile, args.gate, args.shortlist_size, args.adaptive,
            getattr(args, "loaded_state_certificate", None),
            getattr(args, "loaded_tree_certificate", None), getattr(args, "tree_prune_ratio", None),
            getattr(args, "fixed_shortlist", False), getattr(args, "tree_protected_depth", 0),
            getattr(args, "tree_rank_routing", False),
            getattr(args, "graph_arenas", {}).get((arm, len(batch[0]))),
        )
    return results


def quantiles(values):
    data = sorted(values)
    if not data:
        return None

    def quantile(q):
        index = (len(data) - 1) * q
        lower = int(index)
        fraction = index - lower
        return data[lower] + fraction * (data[min(lower + 1, len(data) - 1)] - data[lower])

    q1, median, q3 = (quantile(q) for q in (.25, .5, .75))
    return {"median": median, "q1": q1, "q3": q3, "iqr": q3 - q1, "n": len(data)}


def counters(rows, arm):
    return {
        key: sum(row[arm].get(key, 0) for row in rows)
        for key in COUNTERS if any(key in row[arm] for row in rows)
    }


def pair_statistics(rows, rom_residency):
    total_tokens = sum(row["generated_tokens"] for row in rows)
    elapsed = {arm: sum(row[arm]["wall_seconds"] for row in rows) for arm in ARMS}
    totals = {arm: counters(rows, arm) for arm in ARMS}
    peaks = {
        arm: max((row[arm]["peak_vram_bytes"] for row in rows
                  if row[arm]["peak_vram_bytes"] is not None), default=None)
        for arm in ARMS
    }
    target_peak = peaks["target"]
    return {
        "pairs": len(rows),
        "sequences": sum(row["sequences"] for row in rows),
        "exact_sequences": sum(row["exact_sequences"] for row in rows),
        "generated_tokens": total_tokens,
        "exact_tokens": sum(row["exact_tokens"] for row in rows),
        "speedup": quantiles(row["target"]["wall_seconds"] / row["rom"]["wall_seconds"] for row in rows),
        "wall_seconds": {arm: quantiles(row[arm]["wall_seconds"] for row in rows) for arm in ARMS},
        "tokens_per_second": {arm: total_tokens / elapsed[arm] for arm in ARMS},
        "tokens_per_second_per_pair": {
            arm: quantiles(row["generated_tokens"] / row[arm]["wall_seconds"] for row in rows)
            for arm in ARMS
        },
        "peak_vram_bytes": peaks,
        "target_peak_without_rom_residency_estimate_bytes": (
            max(0, target_peak - rom_residency) if target_peak is not None else None
        ),
        "counters": totals,
        "matched_draft_per_verify": (
            totals["rom"].get("matched_draft", 0) / totals["rom"]["verify_calls"]
            if totals["rom"].get("verify_calls", 0) else None
        ),
        "paired_order_counts": dict(Counter("/".join(row["order"]) for row in rows)),
    }


def profile_statistics(rows):
    result = []
    for row in rows:
        target, rom = row["target"], row["rom"]
        steps = target.get("verify_calls", 0)
        if not steps:
            continue
        single_target = target["verify_wall_seconds"] / steps
        if single_target <= 0:
            continue
        result.append({
            "target_step_seconds": single_target,
            "draft_plus_head_per_rollout_ratio": (
                rom["draft_wall_seconds"] / rom["draft_rounds"] / single_target
                if rom.get("draft_rounds", 0) else None
            ),
            "draft_plus_head_per_transition_ratio": (
                rom["draft_wall_seconds"] / rom["draft_calls"] / single_target
                if rom.get("draft_calls", 0) else None
            ),
        })
    return {
        key: quantiles(row[key] for row in result if row[key] is not None)
        for key in ("target_step_seconds", "draft_plus_head_per_rollout_ratio",
                    "draft_plus_head_per_transition_ratio")
    }


def summarize(rows, profiles, rom_residency):
    grouped = defaultdict(list)
    profiled = defaultdict(list)
    for records, output in ((rows, grouped), (profiles, profiled)):
        for row in records:
            keys = {row["suite"], row["dataset"]}
            for key in keys:
                output[key, row["batch_size"]].append(row)
    return [
        {
            "dataset_or_suite": name, "batch_size": batch_size,
            **pair_statistics(values, rom_residency),
            "profile": profile_statistics(profiled[name, batch_size]),
        }
        for (name, batch_size), values in sorted(grouped.items())
    ]


def benchmark_suite(model, tokenizer, decode, rom, suite, rows, size, device, args, report):
    groups = [rows[start:start + size] for start in range(0, len(rows), size)]
    eos_ids = stop_ids(model, tokenizer)
    pad_id = pad_id_for(tokenizer, eos_ids)
    profile_cases = []
    profile_counts = Counter()
    first = group_prompts(tokenizer, groups[0], pad_id)
    for warmup in range(args.warmup):
        order = ARMS if warmup % 2 == 0 else ARMS[::-1]
        arm_pair(model, decode, rom, first, order, device, args)
    for batch_index, group in enumerate(groups):
        dataset = group[0]["dataset"]
        turns = 2 if dataset == "mt_bench" else 1
        batches = [group_prompts(tokenizer, group, pad_id)]
        for repeat in range(args.repeats):
            for turn in range(turns):
                batch = batches[turn]
                order = ARMS if (batch_index + repeat + turn) % 2 == 0 else ARMS[::-1]
                result = arm_pair(model, decode, rom, batch, order, device, args)
                left, target = result["target"]
                right, measured = result["rom"]
                equal = left.eq(right)
                exact = int(equal.all(dim=1).sum())
                identifiers = [row["id"] for row in group]
                common = {
                    "suite": suite, "dataset": dataset, "batch_size": size,
                    "batch_index": batch_index, "turn": turn + 1, "prompt_ids": identifiers,
                }
                report["pairs"].append({
                    **common, "repeat": repeat, "order": order,
                    "sequences": size, "generated_tokens": left.numel(),
                    "exact_sequences": exact, "exact_tokens": int(equal.sum()),
                    "target": target, "rom": measured,
                })
                mismatch_key = f"{dataset}/B{size}"
                if exact < size and mismatch_key not in report["first_mismatches"]:
                    row, step = min((~equal).nonzero(as_tuple=False).tolist(),
                                    key=lambda pair: (pair[1], pair[0]))
                    report["first_mismatches"][mismatch_key] = {
                        **common, "repeat": repeat, "row": row, "step": step,
                        "prompt_id": identifiers[row], "target_token_id": int(left[row, step]),
                        "rom_token_id": int(right[row, step]), "forced_prefix": left[row, :step].tolist(),
                        "batch_input_ids": batch[0].tolist(), "batch_attention_mask": batch[1].tolist(),
                    }
                if turns == 2 and turn == 0 and len(batches) == 1:
                    answers = [decode_text(tokenizer, tokens, eos_ids) for tokens in left.tolist()]
                    batches.append(group_prompts(tokenizer, group, pad_id, answers))
                if repeat == 0 and profile_counts[dataset] < args.profile_batches:
                    profile_cases.append((common, batch, order))
        profile_counts[dataset] += 1
        completed = batch_index + 1
        if completed % args.progress_every == 0 or completed == len(groups):
            save_json(args.output, report)
            print(f"{suite} B={size} {completed}/{len(groups)} paired batches", flush=True)
    for common, batch, order in profile_cases:
        result = arm_pair(model, decode, rom, batch, order, device, args, profile=True)
        report["profile_pairs"].append({
            **common, "order": order, **{arm: result[arm][1] for arm in ARMS},
        })
    report["metrics"] = summarize(report["pairs"], report["profile_pairs"], report["rom_residency_bytes"])
    save_json(args.output, report)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rom", type=Path, required=True)
    rom_arguments(parser)
    parser.add_argument("--state-certificate", type=Path, help="State-dependent gate for the full FP32 ROM head")
    tree_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--chat-tasks", action="store_true", help="Use the frozen downstream chat prompt protocol")
    parser.add_argument("--limit-per-dataset", "--limit", type=int)
    parser.add_argument("--offset-per-dataset", type=int, default=0)
    parser.add_argument("--batch-size", nargs="+", choices=(1, 4), default=(1, 4), type=int)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--profile-batches", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attn-implementation")
    parser.add_argument("--target-graph", choices=("rom", "both", "retire"), help="Replay fixed target query shapes")
    parser.add_argument("--balanced-retirement", action="store_true", help="Redistribute fixed total query slots among remaining target rows")
    parser.add_argument("--retire-wide", action="store_true", help="Use a wider ROM tree after all but one row finish")
    parser.add_argument("--target-graph-capacity", type=int, default=512)
    parser.add_argument("--merged-mlp", choices=("rom", "both"), help="Fuse frozen gate and up target projections")
    args = parser.parse_args()
    validate_rom_arguments(parser, args)
    validate_tree_arguments(parser, args)
    if args.target_graph is not None and (
        args.frozen_source_dir or args.device.startswith("cpu")
    ):
        parser.error("target graphs require CUDA and the live verifier")
    if args.target_graph == "retire" and (
        not args.stacked_kv or not args.packed_stage or args.batch_size != [4] or args.tree_query_budget is None
        or args.adaptive_tree_budget is not None
    ):
        parser.error("Row retirement requires the batch-four packed query-budget decoder")
    if args.balanced_retirement and (
        args.target_graph != "retire" or args.retire_wide or args.tree_query_budget not in (8, 12) or args.tree_width > 4
    ):
        parser.error("Balanced retirement requires the eight- or twelve-query compact tree")
    if args.retire_wide and (
        args.target_graph != "retire" or args.tree_query_budget > 12 or args.tree_width > 4
    ):
        parser.error("A wider final row requires retirement from a compact query budget")
    if args.chat_tasks and any(dataset not in DATASETS[:2] for dataset in args.datasets):
        parser.error("The downstream chat prompt control is defined for GSM8K and HumanEval.")
    if args.offset_per_dataset < 0:
        parser.error("dataset offset must be nonnegative")
    if args.state_certificate is not None:
        if not args.adaptive:
            parser.error("--state-certificate requires --adaptive")
        if args.gate is not None or args.shortlist_size is not None:
            parser.error("--state-certificate supplies the gate and uses the full vocabulary")
        if args.compile_drafter or args.frozen_source_dir is not None:
            parser.error("--state-certificate requires the live adaptive verifier")
        if args.rom_dtype not in (None, "float32"):
            parser.error("--state-certificate requires a float32 ROM")
        args.rom_dtype = "float32"
    if min(args.max_new_tokens, args.repeats, args.k, args.progress_every) < 1:
        parser.error("Generation budget, repeat count, block size and report interval must be positive")
    if min(args.warmup, args.profile_batches) < 0 or (args.limit_per_dataset is not None and args.limit_per_dataset < 1):
        parser.error("Warmup/profile counts must be nonnegative and a supplied limit must be positive")
    args.batch_size = tuple(dict.fromkeys(args.batch_size))
    args.output = project_output(args.output)
    return args


def main():
    args = parse_args()
    suites, data = load_suites(args.datasets, args.limit_per_dataset, args.batch_size, args.offset_per_dataset)
    if args.chat_tasks:
        from benchmarks.downstream import prompts_only

        prompts = {dataset: dict(prompts_only(dataset, None)) for dataset in args.datasets}
        for suite, rows in suites.items():
            for row in rows:
                row.update(prompt=prompts[row["dataset"]][row["id"]], task_chat=True)
            messages = json.dumps([(row["id"], row["prompt"]) for row in rows], ensure_ascii=False)
            data[suite]["chat_message_sha256"] = sha256(messages.encode("utf-8"))
    import torch
    import transformers
    decode, verifier_hash = verifier_decoder(args)

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    if args.state_certificate is not None or args.tree_certificate is not None:
        torch.set_float32_matmul_precision("highest")
    model, tokenizer = load_model(args.model, args.dtype, device, args.attn_implementation)
    args.merged_layers = ()
    if args.merged_mlp is not None:
        from src.merged_mlp import merge_target_projections, use_merged_projection

        args.merged_layers = merge_target_projections(model)
    baseline_allocated = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    rom, rom_metadata = load_rom(args, device)
    args.loaded_tree_certificate = configure_tree(rom, rom_metadata, args, device)
    if args.state_certificate is not None:
        from src.certificate import StateCertificate

        args.loaded_state_certificate = StateCertificate.load(args.state_certificate, device=device)
        args.loaded_state_certificate.validate(rom)
        calibrated_digest = args.loaded_state_certificate.metadata.get("rom_sha256")
        if calibrated_digest is not None and calibrated_digest != rom_metadata["sha256"]:
            raise ValueError("state certificate and ROM archive have different digests")
        rom_metadata.update(
            gate="state_certificate", gate_kind="adaptive_state_certificate_full_fp32",
            state_certificate={
                "path": str(args.state_certificate.resolve()),
                "sha256": file_digest(args.state_certificate),
            },
        )
    args.graph_arenas = {}
    graph_capture = {}
    if args.target_graph is not None:
        if rom.requires_middle:
            raise ValueError("target graphs support final-layer ROMs")
        from src.target_graph import TargetGraphArena

        arena_options = {}
        if args.stacked_kv:
            from src.stacked_cache import LayerStackCache
            arena_options["cache_type"] = LayerStackCache
        k = min(args.k, int(rom.config["tree_depth"])) if rom.config.get("tree_beam") and args.tree else args.k
        query_limit = 1 + k * rom.config["tree_beam"] if rom.config.get("tree_beam") and args.tree else k + 1 + int(args.tree)
        with torch.inference_mode():
            for batch_size in args.batch_size:
                width_candidates = {4, 8, 16, 25, 33}
                if args.tree_query_budget is not None:
                    width_candidates.add(args.tree_query_budget)
                widths = sorted(size for size in width_candidates if size < query_limit) + [query_limit]
                if args.merged_layers:
                    use_merged_projection(args.merged_layers, True)
                if args.target_graph == "retire":
                    from src.retiring_verifier import RetiringTargetGraph

                    if args.balanced_retirement:
                        from src.balanced_retirement import capacities

                        caps = capacities(args.tree_query_budget, batch_size)
                        rom.config["balanced_retirement_caps"] = caps
                        legal_widths = tuple(sorted({4, 8, *caps.values()}))
                        shapes = {size: tuple(width for width in legal_widths if width <= limit)
                                  for size, limit in caps.items()}
                    else:
                        compact = sorted(size for size in {4, 8, args.tree_query_budget} if size <= args.tree_query_budget)
                        single = sorted(set(compact + ([16, 28] if args.retire_wide else [])))
                        legal_widths = tuple(single if args.retire_wide else sorted(set([*single, query_limit])))
                        shapes = {size: single if size == 1 else compact for size in range(1, batch_size + 1)}
                    captures = {
                        size: TargetGraphArena(model, size, args.target_graph_capacity, sizes, **arena_options)
                        for size, sizes in shapes.items()
                    }
                    arena = RetiringTargetGraph(captures, legal_widths, wide_tail=args.retire_wide)
                else:
                    arena = TargetGraphArena(model, batch_size, args.target_graph_capacity, widths, **arena_options)
                args.graph_arenas["rom", batch_size] = arena
                graph_capture[f"rom/B{batch_size}"] = {
                    "widths": arena.widths, "seconds": arena.capture_seconds,
                    "source_sha256": file_digest(ROOT / "src/target_graph.py"),
                }
                if args.target_graph == "retire":
                    graph_capture[f"rom/B{batch_size}"].update(
                        retire_rows=True, wide_tail=args.retire_wide,
                        retirement_source_sha256=file_digest(ROOT / "src/retiring_verifier.py"),
                    )
                if args.balanced_retirement:
                    graph_capture[f"rom/B{batch_size}"].update(
                        balanced_caps=caps, balanced_source_sha256=file_digest(ROOT / "src/balanced_retirement.py"),
                    )
                if args.target_graph == "both":
                    if args.merged_layers:
                        use_merged_projection(args.merged_layers, args.merged_mlp == "both")
                    arena = TargetGraphArena(model, batch_size, args.target_graph_capacity, [1])
                    args.graph_arenas["target", batch_size] = arena
                    graph_capture[f"target/B{batch_size}"] = {"widths": arena.widths, "seconds": arena.capture_seconds}
    sync(device)
    resident_rom = max(0, torch.cuda.memory_allocated(device) - baseline_allocated) if device.type == "cuda" else 0
    report = {
        "complete": False, "model": str(Path(args.model).absolute()), "rom": str(args.rom.resolve()),
        "dtype": args.dtype, "rom_settings": rom_metadata, "verifier_sha256": verifier_hash,
        "device": str(device), "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "attention_backend": getattr(model.config, "_attn_implementation", None),
        "budget": args.max_new_tokens, "k": args.k, "tree": args.tree,
        "dataset_offset": args.offset_per_dataset,
        "compile_drafter": args.compile_drafter, "repeats": args.repeats, "warmup": args.warmup,
        "target_graph_capture": graph_capture, "target_graph_capacity": args.target_graph_capacity if graph_capture else None,
        "merged_target_mlp": None if not args.merged_layers else {
            "arm": args.merged_mlp, "source_sha256": file_digest(ROOT / "src/merged_mlp.py"),
        },
        "batch_sizes": list(args.batch_size), "sources": data, "rom_residency_bytes": resident_rom,
        "prompt_protocol": ("Frozen downstream instructions and greedy nonthinking chat."
                            if args.chat_tasks else
                            "Prior raw GSM8K and HumanEval prompts. MT-Bench uses nonthinking chat and a shared target turn-one response."),
        "generation_protocol": "Fixed token budget. Target and ROM arms use the same verifier implementation.",
        "ordering": "Alternating target/ROM and ROM/target for identical batches and turns",
        "profiling": "Separate instrumented pairs. Target step excludes prefill. Draft wall time includes the projected head.",
        "memory": "Peak allocator bytes. ROM stays resident in both arms; the target-only figure subtracts measured ROM residency.",
        "pairs": [], "profile_pairs": [], "metrics": [], "first_mismatches": {},
    }
    save_json(args.output, report)
    for suite, rows in suites.items():
        for size in args.batch_size:
            benchmark_suite(model, tokenizer, decode, rom, suite, rows, size, device, args, report)
    report["complete"] = True
    save_json(args.output, report)


if __name__ == "__main__":
    main()

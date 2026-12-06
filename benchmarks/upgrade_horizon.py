"""Paired 128-token public HF/ROM timing on the frozen ICML upgrade cohort."""
from collections import Counter
from itertools import permutations
import argparse
import importlib.metadata
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import torch
from benchmarks import final_public_hf as prior
from benchmarks import paired_rom as p
from benchmarks.downstream import SOURCES, model_files, source_rows, task_id
from benchmarks.run_refined_quality import timing_options
from src.target_graph import TargetGraphArena

OUT = Path("results/icml-upgrade/timing")
DATASETS = ("gsm8k", "humaneval")
PER_TASK, BUDGET, CAPACITY = 32, 128, 640
SELECTION_SEED = 'rom-spec-icml-horizon-191151'
ARMS = ("hf_eager", "hf_graph", "rom_graph")
ROM_WIDTHS = (4, 8, 16, 25, 28, 33, 49)
COHORT_PATH = OUT / "cohort.json"


def load_cohort():
    prior_suites, prior_meta = p.load_suites(DATASETS, None, (1, 4))
    excluded = prior_suites["gsm8k_humaneval"]
    excluded_ids = {r["id"] for r in excluded}
    excluded_text = {r["prompt"].strip() for r in excluded}
    cal = p.DATA / "calibration.jsonl"
    excluded_text.update(json.loads(line)["prompt"].strip() for line in cal.read_text().splitlines() if line.strip())
    rows = []
    eligible = {}
    for dataset in DATASETS:
        field = "question" if dataset == "gsm8k" else "prompt"
        pool = [dict(id=task_id(dataset, i, row), dataset=dataset, prompt=row[field])
                for i, row in enumerate(source_rows(dataset))]
        pool = [r for r in pool if r["id"] not in excluded_ids and r["prompt"].strip() not in excluded_text]
        eligible[dataset] = len(pool)
        subset = sorted(pool, key=lambda r: p.sha256(f"{SELECTION_SEED}/{r['id']}".encode()))[:PER_TASK]
        if len(subset) != PER_TASK or len({r["id"] for r in subset}) != PER_TASK:
            raise ValueError(f"Insufficient unique frozen inputs for {dataset}")
        rows.extend(subset)
    metadata = dict(protocol="icml-fixed-horizon-stage1-v1", seed=SELECTION_SEED,
                    prompts_per_task=PER_TASK, max_new_tokens=BUDGET,
                    eos_stopping=False, graph_capacity=CAPACITY,
                    datasets=list(DATASETS), eligible_counts=eligible,
                    prior_timing_split_sha256=prior_meta["gsm8k_humaneval"]["sha256"],
                    calibration_text_exclusion_sha256=p.file_digest(cal),
                    inputs={dataset: dict(filename=SOURCES[dataset][0], sha256=SOURCES[dataset][2],
                               ids=[r["id"] for r in rows if r["dataset"] == dataset])
                            for dataset in DATASETS},
                    cohort_sha256=p.sha256(json.dumps(rows, sort_keys=True).encode("utf8")),
                    groups={str(b): [[r["id"] for r in rows[i:i+b]]
                                      for i in range(0, len(rows), b)] for b in (1, 4)})
    return rows, metadata


def paired_order(index, b, key):
    """Six Williams orders plus fixed rotations for each task stratum's remainder."""
    per_task = PER_TASK // b
    task, i = divmod(index, per_task)
    rng = random.Random(191151 + 100 * tuple(prior.REFERENCES).index(key) + b)
    labels = list(ARMS)
    rng.shuffle(labels)
    j, position = divmod(i, 6)
    if j < per_task // 6:
        block = list(permutations(labels))
        rng = random.Random(191151 + 10000 * task + 100 * j + b)
        rng.shuffle(block)
        return block[position]
    tail = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 1, 2))
    return tuple(labels[k] for k in tail[task * 2 + position])


def make_generation_config(model, pad, budget=BUDGET):
    # Transformers 5 applies explicit generate keywords after checkpoint defaults.
    # Passing None only in a GenerationConfig would silently restore model EOS.
    options = dict(do_sample=False, num_beams=1, eos_token_id=None, forced_eos_token_id=None,
                   pad_token_id=pad, max_new_tokens=budget, use_cache=True, disable_compile=True,
                   temperature=1.0, top_p=1.0, top_k=50)
    effective, unused = model._prepare_generation_config(None, **options)
    if (unused or effective.eos_token_id is not None or effective.forced_eos_token_id is not None
            or effective.cache_implementation is not None):
        raise ValueError(f"Native HF greedy/no-EOS dynamic-cache configuration not applied: {unused}")
    return options


def measure_hf(model, batch, config, graph=None, replay_graph=True):
    """Native HF driver for Stage 1 and a fresh Stage 2 paired control."""
    ids, mask = batch
    budget = config["max_new_tokens"]
    expected = {"prefill": 1, "decode": budget - 1}
    kwargs = dict(input_ids=ids, attention_mask=mask, **config)
    counts = Counter()
    hook = None

    def count_call(_module, _args, model_kwargs):
        counts["decode" if model_kwargs["input_ids"].shape[1] == 1 else "prefill"] += 1

    if graph is None or not replay_graph:
        hook = model.model.register_forward_pre_hook(count_call, with_kwargs=True)
    try:
        torch.cuda.synchronize(ids.device)
        start = perf_counter()
        if graph is not None:
            graph.reset()
            kwargs["past_key_values"] = graph.cache
        if graph is not None and replay_graph:
            with prior.HFGraphDecode(model, graph) as replay:
                out = model.generate(**kwargs)
            counts = replay.calls
        else:
            out = model.generate(**kwargs)
        torch.cuda.synchronize(ids.device)
        seconds = perf_counter() - start
    finally:
        if hook is not None:
            hook.remove()
    if counts != expected:
        raise ValueError(f"Unexpected native HF model forward counts {counts}")
    if out.shape != (len(ids), ids.shape[1] + budget):
        raise ValueError(f"Unexpected HF generation shape {out.shape}")
    return dict(seconds=seconds, tokens=out[:, ids.shape[1]:].tolist(), **counts)


def choose_settings(key, dest):
    reference = Path(prior.REFERENCES[key])
    base = json.loads(reference.read_text())
    cert = base["rom_settings"]["tree_certificate"]
    policy = json.loads(Path("artifacts/qwen-adaptive-budget-cap16.json").read_text())
    if key != "q8":
        policy.update(rom_sha256=base["rom_settings"]["sha256"],
                      certificate_sha256=cert["sha256"],
                      protected_depth=cert["protected_depth"],
                      prune_ratio=cert["prune_ratio"],
                      selection_report="Qwen 16/28 selector with previously fitted target-specific certificate")
    policy_path = OUT / f"{key}-policy.json"
    p.save_json(policy_path, policy)
    argv = sys.argv
    try:
        flags = timing_options(base)
        sys.argv = [sys.argv[0], *flags, "--output", str(dest),
                    "--adaptive-tree-budget", str(policy_path)]
        args = p.parse_args()
    finally:
        sys.argv = argv
    return args, reference


@torch.inference_mode()
def run(key):
    rows, metadata = load_cohort()
    if json.loads(COHORT_PATH.read_text()) != metadata:
        raise ValueError("Cohort differs from the published freeze")
    dest = OUT / f"{key}.json"
    if dest.exists():
        raise FileExistsError(f"Preserve the previous receipt before retrying {dest}")
    a, reference = choose_settings(key, dest)
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cuda:0")
    print(f"loading {key} from {a.model}", flush=True)
    decode, verifier_hash = p.verifier_decoder(a)
    model, tok = p.load_model(a.model, a.dtype, dev, a.attn_implementation)
    rom, meta = p.load_rom(a, dev)
    cert = p.configure_tree(rom, meta, a, dev)
    pad = p.pad_id_for(tok, p.stop_ids(model, tok))
    config = make_generation_config(model, pad)
    tokenized = [p.group_prompts(tok, [r], pad)[0][0].tolist() for r in rows]
    if min(map(len, tokenized)) <= 1 or max(map(len, tokenized)) + BUDGET + max(ROM_WIDTHS) > CAPACITY:
        raise ValueError("Frozen prompts exceed the shared static cache capacity")
    data = dict(complete=False, key=key, model=a.model, cohort=metadata,
                reference=str(reference), reference_sha256=p.file_digest(reference), model_config_sha256=model_files(a.model),
                rom=meta, verifier_sha256=verifier_hash, dtype=a.dtype,
                attention_backend=a.attn_implementation, budget=BUDGET, capacity=CAPACITY,
                environment=dict(torch=torch.__version__, cuda=torch.version.cuda,
                                 transformers=importlib.metadata.version("transformers"),
                                 gpu=torch.cuda.get_device_name(dev)),
                harness_sha256=p.file_digest(__file__), source_sha256={
                    f: p.file_digest(f) for f in ("benchmarks/final_public_hf.py",
                        "benchmarks/paired_rom.py", "src/target_graph.py")},
                prompts=[dict(id=r["id"], task=r["dataset"], length=len(t),
                              token_ids_sha256=p.sha256(json.dumps(t).encode("utf8")))
                         for r, t in zip(rows, tokenized)], capture={}, warmup={}, pairs=[])
    p.save_json(dest, data)

    for b in (4, 1):
        graph = TargetGraphArena(model, b, CAPACITY, [1])
        romarena = TargetGraphArena(model, b, CAPACITY, ROM_WIDTHS)
        data["capture"][str(b)] = dict(hf_seconds=graph.capture_seconds,
                                      rom_seconds=romarena.capture_seconds, rom_widths=list(ROM_WIDTHS))

        def rom_arm(batch):
            tokens, stats = p.measure(
                model, decode, rom, batch, dev, BUDGET, a.k, True,
                tree_certificate=cert, tree_prune_ratio=a.tree_prune_ratio,
                fixed_shortlist=a.fixed_shortlist, tree_protected_depth=a.tree_protected_depth,
                tree_rank_routing=a.tree_rank_routing, target_graph=romarena)
            return dict(seconds=stats["wall_seconds"], tokens=tokens.tolist(),
                        **{k: v for k, v in stats.items() if k != "wall_seconds"})

        controls = dict(hf_eager=lambda batch: measure_hf(model, batch, config),
                        hf_graph=lambda batch: measure_hf(model, batch, config, graph),
                        rom_graph=rom_arm)
        warmup = []
        # Untimed warmups exercise both tasks and keep compile/capture outside the retained sample.
        for start in (0, PER_TASK):
            batch = tuple(t.to(dev) for t in p.padded(tokenized[start:start+b], pad))
            obs = {arm: controls[arm](batch) for arm in ARMS}
            static = measure_hf(model, batch, config, graph, replay_graph=False)
            expected = obs["hf_graph"]["tokens"]
            if any(g[0] != e[0] for g, e in zip(expected, static["tokens"])):
                raise ValueError("Static eager and CUDA graph used different prefill")
            warmup.append(dict(ids=[r["id"] for r in rows[start:start+b]],
                               wall_seconds={arm: value["seconds"] for arm, value in obs.items()},
                               static_eager_graph_exact=sum(g == e for g, e in zip(expected, static["tokens"])),
                               static_eager_graph_token_matches=sum(x == y for g, e in zip(expected, static["tokens"])
                                                                   for x, y in zip(g, e))))
        data["warmup"][str(b)] = warmup
        p.save_json(dest, data)
        print(f"{key} B{b} warmup complete", flush=True)
        for index, start in enumerate(range(0, len(rows), b)):
            group = rows[start:start+b]
            batch = tuple(t.to(dev) for t in p.padded(tokenized[start:start+b], pad))
            order = paired_order(index, b, key)
            obs = {arm: controls[arm](batch) for arm in order}
            data["pairs"].append(dict(batch=b, group=index, ids=[r["id"] for r in group],
                                      task=group[0]["dataset"], input_lengths=list(map(len, tokenized[start:start+b])),
                                      order=list(order), arms=obs))
            p.save_json(dest, data)
            if (index + 1) % 4 == 0:
                print(f"{key} B{b} {index+1}/{len(rows)//b} paired blocks", flush=True)
        del controls, graph, romarena
        torch.cuda.empty_cache()

    data["complete"] = True
    p.save_json(dest, data)
    print(f"{key} verified {len(data['pairs'])} timing groups written to {dest}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=(*prior.REFERENCES, "freeze"))
    opt = cli.parse_args()
    if opt.model == "freeze":
        OUT.mkdir(parents=True, exist_ok=True)
        _, cohort = load_cohort()
        if COHORT_PATH.exists():
            if json.loads(COHORT_PATH.read_text()) != cohort:
                raise ValueError("Existing cohort freeze differs from current source")
        else:
            p.save_json(COHORT_PATH, cohort)
        print(f"Frozen {cohort['cohort_sha256']} in {COHORT_PATH}", flush=True)
    else:
        run(opt.model)


if __name__ == "__main__":
    main()

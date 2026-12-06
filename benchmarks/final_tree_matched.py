"""Compare certified and uncertified trees at matched physical verifier widths."""

from collections import Counter
from itertools import cycle
import json
from pathlib import Path
import random
import sys

import torch

from benchmarks import final_matched_tree as naive
from benchmarks import paired_rom as p
from benchmarks.final_tree_merge import main as merge
from benchmarks.run_refined_quality import timing_options
from src.target_graph import TargetGraphArena


ROOT = Path("results/final-tree")
GRAPH_WIDTHS = (4, 8, 16, 25, 28, 33, 49)
SOURCES = ("gsm8k", "humaneval")
SEED = 20261203


def width_histogram(records):
    counts = Counter()
    for record in records:
        stats = record["stats"]
        observed = {w: stats.get(f"target_graph_width_{w}_calls", 0) for w in GRAPH_WIDTHS}
        assert sum(observed.values()) == stats["verify_calls"]
        assert sum(w * n for w, n in observed.items()) * record["b"] == stats["verify_scheduled_row_tokens"]
        counts.update({w: n for w, n in observed.items() if n})
    return counts


def balanced_sequence(counts, seed):
    widths = sorted(counts)
    random.Random(seed).shuffle(widths)
    period = sum(counts.values())
    used = Counter()
    sequence = []
    for step in range(1, period + 1):
        width = max(widths, key=lambda w: step * counts[w] - period * used[w])
        sequence.append(width)
        used[width] += 1
    assert used == counts
    return sequence


class WidthReplayArena(TargetGraphArena):
    """Use the donor cap for both the candidate tree and its captured graph."""

    def set_schedule(self, schedule=None):
        self.schedule = schedule
        self.cap = None if schedule is None else next(schedule)
        self.capacity_probe = True

    def width_for(self, needed):
        # The verifier queries the maximum staging width once before prefill.
        if self.capacity_probe or self.cap is None:
            self.capacity_probe = False
            return super().width_for(needed)
        width = self.cap
        assert needed <= width, (needed, width)
        self.cap = next(self.schedule)
        return width


class WidthControl:
    def __init__(self, rom, arena):
        mode, backend = rom._compile_settings
        self.roll = torch.compile(naive._roll_budgeted, mode=mode, backend=backend, fullgraph=True)
        self.caps = {w: torch.tensor(w, device=arena.device) for w in GRAPH_WIDTHS if w <= 28}
        self.arena = arena

    def __call__(self, *args):
        return self.roll(*args, override_cap=self.caps[self.arena.cap])


def donor_schedules(observed, b):
    specs = {}
    for dataset_ix, dataset in enumerate(SOURCES):
        rows = sorted(
            (r for r in observed if r["arm"] == "dynamic" and r["b"] == b and r["dataset"] == dataset),
            key=lambda row: row["i"],
        )
        assert len(rows) == 32 // b
        halves = (rows[:len(rows) // 2], rows[len(rows) // 2:])
        for fold, (eval_rows, donor_rows) in enumerate(zip(halves, reversed(halves))):
            count = width_histogram(donor_rows)
            assert set(count) <= {4, 8, 16, 25, 28}
            seed = SEED + b * 100 + dataset_ix * 2 + fold
            key = f"{b}/{dataset}/{fold}"
            specs[key] = {
                "donor_ids": [id_ for r in donor_rows for id_ in r["ids"]],
                "eval_ids": [id_ for r in eval_rows for id_ in r["ids"]],
                "width_counts": count,
                "seed": seed,
                "sequence": balanced_sequence(count, seed),
            }
            assert len(set(specs[key]["donor_ids"])) == 16
            assert not set(specs[key]["donor_ids"]).intersection(specs[key]["eval_ids"])
    return specs


def main():
    merge()
    observed_path = ROOT / "paired.json"
    observed = json.loads(observed_path.read_text())
    assert observed["complete"]
    base = json.loads(Path("results/certified-tree/tree-budgeted-dynamic16-28-original-b1.json").read_text())
    sys.argv = [
        sys.argv[0], *timing_options(base), "--output", str(ROOT / "matched.json"),
        "--datasets", *SOURCES, "--batch-size", "1", "4", "--limit", "32",
        "--offset-per-dataset", "68", "--max-new-tokens", "32",
    ]
    args = p.parse_args()
    suites, data = p.load_suites(args.datasets, 32, args.batch_size, 68)
    rows = suites["gsm8k_humaneval"]
    assert len(rows) == 64 and data == observed["source"]
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    decode, verifier_hash = p.verifier_decoder(args)
    model, tokenizer = p.load_model(args.model, args.dtype, device, args.attn_implementation)
    rom, meta = p.load_rom(args, device)
    certificate = p.configure_tree(rom, meta, args, device)
    assert meta == observed["settings"] and verifier_hash == observed["verifier"]
    pad = p.pad_id_for(tokenizer, p.stop_ids(model, tokenizer))
    dynamic = rom._compiled_budgeted_tree
    out = {
        "complete": False,
        "settings": meta,
        "source": data,
        "verifier": verifier_hash,
        "script": p.file_digest(Path(__file__)),
        "heuristic": p.file_digest(Path(naive.__file__)),
        "donor_reference_sha256": p.file_digest(observed_path),
        "budget": 32,
        "schedules": {},
        "rows": [],
    }
    for b in args.batch_size:
        arena = WidthReplayArena(model, b, 512, GRAPH_WIDTHS)
        matched = WidthControl(rom, arena)
        specs = donor_schedules(observed["rows"], b)
        out["schedules"].update(specs)
        key_by_id = {id_: key for key, spec in specs.items() for id_ in spec["eval_ids"]}
        # The active width is consumed on each verification pass, including anchor-only passes.
        # Resume each cohort at the phase reached by its preceding measured batch.
        offsets = Counter()
        for i in range(-1, len(rows) // b):
            idx = max(0, i)
            group = rows[idx * b:(idx + 1) * b]
            ids = [r["id"] for r in group]
            key = key_by_id[ids[0]]
            assert all(key_by_id[id_] == key for id_ in ids)
            batch = p.group_prompts(tokenizer, group, pad)
            order = ("dynamic", "matched") if idx % 2 == 0 else ("matched", "dynamic")
            for arm in order:
                is_dynamic = arm == "dynamic"
                if is_dynamic:
                    arena.set_schedule()
                else:
                    sequence = specs[key]["sequence"]
                    start = offsets[key] % len(sequence)
                    arena.set_schedule(cycle(sequence[start:] + sequence[:start]))
                rom._compiled_budgeted_tree = dynamic if is_dynamic else matched
                tokens, stats = p.measure(
                    model, decode, rom, batch, device, out["budget"], args.k, True,
                    tree_certificate=certificate, tree_prune_ratio=args.tree_prune_ratio if is_dynamic else None,
                    fixed_shortlist=args.fixed_shortlist, tree_protected_depth=args.tree_protected_depth,
                    tree_rank_routing=args.tree_rank_routing, target_graph=arena,
                )
                record = {
                    "ids": ids, "donor_schedule": key if not is_dynamic else None,
                    "dataset": group[0]["dataset"], "b": b, "i": i, "arm": arm,
                    "stats": stats, "tokens": tokens.tolist(),
                }
                if not is_dynamic:
                    written = width_histogram([record])
                    expected = Counter(sequence[(start + k) % len(sequence)] for k in range(stats["verify_calls"]))
                    assert written == expected, (key, i, written, expected)
                    if i >= 0:
                        offsets[key] += stats["verify_calls"]
                if i >= 0:
                    out["rows"].append(record)
            p.save_json(args.output, out)
            if i % 8 == 0:
                print("batch", b, i, flush=True)
        rom._compiled_budgeted_tree = dynamic
        del matched, arena
    out["complete"] = True
    p.save_json(args.output, out)

    del rom, certificate, dynamic
    torch.cuda.empty_cache()
    from benchmarks.final_reuse_qwen import expanded_matrix

    expanded_matrix(model, tokenizer)


if __name__ == "__main__":
    with torch.inference_mode():
        main()

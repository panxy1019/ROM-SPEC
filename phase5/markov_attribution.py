"""Localize the compact DSpark acceptance gap on frozen development prefixes."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn.functional import embedding, linear

from benchmarks.paired_rom import file_digest, save_json
from phase4.qualify import sample_ci
from phase5.fit_student import TeacherBank, prepare_components
from phase5.students import Compact, Student
from phase5.teacher_capture import accepted


def propose(base, start, ids, markov_w1, correction):
    output = []
    for i in range(base.size(1)):
        start = ids[(base[:, i] + linear(embedding(start, markov_w1), correction)).argmax(-1)]
        output.append(start)
    return torch.stack(output, dim=-1)


@torch.inference_mode()
def measure(model, bank, windows, official, batch):
    rows = []
    config = model.config
    for begin in torch.arange(len(bank.geometry), device="cuda").split(batch):
        for window in windows:
            known, pos, anchor, offsets, labels, supports, _ = bank.batch(begin, window)
            valid = labels["valid"]
            truth = labels["truth"].long()
            previous = labels["previous"].long()
            original = bank.proposal[begin]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, cache = model.known(known, pos)
                steps = anchor[:, None] + torch.arange(config.steps, device="cuda")
                states = model.parallel(previous[:, 0], steps, cache, pos >= 0)
                base = model.head(states)[..., :-1].contiguous()
                w1 = model.markov_embeddings
                own_weight = model.markov.weight[:-1]
                observed = dict(
                    original=original,
                    learned_markov=propose(base, previous[:, 0], model.ids, w1, own_weight),
                    official_markov=propose(base, previous[:, 0], model.ids, w1, official),
                    no_markov=model.ids[base.argmax(-1)],
                )
                repaired_first = truth[:, :1]
                if config.steps > 1:
                    suffix = propose(base[:, 1:], truth[:, 0], model.ids, w1, own_weight)
                    repaired_first = torch.cat((repaired_first, suffix), dim=1)
                first_token_oracle = accepted(repaired_first, truth, valid).tolist()
                conditioned = embedding(previous, w1)
                forced = dict(
                    original=supports["draft"]["ids"][..., 0].long(),
                    learned_markov=model.ids[(base + linear(conditioned, own_weight)).argmax(-1)],
                    official_markov=model.ids[(base + linear(conditioned, official)).argmax(-1)],
                    no_markov=observed["no_markov"],
                )
            joined = {
                method: (accepted(guess, truth, valid), forced[method].eq(truth) & valid)
                for method, guess in observed.items()
            }
            names = tuple(joined)
            lengths = torch.stack([joined[m][0] for m in names], dim=1).tolist()
            forced_correct = torch.stack([joined[m][1] for m in names], dim=1).tolist()
            metadata = torch.stack((bank.parents[begin], offsets), dim=1).tolist()
            for (parent, offset), covered, n, f, repaired in zip(
                    metadata, valid.tolist(), lengths, forced_correct, first_token_oracle, strict=True):
                rows.append(dict(parent=parent, offset=offset, window=window,
                                 valid=covered, accepted=dict(zip(names, n, strict=True)),
                                 forced_correct=dict(zip(names, f, strict=True)),
                                 first_token_oracle_A=repaired))
    return rows


def first_token_effect(records, original_A, teacher_A):
    by_parent = defaultdict(lambda: [0, 0])
    repaired = 0
    for row in records:
        original = row["accepted"]["learned_markov"]
        oracle = row["first_token_oracle_A"]
        if oracle < original or (original > 0 and oracle != original):
            raise ValueError("Forcing the correct first token changed a previously correct rollout")
        repaired += oracle
        group = by_parent[row["parent"]]
        group[0] += oracle - original
        group[1] += 1
    oracle_A = repaired / len(records)
    gap = teacher_A - original_A
    return dict(A=oracle_A, paired_gain=sample_ci(by_parent, 49813),
                teacher_gap_fraction=(oracle_A - original_A) / gap if gap > 0 else None)


def summarize(rows, depth):
    metrics = {}
    for window in sorted({row["window"] for row in rows}):
        scopes = metrics.setdefault(str(window), {})
        for name, lower, upper in (("all", 0, None), ("late_128", 128, None),
                                   ("late_512", 512, None), ("offset_1024", 1024, 1025)):
            records = [row for row in rows if row["window"] == window
                       and row["offset"] >= lower and (upper is None or row["offset"] < upper)]
            if not records:
                continue
            legal = [sum(row["valid"][i] for row in records) for i in range(depth)]
            cells = {}
            for method in records[0]["accepted"]:
                received = [row["accepted"][method] for row in records]
                a = sum(received) / len(records)
                survival = [sum(value >= i for value in received) for i in range(depth + 1)]
                correct = [sum(row["forced_correct"][method][i] for row in records) for i in range(depth)]
                at_risk = [sum(row["valid"][i] and received[j] >= i for j, row in enumerate(records))
                           for i in range(depth)]
                cells[method] = dict(
                    A=a, first_token_failures=legal[0] - survival[1],
                    prefix_survival=[v / len(records) for v in survival[1:]],
                    conditional_survival=[r / n if n else None for r, n in zip(survival[1:], at_risk)],
                    true_prefix_token_accuracy=[c / n if n else None for c, n in zip(correct, legal)],
                )
            paired = {}
            for control in ("no_markov", "official_markov"):
                by_parent = defaultdict(lambda: [0, 0])
                for row in records:
                    accepted = row["accepted"]
                    group = by_parent[row["parent"]]
                    group[0] += accepted["learned_markov"] - accepted[control]
                    group[1] += 1
                paired[control] = sample_ci(by_parent, 49813)
            scopes[name] = dict(parents=len({row["parent"] for row in records}), anchors=len(records),
                                legal_by_step=legal, arms=cells, learned_markov_minus=paired)
            if "first_token_oracle_A" in records[0]:
                scopes[name]["first_token_oracle"] = first_token_effect(
                    records, cells["learned_markov"]["A"], cells["original"]["A"])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--bank", type=Path, nargs="+", required=True)
    parser.add_argument("--windows", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--split", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--arm", choices=("operator", "learned"), default="operator")
    args = parser.parse_args()
    if args.batch <= 0 or min(args.windows) <= 0 or len(set(args.windows)) != len(args.windows):
        parser.error("Use positive batch and distinct positive context lengths")
    if (args.fit / "status").read_text().strip() != "passed":
        raise ValueError("Use the matched completed development fit")
    evaluation = json.loads((args.fit / "student_fit.json").read_text())
    archives = {}
    bases = set()
    for directory in args.bank:
        capture = json.loads((directory / "teacher_capture.json").read_text())
        digest = capture["reports"][args.split]["sha256"]
        bases.add(capture["head_context_basis_sha256"])
        if file_digest(directory / f"{args.split}-draft-teacher.pt") != digest:
            raise ValueError("The frozen target trajectories changed")
        archives[str(directory)] = digest
    bank = TeacherBank(args.bank, args.split, "cuda")
    if (args.split == "dev" and
            (bank.prompts, len(bank.geometry)) != (evaluation["dev_prompts"], evaluation["dev_anchors"])):
        raise ValueError("Use exactly the fit's same development panel")
    source = args.fit / f"{args.arm}-best.pt"
    recorded = evaluation["arms"][args.arm]
    checkpoint_sha = file_digest(source)
    if checkpoint_sha != recorded["weights_sha256"]:
        raise ValueError("Student weights changed since fitting")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if bases != {checkpoint["context_basis_sha256"]}:
        raise ValueError("The checkpoint and archived observations use different context coordinates")
    config = Student(**checkpoint["config"])
    if config.family != "dspark" or checkpoint["training_history"] not in args.windows:
        raise ValueError("Use the exact parallel student and include its trained window")
    torch.set_float32_matmul_precision("high")
    teacher, embed, markov, _ = prepare_components(config.family)
    if not torch.equal(markov.cpu(), checkpoint["state"]["markov_embeddings"]):
        raise ValueError("Official and compact Markov spaces differ")
    model = Compact(config, checkpoint["state"]["ids"], embed, markov).cuda().eval()
    model.load_state_dict(checkpoint["state"])
    with safe_open(teacher / "model.safetensors", framework="pt", device="cpu") as official:
        weights = official.get_tensor("markov_head.markov_w2.weight")
        weights = weights.index_select(0, model.ids.cpu()).cuda()
    rows = measure(model, bank, args.windows, weights, args.batch)
    results = summarize(rows, config.steps)
    prior = next(row["eval"]["all"]["A"] for row in recorded["curves"] if row["step"] == recorded["best_step"])
    base = results[str(checkpoint["training_history"])]["all"]["arms"]["learned_markov"]["A"]
    out = Path(os.environ["ROM_NEXT_RUN"])
    report = dict(
        checkpoint_sha256=checkpoint_sha, arm=args.arm, split=args.split, recorded_best_A=prior,
        observed_A=base, archives_sha256=archives, window_results=results,
        parent_documents=bank.parent_documents, rows=rows,
        scope="Same observed logical prefixes. Interventions vary compact history visibility or Markov correction. "
              "The first-token oracle substitutes the first target token and free-runs the same compact "
              "Markov correction for the suffix. The full original teacher uses the archived free rollout.",
    )
    if args.split == "dev":
        report["reproduced_A"] = base
    save_json(out / "markov_attribution.json", report)
    for key, scopes in results.items():
        for label, values in scopes.items():
            print(key, label, values["anchors"], {k: round(v["A"], 4) for k, v in values["arms"].items()},
                  flush=True)


if __name__ == "__main__":
    main()

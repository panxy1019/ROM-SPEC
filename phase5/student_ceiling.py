"""Isolate the exact trained draft vocabulary's acceptance ceiling on its recorded development panel."""

import argparse
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase5.teacher_capture import accepted


def development_records(bank, *, eagle=False):
    name = "eagle" if eagle else "draft"
    archive = bank / f"dev-{name}-teacher.pt"
    receipt = bank / ("eagle_capture.json" if eagle else "teacher_capture.json")
    index = "coverage" if eagle else "reports"
    info = json.loads(receipt.read_text(encoding="utf-8"))[index]["dev"]
    observed = file_digest(archive)
    if (bank / "status").read_text().strip() != "passed" or info["sha256"] != observed:
        raise ValueError(f"Changed {name} trajectory archive at {archive}")
    return torch.load(archive, weights_only=True, map_location="cpu", mmap=True), {str(archive): observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--bank", type=Path, nargs="+", required=True)
    parser.add_argument("--eagle", type=Path, nargs="+", help="Official witnesses aligned to the shared banks")
    parser.add_argument("--arm", default="operator")
    args = parser.parse_args()
    if (args.fit / "status").read_text().strip() != "passed":
        raise ValueError("Use a completed fit from the same development panel")
    summary = json.loads((args.fit / "student_fit.json").read_text())
    family = summary["architecture"]["family"]
    if (family == "eagle") != bool(args.eagle) or (args.eagle and len(args.eagle) != len(args.bank)):
        parser.error("Recursive fits require one matched official EAGLE development bank per shared bank")
    path = args.fit / f"{args.arm}-best.pt"
    checkpoint_sha = file_digest(path)
    if checkpoint_sha != summary["arms"][args.arm]["weights_sha256"]:
        raise ValueError("The selected checkpoint changed after the recorded fit")
    ids = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["state"]["ids"].long()
    arm = summary["arms"][args.arm]
    best = next(point for point in arm["curves"] if point["step"] == arm["best_step"])
    rows, teacher_rows, digests = [], [], {}
    for index, bank in enumerate(args.bank):
        shared, measures = development_records(bank)
        digests.update(measures)
        rows.extend(shared)
        if args.eagle:
            official, measures = development_records(args.eagle[index], eagle=True)
            digests.update(measures)
            by_id = {record["id"]: record for record in official}
            if len(by_id) != len(official) or set(by_id) != {row["id"] for row in shared}:
                raise ValueError("EAGLE and the frozen target must share the same requests")
            for row in shared:
                match = by_id[row["id"]]
                if any(not torch.equal(row[key], match[key]) for key in ("anchors", "truth", "valid", "offsets")):
                    raise ValueError(f"Teacher and target disagree on anchor labels for {row['id']}")
                teacher_rows.append(match)
        else:
            teacher_rows.extend(shared)
    if len({row["id"] for row in rows}) != len(rows) or len(rows) != summary["dev_prompts"]:
        raise ValueError("Development prompts do not match the evaluation recorded during training")
    truth = torch.cat([r["truth"] for r in rows]).long()
    valid = torch.cat([r["valid"] for r in rows])
    offsets = torch.cat([r["offsets"] for r in rows])
    prefix = "eagle" if args.eagle else "draft"
    proposal = torch.cat([r[f"{prefix}_proposal"] for r in teacher_rows]).long()
    if len(truth) != summary["dev_anchors"]:
        raise ValueError("Development anchors do not match the recorded evaluation")
    vocab = torch.zeros(151936, dtype=torch.bool)
    vocab[ids] = True
    reachable = vocab[truth] & valid
    ideal = reachable.cumprod(-1).sum(-1)
    original = accepted(proposal, truth, valid)
    covered_teacher = accepted(proposal, truth, reachable)
    support = torch.cat([r[f"{prefix}_forced"]["ids"] for r in teacher_rows]).long()
    covered = vocab[support]
    known = support.gather(-1, covered.int().argmax(-1, keepdim=True)).squeeze(-1)
    restricted = accepted(known.masked_fill(~covered.any(-1), -1), truth, valid)
    report = {}
    scopes = {
        "all": offsets >= 0, "late_128": offsets >= 128,
        "offset_512": offsets == 512, "offset_1024": offsets == 1024,
    }
    for label, mask in scopes.items():
        if not mask.any():
            continue
        measured = best["eval"].get(label, {})
        teacher = float(original[mask].float().mean())
        if measured and abs(teacher - measured["teacher_A"]) > 1e-5:
            raise ValueError("The measured evaluation used a different teacher path")
        legal = valid[mask].sum()
        report[label] = dict(
            anchors=int(mask.sum()), target_token_coverage=float(reachable[mask].sum() / legal),
            exact_student_A=measured.get("A"), teacher_A=teacher,
            teacher_A_when_all_accepted_tokens_covered=float(covered_teacher[mask].float().mean()),
            known_restricted_teacher_A=float(restricted[mask].float().mean()),
            perfect_shortlist_ceiling_A=float(ideal[mask].float().mean()),
        )
    save_json(
        Path(os.environ["ROM_NEXT_RUN"]) / "student_shortlist_ceiling.json",
        dict(
            fit=str(args.fit), family=family, arm=args.arm, step=arm["best_step"], shortlist=len(ids),
            checkpoint_sha256=checkpoint_sha, dev_archive_sha256=digests, scopes=report,
            scope="The ceiling uses the observed target token membership alone. The restricted teacher "
                  "check uses the recorded top support under the correct previous token until its first mismatch.",
        ),
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

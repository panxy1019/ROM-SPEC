"""Replay the measured DSpark development prefixes with both exported encoder layouts."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
from transformers import AutoModelForCausalLM

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture
from phase4.dev_panel import load as sealed_panel
from phase4.horizon_report import align, index, runtime
from phase4.qualify import sample_ci
from phase4.teacher_bank import to_basis_device
from phase5.fit_student import prepare_components
from phase5.students import Compact, Student
from phase5.teacher_capture import (LAYERS, PHASE4, TARGET, accepted, observation_row,
                                    official_dspark, target_replay)


def exact_inputs(panel, native, compact, official):
    reference, baseline, _ = index(native)
    if reference["workload_role"] != "development" or reference["inputs_sha256"] != file_digest(panel):
        raise ValueError("Replay requires the immutable development service panel")
    rivals = [index(path) for path in (compact, official)]
    if any(runtime(p) != runtime(reference) or cases.keys() != baseline.keys() for p, cases, _ in rivals):
        raise ValueError("The real verifier runs are not paired")
    sealed_panel(panel)
    prompts = {row["id"]: row for row in json.loads(panel.read_text())["selection"]}
    sources = []
    for key, case in sorted(baseline.items()):
        if key[:3] != (1, 128, 0):
            continue
        if len(case["rows"]) != 1:
            raise ValueError("Expected an independent one-request measurement")
        request, output = case["input_and_length"][0], case["rows"][0]
        original = prompts[request["problem"]]
        tokens = output["output_ids"]
        if len(tokens) != 128 or request["input_ids"] != original["input_ids"]:
            raise ValueError("The observed serving trajectory differs from its pinned input or horizon")
        online = {}
        for name, (_, other, _) in zip(("compact", "official"), rivals, strict=True):
            row = other[key]
            matched, _ = align(row, case)
            online[name] = dict(A=row["accepted_drafts"], slots=row["verification_row_passes"],
                                exact=bool(matched))
        sources.append(dict(id=request["problem"], domain=original["domain"],
                            document=original["group"], split="dev", online=online,
                            prior_output=original["continuation_offset"], input_ids=request["input_ids"],
                            output_ids=tokens, consumed=request["input_ids"] + tokens[:-1]))
    if len(sources) != len(prompts) or len({row["document"] for row in sources}) != len(sources):
        raise ValueError("One actual horizon per independently selected development document is required")
    return sources


def load_student(checkpoint, encoder, export):
    receipt = json.loads((export / "p5_export.json").read_text())
    if (receipt["checkpoint_sha256"] != file_digest(checkpoint)
            or receipt["weight_sha256"] != file_digest(export / "model.safetensors")
            or receipt["context_basis_sha256"] != file_digest(encoder)):
        raise ValueError("The student, context basis and actual deployed export must match")
    source = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    config = Student(**source["config"])
    if config.family != "dspark" or source["context_basis_sha256"] != receipt["context_basis_sha256"]:
        raise ValueError("Mismatched compact DSpark source weights")
    _, embedding, markov, _ = prepare_components("dspark")
    model = Compact(config, source["state"]["ids"], embedding, markov).cuda().eval()
    model.load_state_dict(source["state"])
    with safe_open(str(export / "model.safetensors"), framework="pt", device="cpu") as tensors:
        weight, bias = tensors.get_tensor("fc.weight"), tensors.get_tensor("fc.bias")
    folded = torch.nn.Linear(weight.shape[1], weight.shape[0], device="cuda", dtype=weight.dtype)
    folded.weight.copy_(weight)
    folded.bias.copy_(bias)
    return model, folded, source["training_history"], receipt


def compare(model, observation, unprojected, source, history, folded):
    anchors = observation["anchors"].cuda()
    positions = anchors[:, None] + torch.arange(-history, 0, device="cuda")[None]
    index_rows = positions.clamp_min(0)
    first = observation["previous"][:, 0].long().cuda()
    truth, valid = (observation[key].cuda() for key in ("truth", "valid"))
    original = model.context
    proposals = []
    for layer, context in ((original, observation["context"].flatten(1).cuda()), (folded, unprojected)):
        model.context = layer
        with torch.autocast("cuda", dtype=torch.bfloat16):
            proposals.append(model.propose(context[index_rows], positions.clamp_min(-1), anchors, first))
    model.context = original
    a, b = (accepted(p, truth, valid).cpu().tolist() for p in proposals)
    target = accepted(observation["draft_proposal"].cuda(), truth, valid).cpu().tolist()
    match = proposals[0].eq(proposals[1]).all(-1).cpu().tolist()
    return dict(id=source["id"], document=source["document"], prior_output=source["prior_output"],
                anchor_offsets=observation["offsets"].tolist(), factorized=a, folded=b, official=target,
                exact_folded_proposal=match, aligned=int(observation["aligned"].sum()),
                valid=int(observation["valid"].sum()), online=source["online"])


def summarise(rows):
    evidence = {}
    for offset in (0, 256):
        part = [row for row in rows if row["prior_output"] == offset]
        total = sum(len(row["factorized"]) for row in part)
        effects = {row["document"]: (sum(row["folded"]) - sum(row["factorized"]), len(row["folded"]))
                   for row in part}
        engine = {}
        for method in ("compact", "official"):
            observed = [row["online"][method] for row in part]
            engine[method] = dict(A=sum(x["A"] for x in observed) / sum(x["slots"] for x in observed),
                                  exact_sequences=sum(x["exact"] for x in observed))
        evidence[str(offset)] = dict(prompts=len(part), anchors=total,
            open_loop={key: sum(sum(row[key]) for row in part) / total
                       for key in ("factorized", "folded", "official")},
            folded_minus_factorized=sample_ci(effects, 55188 + offset),
            exact_proposal_agreement=sum(sum(row["exact_folded_proposal"]) for row in part) / total,
            replay_target_agreement=sum(row["aligned"] for row in part) / sum(row["valid"] for row in part),
            closed_loop=engine)
    return evidence


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "native", "compact", "official", "checkpoint", "encoder", "export"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    prompts = exact_inputs(args.panel, args.native, args.compact, args.official)
    actual_export = index(args.compact)[0]["phase5_dspark_student"]
    model, folded, history, receipt = load_student(args.checkpoint, args.encoder, args.export)
    if receipt != actual_export:
        raise ValueError("Replay model differs from the timed compact student")
    maps = torch.load(args.encoder, map_location="cpu", weights_only=True)
    if tuple(maps["layers"]) != LAYERS:
        raise ValueError("Target-layer capture changed")
    basis = to_basis_device(torch.load(PHASE4 / "basis.pt", map_location="cpu", mmap=True, weights_only=True), "cuda")
    maps = [{name: value.cuda() for name, value in m.items()} for m in maps["context_maps"]]
    torch.set_float32_matmul_precision("high")
    target = AutoModelForCausalLM.from_pretrained(TARGET, local_files_only=True, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").eval().cuda()
    capture = Capture(target, None, LAYERS)
    teacher = official_dspark()
    rows = []
    try:
        for start in range(0, len(prompts), 4):
            for source, final, layers in target_replay(capture, prompts[start:start + 4], 151643):
                record, _, _ = observation_row(teacher, target, source, final, layers, maps, basis,
                                               top=64, keep_states=False)
                rows.append(compare(model, record, torch.cat(layers, dim=-1), source, history, folded))
            print(f"{len(rows)} real development prefixes replayed", flush=True)
    finally:
        capture.close()
    result = summarise(rows)
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "serving_prefix_replay.json", dict(
        scopes=result, records=rows, checkpoint_sha256=receipt["checkpoint_sha256"],
        export_sha256=receipt["weight_sha256"],
        source_sha256={name: file_digest(getattr(args, name) / "horizon_results.json")
                       for name in ("native", "compact", "official")},
        scope="Observed Native development prefixes at offsets 0, 12 and 32 within each fixed suffix. "
              "Open-loop arms share all prefixes, target supervision and student weights. The deployed "
              "folded encoder is the single isolated change. Closed-loop engine acceptance is descriptive."))
    print(result, flush=True)


if __name__ == "__main__":
    main()

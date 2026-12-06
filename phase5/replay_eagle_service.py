"""Reproduce recursive draft geometry on observed Native serving prefixes."""

import argparse
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture
from phase4.draft import beam
from phase4.horizon_report import index
from phase4.latent_kv import KV
from phase4.qualify import sample_ci
from phase5.context_calibration import eagle_chain
from phase5.eagle_capture import REVISION, WEIGHTS, official_eagle
from phase5.eagle_check import live_pairs
from phase5.eagle_serving import Recursion
from phase5.replay_dspark_service import exact_inputs
from phase5.reproject_context import coordinates
from phase5.students import Compact, Student
from phase5.teacher_capture import LAYERS, TARGET, accepted, anchor_geometry, target_replay


def scores(student, tree, teacher, target_head, source, final, layers, context, depth):
    device = final.device
    offsets, anchors, valid, previous, truth = anchor_geometry(source, device)
    full = torch.tensor(source["input_ids"] + source["output_ids"], device=device)
    projected = coordinates(layers, context).flatten(1)
    position = anchors[:, None] + torch.arange(-tree.arch.history, 0, device=device)
    historical = projected[position.clamp_min(0)]
    absolute = position.clamp_min(-1)
    tokens = full[(position + 1).clamp_min(0)]
    known = previous[:, 0].long()
    trained = student.propose(historical, absolute, anchors, known, tokens)

    # The verifier only writes the shifted feature/token pair once both were consumed.
    cache = live_pairs(student, historical[:, :-1], absolute[:, :-1], tokens[:, :-1])
    cache = KV(cache.key, cache.value, cache.position.masked_fill(absolute[:, :-1] < 0, -1))
    seed = student.root(student.fuse(historical[:, -1]))
    packed = beam(tree, seed, known, anchors - 1, cache, anchors.new_full(anchors.shape, depth),
                  depth=depth, lanes=1)

    positions = (anchors[:, None] + torch.arange(depth, device=device)).clamp_max(len(final) - 1)
    target_winner = target_head(final[positions]).argmax(-1)
    official = eagle_chain(teacher, torch.cat(layers, dim=-1)[None], source, anchors, truth)
    methods = dict(training=trained[:, :depth], serving_geometry=packed[:, :depth],
                   official=official[:, :depth])
    truth, valid = truth[:, :depth], valid[:, :depth]
    values = {name: accepted(pred, truth, valid).tolist() for name, pred in methods.items()}
    identical = methods["training"].eq(methods["serving_geometry"]).all(-1).tolist()
    replay_agreement = (target_winner.eq(truth) & valid).sum(1).tolist()
    supported = valid.sum(1).tolist()
    return [
        dict(id=source["id"], document=source["document"], prior_output=source["prior_output"],
             anchor_offset=offset, accepted={name: series[i] for name, series in values.items()},
             identical_compact_proposals=identical[i], replay_agreement=replay_agreement[i],
             valid=supported[i])
        for i, offset in enumerate(offsets)
    ]


def report(cases, prompts):
    results = {}
    for before in (0,256):
        group = [r for r in cases if r["prior_output"] == before]
        by_document = {}
        for row in group:
            values = row["accepted"]
            totals = by_document.setdefault(row["document"],[0,0])
            totals[0] += values["serving_geometry"] - values["training"]
            totals[1] += 1
        observed = [p["online"] for p in prompts if p["prior_output"] == before]
        if len(by_document) != len(observed) or not group:
            raise ValueError(f"Missing paired replay rows at prior output {before}")
        results[str(before)] = dict(
            documents=len(by_document), anchors=len(group),
            A={key: sum(r["accepted"][key] for r in group) / len(group) for key in group[0]["accepted"]},
            compact_geometry_minus_training=sample_ci(by_document, seed=53179 + before, replicates=6000),
            proposal_sequence_matches=sum(r["identical_compact_proposals"] for r in group),
            target_replay_agreement=sum(r["replay_agreement"] for r in group) / sum(r["valid"] for r in group),
            closed_loop_A={name: sum(o[name]["A"] for o in observed) / sum(o[name]["slots"] for o in observed)
                           for name in ("compact", "official")},
        )
    return results


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in ("panel","native","compact","official","checkpoint","encoder"):
        parser.add_argument(f"--{mode}",required=True,type=Path)
    args = parser.parse_args()
    prompts = exact_inputs(args.panel,args.native,args.compact,args.official)
    compact = index(args.compact)[0]["phase5_eagle_student"]
    official = index(args.official)[0]["phase5_eagle_official"]
    axes = [3,1,4]
    if compact["tree"] != axes or official["tree"] != axes or not compact["architecture"]["eagle_shifted"]:
        raise ValueError("The frozen live arms must use the same depth-three chain and shifted student")
    if (official["weights_sha256"], official["revision"]) != (WEIGHTS, REVISION):
        raise ValueError("The measured official arm must use the pinned DeepSpec teacher")
    checkpoint_sha = file_digest(args.checkpoint)
    basis_sha = file_digest(args.encoder)
    trained = torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=True)
    if compact["checkpoint_sha256"] != checkpoint_sha or (
        compact["basis_sha256"] != basis_sha or trained["context_basis_sha256"] != basis_sha
        or trained["config"] != compact["architecture"] or trained["training_history"] != compact["history"]
    ):
        raise ValueError("The exact measured trained model and context coordinates are required")
    mapping = torch.load(args.encoder,map_location="cpu",mmap=True,weights_only=True)
    if tuple(mapping["layers"]) != LAYERS:
        raise ValueError("Unexpected feature layers")
    context = [(m["mean"].cuda(),m["basis"].cuda()) for m in mapping["context_maps"]]
    torch.set_float32_matmul_precision("high")
    target = AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,
                dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    capture = Capture(target,None,LAYERS)
    teacher = official_eagle()
    model = Compact(Student(**trained["config"]),trained["state"]["ids"],
                    target.get_input_embeddings().weight.detach()).eval()
    freq = model.frequency
    model.load_state_dict(trained["state"])
    model.to(dtype=torch.bfloat16,device="cuda")
    model.frequency = freq.cuda()
    tree = Recursion(model,trained["training_history"]).eval()
    cases = []
    try:
        for first in range(0,len(prompts),4):
            for source, final, layers in target_replay(capture, prompts[first:first + 4], 151643):
                cases.extend(scores(model, tree, teacher, target.lm_head, source, final, layers, context, axes[0]))
            print(f"{min(first + 4, len(prompts))} real development prefixes replayed", flush=True)
    finally:
        capture.close()
    output = report(cases, prompts)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"eagle_serving_prefix_replay.json",dict(
        effects=output, records=cases, checkpoint_sha256=checkpoint_sha, context_basis_sha256=basis_sha,
        official_weights_sha256=WEIGHTS, official_revision=REVISION,
        inputs={name:file_digest(getattr(args,name)/"horizon_results.json")
                for name in ("native","compact","official")},
        scope="Measured Native client paths are held fixed. We compare the compact training-style "
              "recurrence and the actual SGLang proposal geometry with the reconstructed verified KV, "
              "and the immutable official teacher at the same maximum possible accepted depth.",
    ))
    print(output,flush=True)


if __name__=="__main__":
    main()

"""Replay actual BF16 singleton and ROM paths at the earliest reported divergence."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.paired_rom import load_model, save_json, source_module


def observe(model, decode_module, ids, mask, budget, target_step, row, compare_ids, **options):
    lengths = [1] * len(ids)
    pending = []
    last_head = None
    observed = None
    verify_calls = 0
    original = decode_module._follow
    compare = ids.new_tensor(compare_ids)

    def capture(_module, _args, logits):
        nonlocal pending, last_head, verify_calls
        if logits.ndim == 3:
            pending = [r for r, used in enumerate(lengths) if used < budget]
            verify_calls += 1
            # Only copy results for a call that can contain the selected decision.
            if row in pending and lengths[row] <= target_step < lengths[row] + logits.shape[1]:
                chosen = logits[row].detach()
                values, indices = chosen.topk(2, dim=-1)
                relevant = chosen.index_select(-1, compare)
                last_head = (values.float().cpu(), indices.cpu(), relevant.float().cpu(), logits.shape[1])
            else:
                last_head = None

    def follow(plan, predictions, remaining, eos):
        nonlocal observed
        r = pending.pop(0)
        result = original(plan, predictions, remaining, eos)
        emitted, nodes = result[:2]
        start = lengths[r]
        if r == row and start <= target_step < start + len(emitted):
            if last_head is None:
                raise AssertionError("the projected decisions missed the selected step")
            values, indices, relevant, width = last_head
            step = target_step - start
            node = nodes[step]
            observed = {
                "verify_call": verify_calls,
                "physical_query_width": width,
                "query_node": node,
                "matched_steps_before_this_call": start,
                "plan_tokens": plan.tokens,
                "plan_parents": plan.parents,
                "using_input_node_path": nodes[:step + 1],
                "token": emitted[step],
                "top_ids": indices[node].tolist(),
                "top_logits": values[node].tolist(),
                "margin": float(values[node, 0] - values[node, 1]),
                "recorded_pair_logits": relevant[node].tolist(),
            }
        lengths[r] += len(emitted)
        return result

    handle = model.lm_head.register_forward_hook(capture)
    try:
        with patch.object(decode_module, "_follow", follow):
            tokens, _ = decode_module.decode(model, ids, mask, budget, **options)
    finally:
        handle.remove()
    return tokens.cpu(), observed


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frozen-source-dir", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    values = [json.loads(path.read_text()) for path in args.report]
    first = values[0]
    device = torch.device(args.device)
    model, _ = load_model(first["model"], first["dtype"], device, first["attention_backend"])
    verify, source = source_module("verify", args.frozen_source_dir)
    module, _ = source_module("rom", args.frozen_source_dir)
    output = []
    for path, report in zip(args.report, values):
        if report["model"] != first["model"] or report["dtype"] != first["dtype"]:
            raise ValueError("all reports must use the same checkpoint and dtype")
        settings = report["rom_settings"]
        rom = module.ROMSpec.load(report["rom"], device=device, dtype=getattr(torch, settings["dtype"]))
        gate = settings["gate"]
        if gate == "calibrated":
            gate = True
        for label, mismatch in report["first_mismatches"].items():
            ids = torch.tensor(mismatch["batch_input_ids"], dtype=torch.long, device=device)
            mask = torch.tensor(mismatch["batch_attention_mask"], dtype=torch.long, device=device)
            compare = [mismatch["target_token_id"], mismatch["rom_token_id"]]
            row = mismatch["row"]
            step = mismatch["step"]
            size = settings["shortlist_requested_size"]
            shortlist = rom.shortlist_ids(ids[mask.bool()], size=size) if size else None
            baseline, control = observe(model, verify, ids, mask, report["budget"], step, row, compare)
            drafted, tested = observe(
                model, verify, ids, mask, report["budget"], step, row, compare,
                rom=rom, k=settings["k"], tree=settings["tree"], gate=gate,
                adaptive=settings["adaptive"], shortlist=shortlist,
            )
            differs = (baseline[row] != drafted[row]).nonzero().flatten()
            first_step = int(differs[0]) if len(differs) else None
            output.append({
                "report": str(path),
                "label": label,
                "id": mismatch["prompt_id"],
                "batch": len(ids),
                "step": step,
                "first_observed_differing_step": first_step,
                "reported_ids": compare,
                "recorded_pair_reproduced": first_step == step and [int(baseline[row, step]), int(drafted[row, step])] == compare,
                "singleton": control,
                "block": tested,
            })
            save_json(args.output, {"complete": False, "verifier_sha256": source, "cases": output})
            print(label, first_step, control["margin"], tested["margin"], flush=True)
    save_json(args.output, {"complete": True, "verifier_sha256": source, "cases": output})


if __name__ == "__main__":
    main()

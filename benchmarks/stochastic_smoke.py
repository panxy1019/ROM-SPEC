"""Couple singleton and tree sampling on four pinned held-out prompts."""
import argparse
from pathlib import Path

import torch

from benchmarks.paired_rom import group_prompts, load_model, load_suites, pad_id_for, save_json, stop_ids
from src.rom import ROMSpec
from src.verify import decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    suites, metadata = load_suites(("gsm8k", "humaneval"), 2, (1,))
    rows = suites["gsm8k_humaneval"]
    assert len(rows) == 4
    print(f"Loading {args.model} on {torch.cuda.get_device_name(device)}", flush=True)
    model, tokenizer = load_model(args.model, "bfloat16", device, "sdpa")
    rom = ROMSpec.load(args.rom, device=device, dtype=torch.float32)
    rom.config.update(tree_beam=4, tree_depth=6, tree_branch_margin=0.5)
    padded = group_prompts(tokenizer, rows, pad_id_for(tokenizer, stop_ids(model, tokenizer)))
    ids, mask = (value.to(device) for value in padded)
    budget, seed = 16, 20261202
    rng = torch.Generator().manual_seed(seed)
    uniforms = torch.rand((len(ids), budget), generator=rng, dtype=torch.float64).to(device)

    print("Sampling singleton target", flush=True)
    target, target_stats = decode(model, ids, mask, budget, sampling_uniforms=uniforms)
    print("Sampling target with staged beam children", flush=True)
    verified, tree_stats = decode(
        model, ids, mask, budget, rom, k=6, tree=True, sampling_uniforms=uniforms,
    )
    target, verified = target.cpu(), verified.cpu()
    equal = target.eq(verified)
    mismatch = None
    if not equal.all():
        row, position = min((~equal).nonzero().tolist(), key=lambda pair: (pair[1], pair[0]))
        mismatch = {
            "prompt_id": rows[row]["id"], "row": row, "output_position": position,
            "singleton_token": int(target[row, position]), "tree_token": int(verified[row, position]),
        }
    report = {
        "model": str(args.model), "rom": str(args.rom), "device": str(device),
        "gpu": torch.cuda.get_device_name(device), "dtype": "bfloat16",
        "seed": seed, "budget": budget, "dataset": metadata["gsm8k_humaneval"],
        "matching_tokens": int(equal.sum()), "total_tokens": equal.numel(),
        "matching_sequences": int(equal.all(dim=1).sum()), "total_sequences": len(ids),
        "first_mismatch": mismatch, "singleton_tokens": target.tolist(), "tree_tokens": verified.tolist(),
        "singleton_verify_calls": target_stats["verify_calls"], "tree_verify_calls": tree_stats["verify_calls"],
        "matched_draft": tree_stats["matched_draft"],
    }
    save_json(args.output, report)
    print(
        f"{report['matching_sequences']}/4 coupled sequences and "
        f"{report['matching_tokens']}/64 tokens matched", flush=True,
    )


if __name__ == "__main__":
    main()

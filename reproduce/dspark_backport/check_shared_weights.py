"""Check the official draft embedding and LM head against the frozen target tensors."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def model_tensors(model_directory):
    index = model_directory / "model.safetensors.index.json"
    if index.is_file():
        table = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return {key: model_directory / file_name for key, file_name in table.items()}
    model = model_directory / "model.safetensors"
    with safe_open(model, framework="pt", device="cpu") as weights:
        return dict.fromkeys(weights.keys(), model)


def compare(target, draft):
    target_sources = model_tensors(target)
    draft_sources = model_tensors(draft)
    for target_key, draft_key in (
        ("model.embed_tokens.weight", "embed_tokens.weight"),
        ("lm_head.weight", "lm_head.weight"),
    ):
        with (
            safe_open(target_sources[target_key], framework="pt", device="cpu") as target_file,
            safe_open(draft_sources[draft_key], framework="pt", device="cpu") as draft_file,
        ):
            target_rows = target_file.get_slice(target_key)
            draft_rows = draft_file.get_slice(draft_key)
            shape = target_rows.get_shape()
            if shape != draft_rows.get_shape():
                raise ValueError(f"Shared DSpark tensor shape mismatch for {target_key}.")
            for start in range(0, shape[0], 2048):
                left = target_rows[start : start + 2048]
                right = draft_rows[start : start + 2048]
                if left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16:
                    raise ValueError(f"Expected the shared DSpark tensor {target_key} to be BF16.")
                if not torch.equal(left.view(torch.int16), right.view(torch.int16)):
                    raise ValueError(
                        f"Shared DSpark tensor {target_key} differs at rows {start}–{start + len(left) - 1}."
                    )
            print(f"{target_key}: identical BF16 storage across {shape[0]} rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    args = parser.parse_args()
    compare(args.target, args.draft)

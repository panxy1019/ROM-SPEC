"""Project cached training trajectories into a fused final/middle POD basis."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.scale_data import make_examples
from src.rom import ROMSpec


@torch.inference_mode()
def replay(model, tokenizer, rom, bank, examples, chunk, batch_size):
    ids, counts = bank["seq"].unique_consecutive(return_counts=True)
    start = 1200 * chunk
    if ids.tolist() != list(range(start, start + len(examples))):
        raise ValueError("Cached inputs do not correspond to the declared training shard")
    segments = bank["token"].split(counts.tolist())
    projected = []
    for first in range(0, len(examples), batch_size):
        group = examples[first:first + batch_size]
        inputs, lengths = [], []
        for j, (kind, prompt, _) in enumerate(group):
            # The reference bank originally grouped sixteen training examples.
            reference_lane = (first + j) % 16
            if kind == "gsm-train":
                if reference_lane % 3 == 0:
                    prompt = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}], tokenize=False,
                        add_generation_prompt=True, enable_thinking=False,
                    )
                else:
                    prompt += "\n"
            prefix = tokenizer.encode(prompt, add_special_tokens=True)[-192:]
            recorded = segments[first + j].tolist()
            if not prefix or not recorded or prefix[-1] != recorded[0]:
                raise ValueError(f"Cached and reconstructed anchor differ at training index {start + first + j}")
            inputs.append(prefix + recorded[1:])
            lengths.append(len(recorded))
        encoded = tokenizer.pad({"input_ids": inputs}, return_tensors="pt").to(model.device)
        positions = (encoded.attention_mask.cumsum(1) - 1).clamp_min(0)
        states = model.model(**encoded, position_ids=positions, use_cache=False, output_hidden_states=True)
        middle = states.hidden_states[model.config.num_hidden_layers // 2]
        final = states.last_hidden_state
        for i, length in enumerate(lengths):
            projected.append(rom.encode(final[i, -length:], middle[i, -length:]).half().cpu())
        if first % 160 == 0:
            print(f"Replayed {first + len(group)}/{len(examples)} training trajectories", flush=True)
    z = torch.cat(projected)
    if len(z) != len(bank["token"]) or not torch.isfinite(z).all():
        raise ValueError("Fused projections do not match the cached training rows")
    return {**bank, "z": z}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunk", type=int, choices=range(4), required=True)
    p.add_argument("--rom", type=Path, default=Path("artifacts/qwen-fused-r256.pt"))
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-8B"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    rom = ROMSpec.load(args.rom, device="cuda", dtype=torch.float32)
    if not rom.requires_middle or Path(rom.config["target_model"]).resolve() != args.model.resolve():
        raise ValueError("Expected a fused ROM for the specified frozen checkpoint")
    bank = torch.load(f"artifacts/qwen-extra-{args.chunk}.pt", map_location="cpu", weights_only=True)
    examples = make_examples()[1200 * args.chunk:1200 * (args.chunk + 1)]
    output = replay(model, tokenizer, rom, bank, examples, args.chunk, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, prefix=f".{args.output.name}.", delete=False) as temp:
        name = Path(temp.name)
        try:
            torch.save(output, temp)
            temp.close()
            name.replace(args.output)
        finally:
            name.unlink(missing_ok=True)
    print(f"Saved {len(output['z'])} fused projected training rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()

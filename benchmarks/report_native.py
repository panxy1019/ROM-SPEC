"""Check the static-cache target arm against native greedy generation on the same prompts."""

import argparse
from pathlib import Path

from benchmarks.downstream import DATASETS, expected_batches, prompts_only, select_device
from benchmarks.paired_rom import chat_ids, load_model, pad_id_for, padded, save_json, source_module, stop_ids


def truncate_at_eos(tokens, eos_ids):
    for index, token in enumerate(tokens):
        if token in eos_ids:
            return tokens[:index + 1]
    return tokens


def compare(model, decode, batch, eos_ids, pad_id, budget):
    import torch
    from transformers import GenerationConfig

    ids, mask = batch
    configuration = GenerationConfig(
        max_new_tokens=budget, do_sample=False, num_beams=1, use_cache=True,
        cache_implementation="static", eos_token_id=eos_ids, pad_token_id=pad_id,
        bos_token_id=model.generation_config.bos_token_id,
    )
    if hasattr(configuration, "disable_compile"):
        configuration.disable_compile = True
    with torch.inference_mode():
        native = model.generate(input_ids=ids, attention_mask=mask, generation_config=configuration)
        candidate, stats = decode(
            model, ids, mask, budget, eos_token_id=eos_ids, pad_token_id=pad_id,
        )
    reference = [truncate_at_eos(row, eos_ids) for row in native[:, ids.shape[1]:].cpu().tolist()]
    observed = [row[:length] for row, length in zip(candidate.cpu().tolist(), stats["lengths"])]
    return reference, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--limit-per-dataset", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--attn-implementation")
    parser.add_argument("--frozen-source-dir", type=Path)
    args = parser.parse_args()
    if min(args.limit_per_dataset, args.max_new_tokens) < 1:
        parser.error("Both limits must be positive")
    module, verifier_sha256 = source_module("verify", args.frozen_source_dir)
    decode = module.decode

    device = select_device(args.device)
    model, tokenizer = load_model(args.model, args.dtype, device, args.attn_implementation)
    eos = stop_ids(model, tokenizer)
    pad = pad_id_for(tokenizer, eos)
    tasks = {dataset: prompts_only(dataset, args.limit_per_dataset) for dataset in args.datasets}
    checks = []
    for dataset, start, group in expected_batches(tasks, 4):
        tokenized = [chat_ids(tokenizer, [{"role": "user", "content": text}]) for _, text in group]
        batch = tuple(t.to(device) for t in padded(tokenized, pad))
        native, target = compare(model, decode, batch, eos, pad, args.max_new_tokens)
        for index, ((identifier, _), reference, candidate) in enumerate(zip(group, native, target)):
            checks.append({
                "dataset": dataset, "id": identifier, "batch_start": start, "batch_size": len(group),
                "prompt_tokens": len(tokenized[index]),
                "exact": reference == candidate,
                "native_eos": bool(reference and reference[-1] in eos),
                "target_eos": bool(candidate and candidate[-1] in eos),
                "native_token_ids": reference, "target_token_ids": candidate,
            })
    save_json(args.output, {
        "model": str(Path(args.model).absolute()), "device": str(device), "dtype": args.dtype,
        "verifier_sha256": verifier_sha256,
        "attention_backend": getattr(model.config, "_attn_implementation", None),
        "protocol": "Identical nonthinking chat prompts, left padding, greedy native static cache, real EOS",
        "max_new_tokens": args.max_new_tokens, "eos_ids": eos,
        "examples": len(checks), "exact_sequences": sum(item["exact"] for item in checks),
        "native_eos_cases": sum(item["native_eos"] for item in checks),
        "target_eos_cases": sum(item["target_eos"] for item in checks),
        "per_example": checks,
    })
    print(f"{sum(item['exact'] for item in checks)}/{len(checks)} native/target exact sequences")


if __name__ == "__main__":
    main()

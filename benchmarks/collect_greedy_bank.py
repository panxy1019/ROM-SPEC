"""Collect on-policy target trajectories from disjoint GSM8K and MBPP training IDs."""

import argparse
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from benchmarks.collect import corpus
from benchmarks.paired_rom import chat_ids, file_digest, load_model, padded, project_output, save_json, stop_ids
from src.rom import ROMSpec


def training_rows(count, offset):
    math = [json.loads(line) for line in Path("data/prior/raw/gsm8k_train.jsonl").read_text().splitlines()]
    random.Random(7921).shuffle(math)
    first = 2640 + offset
    numbers = [
        (f"gsm8k-train-{index}", row["question"], "math")
        for index, row in enumerate(math[first:first + count], start=first)
    ]
    used = {identifier for identifier, *_ in corpus()}
    code = [json.loads(line) for line in Path("data/mbpp.jsonl").read_text().splitlines()]
    programs = [
        (f"mbpp-{row['task_id']}", row["text"], "code")
        for row in code if 601 <= row["task_id"] <= 974 and f"mbpp-{row['task_id']}" not in used
    ]
    programs = programs[offset:offset + count]
    if len(numbers) != count or len(programs) != count:
        raise ValueError("Requested more disjoint examples than available in the train sources")
    rows = [row for pair in zip(numbers, programs) for row in pair]
    if len({key for key, _, _ in rows}) != len(rows):
        raise ValueError("The continuation bank cannot repeat a training problem")
    return rows


@torch.inference_mode()
def collect(model, tokenizer, rom, rows, batch_size, budget):
    work = {key: [] for key in ("z", "token", "greedy", "seq")}
    meta = []
    eos = set(stop_ids(model, tokenizer))
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    for start in range(0, len(rows), batch_size):
        group = rows[start:start + batch_size]
        prompts = []
        for index, (_, question, domain) in enumerate(group, start=start):
            cue = "\nShow the reasoning and put the final answer on a #### line." if domain == "math" else (
                "\nReturn the Python source code."
            )
            prompt = question + cue
            if index // 2 % 2 == 0:
                ids = chat_ids(tokenizer, [{"role": "user", "content": prompt}])
            else:
                ids = tokenizer.encode(prompt + "\n", add_special_tokens=True)
            prompts.append(ids[-192:])
        inputs, mask = (t.cuda() for t in padded(prompts, pad))
        generated = model.generate(input_ids=inputs, attention_mask=mask, do_sample=False,
                                   max_new_tokens=budget, pad_token_id=pad)
        completions = generated[:, inputs.shape[1]:].tolist()
        completions = [tokens[:next((i + 1 for i, t in enumerate(tokens) if t in eos), len(tokens))]
                       for tokens in completions]
        ids, mask = (t.cuda() for t in padded([a + b for a, b in zip(prompts, completions)], pad))
        reference = model.model(input_ids=ids, attention_mask=mask, use_cache=False,
                                position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                                output_hidden_states=rom.requires_middle)
        for j, ((identifier, _, domain), continuation) in enumerate(zip(group, completions)):
            length = len(continuation) + 1
            features = reference.last_hidden_state[j, -length:]
            middle = reference.hidden_states[model.config.num_hidden_layers // 2][j, -length:] if rom.requires_middle else None
            tokens = ids[j, -length:]
            final_label = model.lm_head(features[-1:]).argmax(dim=-1)
            work["z"].append(rom.encode(features, middle).half().cpu())
            work["token"].append(tokens.cpu())
            work["greedy"].append(torch.cat((tokens[1:], final_label)).cpu())
            work["seq"].append(torch.full((length,), start + j, dtype=torch.long))
            meta.append({"id": identifier, "domain": domain, "generated": length - 1,
                         "format": "chat" if (start + j) // 2 % 2 == 0 else "raw"})
        if start % (batch_size * 2) == 0:
            print(f"Collected {start + len(group)}/{len(rows)} native teacher continuations", flush=True)
    bank = {key: torch.cat(data) for key, data in work.items()}
    same_trajectory = bank["seq"][1:].eq(bank["seq"][:-1])
    if not torch.isfinite(bank["z"]).all() or not bank["token"][1:][same_trajectory].equal(
        bank["greedy"][:-1][same_trajectory]
    ):
        raise ValueError("Recorded training states or native teacher labels are inconsistent")
    return bank, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-per-domain", type=int, default=128)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens, args.limit_per_domain) < 1 or args.offset < 0:
        parser.error("Use positive collection limits and a nonnegative training offset")
    torch.set_float32_matmul_precision("highest")
    rows = training_rows(args.limit_per_domain, args.offset)
    model, tokenizer = load_model(args.model, "bfloat16", torch.device("cuda"), "sdpa")
    rom = ROMSpec.load(args.rom, device="cuda", dtype=torch.float32)
    if Path(rom.config["target_model"]).resolve() != Path(args.model).resolve():
        raise ValueError("The new training bank must use the target weights of this ROM")
    bank, meta = collect(model, tokenizer, rom, rows, args.batch_size, args.max_new_tokens)
    output = project_output(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(bank, stream)
            stream.close()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    save_json(output.with_suffix(".json"), {
        "model": str(Path(args.model).resolve()), "rom_sha256": file_digest(args.rom),
        "bank_sha256": file_digest(output), "rows": len(bank["z"]), "source_rows": meta,
        "native_teacher": "BF16 greedy generation with no test inputs. Exact states projected on a same-prefix replay.",
        "new_token_limit": args.max_new_tokens, "batch_size": args.batch_size,
    })
    print(f"Saved {len(bank['z'])} exact-prefix training rows", flush=True)


if __name__ == "__main__":
    main()

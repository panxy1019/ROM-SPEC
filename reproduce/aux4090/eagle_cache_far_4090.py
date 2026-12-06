"""Test draft-cache reduction on independent, long source-dependent prompts."""

import argparse
import json
from random import Random
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from aux_target_bank import LAYERS, ROOT, TARGET, digest
from eagle_cache_projection_4090 import (KEEP, STEPS, FusedProjectedCache, activate,
                                         decode, fit, make_cache, prefetched, verify_flash)
from stage_public_teachers import PIN


LENGTHS = (2048, 8192)
OFFSETS = (0, 32)
ARMS = ("native", "fused96", "fused64")
OUTPUT = ROOT / "eagle_cache_far_4090"


def ledger(seed):
    rng = Random(seed)
    codes = rng.sample(range(10, 90), 4)
    requested = rng.randrange(len(codes))
    threshold = rng.randrange(12, 40)
    scales = [rng.randrange(2, 10) for _ in codes]
    rows = [(n, rng.choice(codes), rng.randrange(0, 80), rng.randrange(5, 45), rng.randrange(1, 19))
            for n in range(1, 581)]
    return codes, requested, threshold, scales, rows


def task_text(case, count):
    codes, requested, cutoff, scales, records = case
    stations = ("Birch", "Cedar", "Maple", "Pine")
    routes = ", ".join(f"{name} has code {code} and calibration multiplier {scale}"
                       for name, code, scale in zip(stations, codes, scales, strict=True))
    setup = (f"Audit this sensor ledger. The early calibration note is authoritative. {routes}. "
             f"Exclude any record with a measured temperature below {cutoff}. For each included record "
             "define the adjusted load as its reading multiplied by its station's calibration multiplier, "
             "plus its offset. Do not confuse the station code with the multiplier.\n"
             "The chronological row format is sequence | station code | temperature | reading | offset.\n")
    rows = records[:count]
    body = "\n".join(f"{seq} | {code} | {temp} | {read} | {offset}"
                     for seq, code, temp, read, offset in rows)
    end = (f"\nWrite a compact audit memo for {stations[requested]}. Report the code, multiplier, "
           "temperature cutoff, eligible record count, and the total adjusted load. Show the first "
           "eligible record and its adjustment before giving the final count and sum. "
           "Show how an excluded record changes the count.")
    eligible = [(read, offset) for _, code, temp, read, offset in rows
                if code == codes[requested] and temp >= cutoff]
    reference = dict(code=codes[requested], multiplier=scales[requested], cutoff=cutoff,
                     count=len(eligible), sum=sum(read * scales[requested] + offset for read, offset in eligible))
    return setup + body + end, reference


def token_budget(tokenizer, seed, limit):
    case = ledger(seed)

    def encode(count):
        text, answer = task_text(case, count)
        rendered = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                                 enable_thinking=False, add_generation_prompt=True)
        return tokenizer.encode(rendered, add_special_tokens=False), answer

    low, high = 0, len(case[-1])
    while low + 1 < high:
        mid = (low + high) // 2
        tokens, _ = encode(mid)
        if len(tokens) <= limit:
            low = mid
        else:
            high = mid
    tokens, answer = encode(low)
    if not limit - 40 <= len(tokens) <= limit or answer["count"] < 8:
        raise ValueError(f"Unexpected length/ground truth for {seed}, {limit}: {len(tokens)}")
    return tokens, answer, low


def ledger_inputs(tokenizer, examples):
    for i in range(examples):
        seed = 711199 + i
        lengths = LENGTHS[i % 2:] + LENGTHS[:i % 2]
        for limit in lengths:
            ids, reference, count = token_budget(tokenizer, seed, limit)
            yield str(seed), limit, ids, dict(reference=reference, records=count)


@torch.inference_mode()
def generate(examples, output=OUTPUT, inputs=ledger_inputs,
             description="Site-local procedural sensor ledgers with a required opening calibration note and whole records."):
    output.mkdir(exist_ok=True)
    if (output / "bank.json").exists():
        raise ValueError("Retain the immutable generated bank and invoke measure")
    target = AutoModelForCausalLM.from_pretrained(TARGET, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    eos = target.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    members = []
    for key, limit, ids, metadata in inputs(tokenizer, examples):
        source = torch.tensor(ids, device="cuda")[None]
        tokens = target.generate(input_ids=source, attention_mask=torch.ones_like(source),
                                 do_sample=False, max_new_tokens=128)[0, len(ids):]
        used = torch.cat((source[0], tokens[:-1]))[None]
        replay = target.model(used, use_cache=False, output_hidden_states=True,
                              position_ids=torch.arange(used.shape[1], device="cuda")[None])
        replayed = torch.cat([target.lm_head(r).argmax(-1) for r in
                              replay.last_hidden_state[0, len(ids)-1:].split(96)])
        features = torch.stack([replay.hidden_states[index + 1][0] for index in LAYERS], dim=1)
        tensor = output / f"source-{key}-{limit}.pt"
        payload = dict(id=key, initial=source[0].int().cpu(), generated=tokens.int().cpu(),
                       replayed=replayed.int().cpu(), hidden=features.cpu())
        temporary = tensor.with_suffix(".partial")
        torch.save(payload, temporary)
        temporary.replace(tensor)
        members.append(dict(path=tensor.name, sha256=digest(tensor), source_id=key, input_group=limit,
                            input_tokens=len(ids), generated=len(tokens), eos=tokens[-1].item() in eos,
                            replay_aligned=int(replayed.eq(tokens).sum()), **metadata))
        del replay, features, payload
        if len(members) % len(LENGTHS) == 0:
            print(f"{len(members)//len(LENGTHS)}/{examples} independent local sources generated", flush=True)
    if len(members) != len(LENGTHS) * examples:
        raise ValueError("Each frozen site-local source needs both input lengths")
    (output / "bank.json").write_text(json.dumps(dict(
        torch_version=torch.__version__, layers=LAYERS, hardware=torch.cuda.get_device_name(0),
        source_manifest_sha256=digest(ROOT / "qwen_public_receipt.json"), members=members, source=description,
    ), indent=2), encoding="utf-8")


def time_cache(model, state, pair, anchor, basis, trial_count, rotation, expected, known):
    times = {arm: [] for arm in ARMS}
    for trial in range(trial_count):
        start_index = (rotation + trial) % len(ARMS)
        for arm in ARMS[start_index:] + ARMS[:start_index]:
            torch.cuda.synchronize()
            start = perf_counter()
            cache, size = make_cache(arm, pair, anchor, basis)
            torch.cuda.synchronize()
            ready = perf_counter()
            actual = decode(model, state, cache, anchor)
            torch.cuda.synchronize()
            elapsed = perf_counter() - ready
            count = int((actual.eq(expected) & known).cumprod(-1).sum())
            times[arm].append(dict(proposal=actual.tolist(), A=count, cache_bytes=size,
                                   build_s=ready-start, draft_s=elapsed))
    values = {}
    for arm, trials in times.items():
        if any(r["proposal"] != trials[0]["proposal"] for r in trials):
            raise ValueError(f"Unstable greedy proposal on repeated prefix for {arm}")
        values[arm] = dict(trials[0], build_s=median(r["build_s"] for r in trials),
                          draft_s=median(r["draft_s"] for r in trials))
    return values


def summarise(rows):
    result = []
    for length in LENGTHS:
        for offset in OFFSETS:
            cases = [r for r in rows if r["input_group"] == length and r["offset"] == offset]
            if len(cases) != len({r["id"] for r in cases}) or len(cases) < 2:
                raise ValueError(f"Insufficient independent valid parents at {length}, {offset}")
            base = [r["arms"]["native"] for r in cases]
            rng = np.random.default_rng(827514 + length + offset)
            sample = rng.integers(len(cases), size=(6000, len(cases)))
            values = {}
            for arm in ARMS:
                measurements = [r["arms"][arm] for r in cases]
                pair = list(zip(measurements, base, strict=True))
                ratios = np.asarray([a["draft_s"] / b["draft_s"] for a, b in pair])
                deltas = np.asarray([a["A"] - b["A"] for a, b in pair])
                values[arm] = dict(
                    A=float(np.mean([a["A"] for a in measurements])),
                    acceptance_delta_ci95=np.quantile(deltas[sample].mean(-1), [.025, .975]).tolist(),
                    median_cache_bytes=median(a["cache_bytes"] for a in measurements),
                    median_build_ms=1000 * median(a["build_s"] for a in measurements),
                    median_draft_ms=1000 * median(a["draft_s"] for a in measurements),
                    median_draft_ratio=float(np.median(ratios)),
                    draft_ratio_ci95=np.quantile(np.median(ratios[sample], axis=-1), [.025, .975]).tolist(),
                    matching_proposals=sum(a["proposal"] == b["proposal"] for a, b in pair),
                )
            result.append(dict(context=length, output_offset=offset, parents=len(cases), arms=values))
    return result


@torch.inference_mode()
def measure(trials, output=OUTPUT):
    bank = output / "bank.json"
    receipt = json.loads(bank.read_text())
    train = ROOT / "target_bank_train.pt"
    training = json.loads((ROOT / "target_bank_receipt.json").read_text())
    if digest(train) != training["files"]["train"]["sha256"] or tuple(receipt["layers"]) != LAYERS:
        raise ValueError("Changed site-local calibration set or verified target layers")
    tag = "eagle3_qwen3_8b_ttt7"
    teacher = ROOT / tag
    exact = digest(teacher / "model.safetensors")
    if exact != PIN[tag][1]:
        raise ValueError("Changed public EAGLE-3 teacher")
    sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model, apply_rotary_pos_emb
    model = Qwen3Eagle3Model.from_pretrained(teacher, local_files_only=True, dtype=torch.bfloat16,
                                           attn_implementation="sdpa").cuda().eval()
    if tuple(model.target_layer_ids) != LAYERS or model.ttt_length != STEPS:
        raise ValueError("Changed architecture or shifted target features")
    basis, energy, fit_positions = fit(model, train)
    numeric = verify_flash(basis, FusedProjectedCache)
    activate(model, apply_rotary_pos_emb)
    cases = []
    for i, member in enumerate(receipt["members"]):
        path = output / member["path"]
        if digest(path) != member["sha256"]:
            raise ValueError(f"Unverified target path at {path}")
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        source, hidden, pair = prefetched(model, raw, "hidden")
        valid = raw["generated"].cuda().eq(raw["replayed"].cuda())
        for offset in OFFSETS:
            known = valid[offset+1:offset+1+STEPS]
            if known.numel() != STEPS or not bool(known[0]):
                continue
            anchor = raw["initial"].numel() + offset
            expected = source[anchor+1:anchor+1+STEPS]
            state = hidden[:, anchor-1:anchor]
            if not cases:
                for arm in ARMS:
                    warm, _ = make_cache(arm, pair, anchor, basis)
                    decode(model, state, warm, anchor)
            observed = time_cache(model, state, pair, anchor, basis, trials, i+offset, expected, known)
            cases.append(dict(id=raw["id"], input_group=member["input_group"],
                              input_tokens=member["input_tokens"], offset=offset,
                              verified_steps=int(known.cumprod(-1).sum()), arms=observed))
        if (i+1) % 4 == 0:
            print(f"{i+1}/{len(receipt['members'])} teacher prefills completed", flush=True)
    evidence = summarise(cases)
    packet = dict(hardware=receipt["hardware"], teacher_sha256=exact, bank_sha256=digest(bank),
                  training_sha256=training["files"]["train"]["sha256"], fit_positions=fit_positions,
                  fit_energy=energy, numeric_reconstruction=numeric, recent_window=KEEP,
                  trials=trials, cases=cases, estimates=evidence,
                  scope="Frozen offsite target and official teacher. Source-dependent task, natural EOS, "
                        "isolated seven-token serial drafter. Warm timing excludes target replay and engine.")
    (output / "paired_far_cache.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")
    for row in evidence:
        print(row["context"], row["output_offset"], row["parents"], {
            a: (round(m["A"], 3), round(m["median_draft_ratio"], 4), int(m["median_cache_bytes"]))
            for a, m in row["arms"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "measure", "all"))
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.examples < 2 or args.trials < 1:
        parser.error("Need independent paired parents and positive trials")
    if args.action in ("all", "generate"):
        generate(args.examples)
        torch.cuda.empty_cache()
    if args.action in ("all", "measure"):
        measure(args.trials)


if __name__ == "__main__":
    main()

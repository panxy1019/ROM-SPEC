"""Measure a small DSpark shortlist augmented only from the verified prefix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F

from aux_target_bank import ROOT, digest
from dspark_projected_reference_4090 import Reference, autoregression
from dspark_shared_context_service_4090 import paired
from dspark_verify_width_4090 import crop_compatibility
from indexed_head_4090 import hidden_states
from indexed_projection import indexed_projection
from long_context_4090 import prompts
from stage_public_teachers import PIN

from deepspec.eval.dspark.draft_ops import DSparkDraftProposal, forward_dspark_draft_block


TEACHER = "dspark_qwen3_8b_block7"
ARMS = ("official", "indexed", "recent")
RECENT_POSITIONS = 128
HORIZON = 192
SEED = 936401


class IndexedHead:
    def __init__(self, model, ids):
        self.ids = ids
        self.weight = model.lm_head.weight
        self.embed = model.markov_head.markov_w1
        self.correction = model.markov_head.markov_w2.weight
        self.indexed_correction = self.correction.index_select(0, ids)
        self.in_head = ids.new_zeros(self.weight.shape[0], dtype=torch.bool)
        self.in_head[ids] = True

    def propose(self, hidden, first, recent=None):
        base = indexed_projection(hidden[0], self.weight, self.ids)
        if recent is not None:
            extra = indexed_projection(hidden[0], self.weight, recent)
            extra.masked_fill_(self.in_head[recent], -torch.inf)
            rare_correction = self.correction.index_select(0, recent)
        proposals = []
        word = first
        for step, logits in enumerate(base.unbind()):
            state = self.embed(word)
            best, pos = (logits + F.linear(state, self.indexed_correction)).max(dim=-1)
            word = self.ids[pos]
            if recent is not None:
                rare = extra[step] + F.linear(state, rare_correction)
                rare_score = rare.max(dim=-1, keepdim=True).values
                rare_token = torch.where(rare == rare_score, recent, self.weight.shape[0]).amin(-1)
                rare_score = rare_score[:, 0]
                word = torch.where((rare_score > best) | ((rare_score == best) & (rare_token < word)),
                                   rare_token, word)
            proposals.append(word)
        return torch.stack(proposals, dim=1)


class VocabularyReference(Reference):
    arm = "official"

    def _propose(self, *, context, output_ids, position_ids, start, stop_token_ids=None):
        model = self.draft_model
        width = self.max_proposal_tokens
        if output_ids.shape[0] != 1 or width != 7 or self.args.temperature != 0.:
            raise ValueError("Expected sequential greedy DSpark block7")
        block = output_ids.new_full((1, width), model.mask_token_id)
        block[:, 0] = output_ids[:, start]
        hidden = forward_dspark_draft_block(
            model, draft_input_ids=block, position_ids=position_ids,
            past_key_values_draft=context.past_key_values_draft, target_hidden_states=context.target_hidden_states,
            start=start, block_size=width,
        )[:, :width]
        first = block[:, 0]
        if self.arm == "official":
            draft, _ = model.sample_draft_tokens(model.compute_logits(hidden), first_prev_token_ids=first,
                                                 temperature=0., hidden_states=hidden)
        else:
            recent = (output_ids[0, max(0, start + 1 - RECENT_POSITIONS):start + 1].contiguous()
                      if self.arm == "recent" else None)
            if recent is not None and recent.numel() < RECENT_POSITIONS:
                padding = self.head.ids[:1].expand(RECENT_POSITIONS - recent.numel())
                recent = torch.cat((padding, recent))
            draft = self.head.propose(hidden, first, recent)
        probabilities = hidden.new_zeros((*draft.shape, model.lm_head.out_features), dtype=torch.float32)
        probabilities.scatter_(-1, draft[:, :, None], 1.)
        return DSparkDraftProposal(draft_token_count=width, verify_input_ids=torch.cat((first[:, None], draft), dim=1),
                                   draft_probs=probabilities)


def rare_words(tokenizer, allowed, needed, seed):
    special = set(tokenizer.all_special_ids)
    population = sorted(set(range(len(tokenizer))) - allowed - special,
                        key=lambda token: sha256(f"recent-dspark/{seed}/{token}".encode()).digest())
    parts = []
    for token in population:
        word = tokenizer.decode([token], clean_up_tokenization_spaces=False).strip()
        if word and not word.isascii() and word.isalpha() and tokenizer.encode(word, add_special_tokens=False) == [token]:
            parts.append(word)
            if len(parts) == needed:
                break
    if len(parts) != needed or len(set(parts)) != len(parts):
        raise ValueError("Not enough distinct site-local rare tokens")
    return parts


def freeze(tokenizer, allowed, count, seed):
    ordinary = [dict(id=key, stratum="ordinary", text=text, expected=None)
                for key, _, text in prompts(count, seed_start=seed)]
    parts = rare_words(tokenizer, allowed, count * 6, seed)
    stress = []
    for i in range(count):
        line = " ".join(parts[6 * i:6 * (i + 1)])
        stress.append(dict(id=f"recent-unicode-{i:02d}", stratum="unicode-copy", expected=line,
                           text=f"Copy this line exactly eight times, one copy per line. Output just the copies.\n\n{line}"))
    return ordinary + stress


def lookup_panel(tokenizer, allowed, count, seed, query_count):
    names = ("apple", "orange", "harbor", "winter", "maple", "delta", "paper", "storm",
             "forest", "mirror", "copper", "river", "garden", "linen", "spring", "silver",
             "result", "value", "output", "input", "count", "list", "key", "index")
    common = tuple(word for word in names
                   if all(t in allowed for t in tokenizer.encode(json.dumps([word, word]), add_special_tokens=False)))
    if len(common) < 6:
        raise ValueError("The fixed shortlist needs six common labels for the paired control")
    rare = rare_words(tokenizer, allowed, count * 6, seed)
    keys = tuple("ABCDEF")
    rows = []
    for stratum in ("common-lookup", "rare-lookup"):
        for i in range(count):
            rng = Random(seed + i)
            sequence = [rng.choice(keys) for _ in range(query_count)]
            words = rng.sample(common, k=6) if stratum == "common-lookup" else rare[6 * i:6 * (i + 1)]
            # Mapping instructions and query order pair across vocabularies for every seed.
            mapping = dict(zip(keys, words, strict=True))
            text = (
                "Use the label table to replace each key in the query with its exact value. "
                "Return only a JSON array of strings in query order. Preserve repetitions and spelling.\n\n"
                "Query: " + " ".join(sequence) + "\n\n"
                "Label table:\n" + "\n".join(f"{k} = {word}" for k, word in mapping.items())
            )
            expected = [mapping[key] for key in sequence]
            rows.append(dict(id=f"{stratum}/{seed+i}", stratum=stratum, text=text, expected=expected))
    return rows


def score_output(tokenizer, tokens, expected):
    if expected is None:
        return None
    answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    if isinstance(expected, str):
        return answer.splitlines() == [expected] * 8
    lines = answer.splitlines()
    if len(lines) >= 3 and lines[0] in ("```", "```json") and lines[-1] == "```":
        answer = "\n".join(lines[1:-1])
    try:
        value = json.loads(answer)
    except json.JSONDecodeError:
        return False
    return value == expected


def measure(model, arm, inputs, eos, cap, allowed, expected):
    model.arm = arm
    model.args.max_new_tokens = cap
    model.physical.clear()
    torch.cuda.synchronize()
    began = perf_counter()
    result = model.generate_one_sample(input_ids=inputs, stop_token_ids=eos)
    torch.cuda.synchronize()
    elapsed = perf_counter() - began
    tokens = result.output_ids[0, inputs.shape[1]:].tolist()
    rounds = len(model.physical)
    accepted = result.accepted_draft_lengths
    if not tokens or len(tokens) > cap or any(t in eos for t in tokens[:-1]):
        raise ValueError("The verifier violated the output or target EOS contract")
    if any(q != 8 for q in model.physical) or rounds != result.verify_count or len(accepted) != rounds:
        raise ValueError("Expected a full physical Q8 verifier on every measured round")
    score = score_output(model.tokenizer, tokens, expected)
    return dict(tokens=tokens, seconds=elapsed, tokens_per_second=len(tokens) / elapsed, verification_rounds=rounds,
                accepted_per_round=sum(accepted) / max(rounds, 1), useful=(len(tokens) - 1) / max(rounds, 1),
                outside=sum(t not in allowed for t in tokens), task_correct=score)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count-per-stratum", default=12, type=int)
    parser.add_argument("--horizon", default=HORIZON, type=int)
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--panel", choices=("unicode-copy", "structured-lookup"), default="unicode-copy")
    parser.add_argument("--lookup-count", default=20, type=int)
    args = parser.parse_args()
    if min(args.count_per_stratum, args.horizon, args.lookup_count) <= 0:
        parser.error("The protocol needs positive request and output counts")
    args.output.mkdir()
    model_sha = digest(ROOT / TEACHER / "model.safetensors")
    if model_sha != PIN[TEACHER][1]:
        raise ValueError("Unexpected official DSpark weights")
    crop_compatibility()
    torch.set_float32_matmul_precision("high")
    evaluator = VocabularyReference(TEACHER)
    bank = {name: ROOT / f"target_bank_{name}.pt" for name in ("train", "development")}
    bank["receipt"] = ROOT / "target_bank_receipt.json"
    ids, _, _ = hidden_states(evaluator.draft_model, bank)
    evaluator.head = IndexedHead(evaluator.draft_model, ids)
    ids_host = ids.tolist()
    allowed = set(ids_host)
    eos = evaluator.target_model.generation_config.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    panel_args = (evaluator.tokenizer, allowed, args.count_per_stratum, args.seed)
    rows = (lookup_panel(*panel_args, args.lookup_count) if args.panel == "structured-lookup"
            else freeze(*panel_args))
    scope = ("RTX 4090 sequential same-engine DeepSpec, full target verification. "
             "Rare tokens come only from the last 128 already-verified prefix positions.")
    protocol = dict(scope=scope, predict_positions=7, target_queries=8, eos=eos, horizon=args.horizon,
                    tokenizer_sha256=digest(ROOT / "Qwen3-8B/tokenizer.json"),
                    target_receipt_sha256=digest(ROOT / "qwen_public_receipt.json"),
                    shortlist_source_sha256=digest(bank["receipt"]), teacher_sha256=model_sha,
                    source_sha256=digest(Path(__file__)), indexed_kernel_sha256=digest(ROOT / "indexed_projection.py"),
                    ids=ids_host, seed=args.seed, panel=rows, panel_type=args.panel,
                    lookup_count=args.lookup_count if args.panel == "structured-lookup" else None)
    (args.output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False), encoding="utf-8")
    print("Frozen", len(ids_host), "local candidates and evaluation panel", len(rows), flush=True)
    observed = []
    for i, row in enumerate(rows):
        prompt_ids = evaluator.tokenizer.apply_chat_template(
            [dict(role="user", content=row["text"])], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False)
        inputs = ids.new_tensor([prompt_ids])
        if i % args.count_per_stratum == 0:
            for arm in ARMS:
                measure(evaluator, arm, inputs, eos, min(args.horizon, 12), allowed, None)
        shift = (i % args.count_per_stratum) % len(ARMS)
        order = ARMS[shift:] + ARMS[:shift]
        measurements = {arm: measure(evaluator, arm, inputs, eos, args.horizon, allowed, row["expected"])
                        for arm in order}
        native = autoregression(evaluator.target_model, inputs, args.horizon)
        first_eos = next((j + 1 for j, token in enumerate(native) if token in eos), len(native))
        native = native[:first_eos]
        for result in measurements.values():
            result["exact_native"] = result["tokens"] == native
            result["exact_official"] = result["tokens"] == measurements["official"]["tokens"]
        item = dict(id=row["id"], stratum=row["stratum"], order=order, input_ids=prompt_ids, native=native,
                    native_task_correct=score_output(evaluator.tokenizer, native, row["expected"]), arms=measurements)
        with (args.output / "observations.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item) + "\n")
        observed.append(item)
        print(i + 1, row["id"], {arm: (round(r["tokens_per_second"], 2), r["verification_rounds"], r["outside"],
                                       r["exact_official"]) for arm, r in measurements.items()}, flush=True)
    cohorts = {}
    for stratum in dict.fromkeys(row["stratum"] for row in observed):
        records = [row for row in observed if row["stratum"] == stratum]
        effects = {f"{a}_vs_{b}": paired(records, a, b)
                   for a, b in (("indexed", "official"), ("recent", "indexed"), ("recent", "official"))}
        arms = {}
        for arm in ARMS:
            samples = [row["arms"][arm] for row in records]
            arms[arm] = dict(
                tokens_per_second=median(r["tokens_per_second"] for r in samples),
                verification_rounds=sum(r["verification_rounds"] for r in samples),
                tokens=sum(len(r["tokens"]) for r in samples), outside=sum(r["outside"] for r in samples),
                exact_official=sum(r["exact_official"] for r in samples),
                exact_native=sum(r["exact_native"] for r in samples),
                exact_task=sum(r["task_correct"] for r in samples if r["task_correct"] is not None)
                           if records[0]["stratum"] != "ordinary" else None,
            )
        scored_native = [row["native_task_correct"] for row in records if row["native_task_correct"] is not None]
        cohorts[stratum] = dict(requests=len(records), arms=arms, effects=effects,
                               native_exact_task=sum(scored_native) if scored_native else None)
    report = dict(scope=scope, hardware=torch.cuda.get_device_name(),
                  protocol_sha256=digest(args.output / "protocol.json"),
                  observations_sha256=digest(args.output / "observations.jsonl"), cohorts=cohorts)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cohorts), flush=True)


if __name__ == "__main__":
    main()


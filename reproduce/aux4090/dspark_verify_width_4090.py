"""Test the physical DSpark verification-width intervention with the exact public teacher."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from statistics import median
from time import perf_counter

import torch
from transformers import DynamicCache

from aux_target_bank import ROOT, digest
from dspark_projected_reference_4090 import Reference
from long_context_4090 import RECEIPT
from stage_public_teachers import PIN


class NarrowReference(Reference):
    width = 8

    def _propose(self, *args, **kwargs):
        candidate = super()._propose(*args, **kwargs)
        if candidate.draft_token_count != 7 or candidate.verify_input_ids.shape[1] != 8:
            raise ValueError("The original seven-slot DSpark proposal changed")
        keep = self.width - 1
        return replace(
            candidate, draft_token_count=keep,
            verify_input_ids=candidate.verify_input_ids[:, :self.width],
            draft_probs=None if candidate.draft_probs is None else candidate.draft_probs[:, :keep],
            confidence_logits=(None if candidate.confidence_logits is None
                               else candidate.confidence_logits[:, :keep]),
        )


def measure(model, width, ids, limit):
    model.width = width
    model.args.max_new_tokens = limit
    model.physical.clear()
    torch.cuda.synchronize()
    start = perf_counter()
    result = model.generate_one_sample(input_ids=ids, stop_token_ids=None)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    token_ids = result.output_ids[0, ids.size(1):].tolist()
    trials = len(result.accepted_draft_lengths)
    if (len(token_ids) != limit or len(model.physical) != trials or set(model.physical) != {width}
            or max(result.accepted_draft_lengths) >= width):
        raise ValueError("The physical verifier width and received output disagree")
    return dict(Tok_s=limit / elapsed, seconds=elapsed, tokens=token_ids,
                rounds=trials, raw_accepted=sum(result.accepted_draft_lengths),
                verifier_rows=sum(model.physical),
                used=(limit - 1) / trials)


def crop_compatibility():
    # DeepSpec specifies an absolute cache length. The installed Transformers
    # version accepts a negative number of rows to remove.
    relative = DynamicCache.crop

    def absolute(cache, count):
        if count < 0:
            return relative(cache, count)
        remove = cache.get_seq_length() - count
        if remove > 0:
            return relative(cache, -remove)
        return None

    DynamicCache.crop = absolute


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-tokens", type=int, default=256)
    args = p.parse_args()
    if args.output_tokens < 32:
        p.error("Use at least 32 output tokens")
    name = "dspark_qwen3_8b_block7"
    exact = digest(ROOT / name / "model.safetensors")
    if exact != PIN[name][1]:
        raise ValueError("Unexpected official DSpark teacher")
    crop_compatibility()
    model = NarrowReference(name)
    source = json.loads(RECEIPT.read_text(encoding="utf-8"))
    selected, counts = [], Counter()
    for row in source["prompt_spec"]:
        group = row["stratum"]
        if counts[group] == 3:
            continue
        counts[group] += 1
        encoded = model.tokenizer.apply_chat_template(
            [dict(role="user", content=row["text"])], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        selected.append((row["id"], torch.tensor([encoded], device="cuda")))
    if len(selected) != 12 or len({name for name, _ in selected}) != len(selected):
        raise ValueError("Expected a balanced twelve-parent reference panel")
    for width in (8, 4):
        measure(model, width, selected[0][1], 20)
    rows = []
    for i, (prompt, ids) in enumerate(selected):
        order = (8, 4) if i % 2 == 0 else (4, 8)
        arms = {str(w): measure(model, w, ids, args.output_tokens) for w in order}
        first = next((k for k,(a,b) in enumerate(zip(arms["8"]["tokens"], arms["4"]["tokens"], strict=True))
                      if a != b), None)
        rows.append(dict(prompt=prompt, prompt_tokens=ids.size(1), order=order, arms=arms, first_mismatch=first))
        print(prompt, first, {w: (round(x["Tok_s"], 2), x["rounds"]) for w,x in arms.items()}, flush=True)
    paired = median(x["arms"]["4"]["Tok_s"] / x["arms"]["8"]["Tok_s"] for x in rows)
    stats = {}
    for width in ("4", "8"):
        values = [r["arms"][width] for r in rows]
        slots = sum(v["rounds"] for v in values)
        stats[width] = dict(median_Tok_s=median(v["Tok_s"] for v in values), trials=slots,
                            accepted_per_trial=sum(v["raw_accepted"] for v in values) / slots,
                            verifier_rows=sum(v["verifier_rows"] for v in values))
    result = dict(
        hardware=torch.cuda.get_device_name(0), teacher_weights_sha256=exact,
        independent_panel_sha256=digest(RECEIPT), limit=args.output_tokens, stats=stats,
        median_paired_Q4_over_Q8=paired, exact_output_agreements=sum(r["first_mismatch"] is None for r in rows),
        cases=rows,
        scope="Fixed-length greedy BF16 DeepSpec reference on an auxiliary RTX 4090. Both arms compute"
              " all seven draft positions. Physical target input is sliced after original Markov drafting.",
    )
    path = ROOT / "dspark_verify_width_4090.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(stats, paired, result["exact_output_agreements"], flush=True)


if __name__ == "__main__":
    main()

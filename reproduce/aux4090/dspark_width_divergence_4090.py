"""Check the differing DSpark width decisions on their exact common target prefixes."""

import json
from statistics import median

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from aux_target_bank import ROOT, TARGET, digest
from long_context_4090 import RECEIPT


@torch.inference_mode()
def main():
    source = ROOT / "dspark_verify_width_4090.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    if digest(RECEIPT) != report["independent_panel_sha256"]:
        raise ValueError("The measured prompt panel changed")
    expected = {r["id"]: r["text"] for r in json.loads(RECEIPT.read_text())["prompt_spec"]}
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()
    torch.set_float32_matmul_precision("highest")
    head = model.get_output_embeddings().weight.float()
    pairs = []
    for item in report["cases"]:
        step = item["first_mismatch"]
        if step is None:
            continue
        initial = tokenizer.apply_chat_template(
            [dict(role="user", content=expected[item["prompt"]])],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        q4, q8 = item["arms"]["4"]["tokens"], item["arms"]["8"]["tokens"]
        if len(initial) != item["prompt_tokens"] or q4[:step] != q8[:step] or q4[step] == q8[step]:
            raise ValueError("The reference-prefix contrast has identical alignment only up to first divergence")
        prefix = torch.tensor([initial + q8[:step]], device="cuda")
        position = torch.arange(prefix.size(1), device="cuda")[None]
        h = model.model(input_ids=prefix, position_ids=position, use_cache=False).last_hidden_state[0, -1]
        scores = F.linear(h.float(), head)
        winner = int(scores.argmax())
        maximum = scores[winner].bfloat16()
        ulp = float(torch.nextafter(maximum, maximum.new_full((), float("inf"))).float() - maximum.float())
        scored = scores[[q4[step], q8[step]]]
        margin = float(scores[winner] - scored.min())
        pairs.append(dict(
            prompt=item["prompt"], first_difference=step, prefix_length=prefix.numel(), oracle_token=winner,
            q4_token=q4[step], q8_token=q8[step], q4_rank=int((scores > scored[0]).sum()) + 1,
            q8_rank=int((scores > scored[1]).sum()) + 1, margin=margin, bf16_ulp=ulp,
            worst_margin_in_ulp=margin / ulp,
        ))
    result = dict(
        source_sha256=digest(source), distinct_prefixes=len(pairs),
        top2=sum(max(row["q4_rank"], row["q8_rank"]) <= 2 for row in pairs),
        within_one_ulp=sum(row["worst_margin_in_ulp"] <= 1. for row in pairs),
        within_two_ulp=sum(row["worst_margin_in_ulp"] <= 2. for row in pairs),
        median_worst_margin_in_ulp=median(row["worst_margin_in_ulp"] for row in pairs) if pairs else 0.,
        cases=pairs,
        scope="One exact shared prefix per first difference. HF target layers remain BF16; the frozen vocabulary "
              "head is contracted in FP32 for a common numerical witness. This diagnostic does not score task quality.",
    )
    file = ROOT / "dspark_verify_width_divergence_4090.json"
    file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({key: value for key,value in result.items() if key != "cases"}, flush=True)


if __name__ == "__main__":
    main()

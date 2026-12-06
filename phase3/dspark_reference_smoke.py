"""Run the pinned DeepSpec Qwen3-8B DSpark evaluator on a single GPU."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

DRAFT_REVISION = "03326e5043815da1f81b109078b2889737c26017"
DRAFT_WEIGHT_SHA256 = "5c922d1f96c8d18dbdf005c40ea99878d9133d70eaa3be4bd1077ee5f2afc1e5"
DRAFT_WEIGHT_SIZE = 4_742_170_330
DEEPSPEC_REVISION = "005e03b81cec38b7da6399833d609ee89a2587f2"
SMOKE_PROMPTS = (
    (
        "math",
        "A rectangle has perimeter 30 and area 54. Find its side lengths. Show the calculation.",
    ),
    (
        "code",
        "Write a Python function that returns the first non-repeated character in a string. Include examples.",
    ),
    (
        "text",
        "Explain why the Moon looks different over the course of a month in three short paragraphs.",
    ),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--prompts", type=Path, help="Frozen Phase II workload.json with token IDs."
    )
    parser.add_argument("--prompt-indices", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    parser.add_argument("--fixed-output", action="store_true")
    parser.add_argument("--check-weight-sha256", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or not 0 <= args.confidence_threshold <= 1:
        parser.error("Expected positive max-new-tokens and confidence-threshold in [0, 1].")
    return args


def verify_checkpoint(draft, check_weight_sha256):
    config = json.loads((draft / "config.json").read_text(encoding="utf-8"))
    expected = {
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3",
        "block_size": 7,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "target_layer_ids": [1, 9, 17, 25, 33],
        "vocab_size": 151936,
    }
    mismatched = [key for key, value in expected.items() if config.get(key) != value]
    if mismatched:
        raise ValueError(f"Draft config disagrees with the pinned checkpoint: {mismatched}")
    weights = draft / "model.safetensors"
    if weights.stat().st_size != DRAFT_WEIGHT_SIZE:
        raise ValueError("Draft safetensors size disagrees with the pinned checkpoint.")
    if check_weight_sha256:
        with weights.open("rb") as handle:
            observed = hashlib.file_digest(handle, "sha256").hexdigest()
        if observed != DRAFT_WEIGHT_SHA256:
            raise ValueError(
                f"Draft safetensors SHA-256 disagrees with the pinned checkpoint: {observed}"
            )
    return config


def first_mismatch(left, right):
    for position, (left_token, right_token) in enumerate(zip(left, right)):
        if left_token != right_token:
            return position
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def account_rounds(accepted, committed, physical_queries, output_tokens):
    remaining = output_tokens - 1
    rows = []
    for draft_count, commit_count, width in zip(accepted, committed, physical_queries, strict=True):
        actual_commit = min(commit_count, remaining)
        rows.append(
            {
                "proposed": width - 1,
                "physical_queries": width,
                "accepted_draft": min(draft_count, actual_commit),
                "committed": actual_commit,
                "accepted_before_output_cap": draft_count,
            }
        )
        remaining -= actual_commit
    if remaining:
        raise ValueError(f"{remaining} generated tokens were missing from the verifier log.")
    return rows


def main():
    args = parse_args()
    config = verify_checkpoint(args.draft, args.check_weight_sha256)

    import torch
    import transformers
    from deepspec.data.parser import encode_chat_messages
    from deepspec.eval.base_evaluator import resolve_stop_token_ids
    from deepspec.eval.dspark import Qwen3DSparkEvaluator
    from transformers import DynamicCache

    class ReferenceEvaluator(Qwen3DSparkEvaluator):
        def __init__(self):
            self.args = SimpleNamespace(
                target_name_or_path=str(args.target),
                draft_name_or_path=str(args.draft),
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                confidence_threshold=args.confidence_threshold,
            )
            self.device = torch.device("cuda:0")
            self.target_model, self.draft_model, self.tokenizer = self.build_models()
            self.physical_widths = []
            self.confidence_proposals = 0

        def _post_verify(self, proposal, verification):
            self.physical_widths.append(proposal.verify_input_ids.shape[1])
            self.confidence_proposals += proposal.confidence_logits is not None

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one CUDA GPU with BF16 support.")
    torch.manual_seed(980406)
    torch.cuda.set_device(0)
    evaluator = ReferenceEvaluator()
    if evaluator.draft_model.markov_head is None or evaluator.draft_model.confidence_head is None:
        raise RuntimeError("The DSpark checkpoint must load both the Markov and confidence heads.")
    if any(
        model.dtype != torch.bfloat16 for model in (evaluator.target_model, evaluator.draft_model)
    ):
        raise RuntimeError("Expected the target and draft to run in BF16.")

    eos = (
        None
        if args.fixed_output
        else resolve_stop_token_ids(evaluator.target_model, evaluator.tokenizer)
    )
    if args.prompts:
        prompt_data = args.prompts.read_bytes()
        prompt_rows = json.loads(prompt_data)["prompts"]
        prompt_sha256 = hashlib.sha256(prompt_data).hexdigest()
        chosen = [
            (str(prompt_rows[i]["id"]), torch.tensor([prompt_rows[i]["input_ids"]]))
            for i in args.prompt_indices
        ]
    else:
        prompt_sha256 = None
        chosen = [
            (
                name,
                encode_chat_messages(
                    evaluator.tokenizer,
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
            )
            for name, prompt in (SMOKE_PROMPTS[i] for i in args.prompt_indices)
        ]

    @torch.inference_mode()
    def autoregressive(inputs, max_tokens):
        cache = DynamicCache()
        prompt_len = inputs.shape[1]
        positions = torch.arange(prompt_len + max_tokens, device=inputs.device).unsqueeze(0)
        output = inputs
        emitted = []
        for offset in range(max_tokens):
            span = (
                positions[:, :prompt_len]
                if offset == 0
                else positions[:, prompt_len + offset - 1 : prompt_len + offset]
            )
            result = evaluator.target_model(
                input_ids=output,
                position_ids=span,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            output = result.logits.argmax(dim=-1)
            token = output.item()
            emitted.append(token)
            if eos and token in eos:
                break
        return emitted

    warmup_input = chosen[0][1].to(evaluator.device)
    warmup_tokens = min(8, args.max_new_tokens)
    evaluator.args.max_new_tokens = warmup_tokens
    evaluator.generate_one_sample(input_ids=warmup_input, stop_token_ids=eos)
    evaluator.args.max_new_tokens = args.max_new_tokens
    autoregressive(warmup_input, warmup_tokens)
    torch.cuda.synchronize()

    rows = []
    for prompt_id, cpu_inputs in chosen:
        inputs = cpu_inputs.to(evaluator.device)
        evaluator.physical_widths.clear()
        evaluator.confidence_proposals = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        sample = evaluator.generate_one_sample(input_ids=inputs, stop_token_ids=eos)
        torch.cuda.synchronize()
        speculative_seconds = time.perf_counter() - start
        peak_spec_allocated = torch.cuda.max_memory_allocated()

        start = time.perf_counter()
        ar_completion = autoregressive(inputs, args.max_new_tokens)
        torch.cuda.synchronize()
        autoregressive_seconds = time.perf_counter() - start
        prompt_len = inputs.shape[1]
        completion = sample.output_ids[0, prompt_len:].tolist()
        rounds = account_rounds(
            sample.accepted_draft_lengths,
            sample.acceptance_lengths,
            evaluator.physical_widths,
            len(completion),
        )
        row = {
            "id": prompt_id,
            "prompt_tokens": prompt_len,
            "speculative_seconds": speculative_seconds,
            "autoregressive_seconds": autoregressive_seconds,
            "peak_spec_allocated_bytes": peak_spec_allocated,
            "confidence_proposal_rounds": evaluator.confidence_proposals,
            "verify_rounds": rounds,
            "speculative_token_ids": completion,
            "autoregressive_token_ids": ar_completion,
            "first_token_mismatch": first_mismatch(completion, ar_completion),
        }
        rows.append(row)
        print(
            f"{prompt_id}: {len(completion)} output tokens, {len(rounds)} verify rounds, "
            f"{sum(entry['accepted_draft'] for entry in rounds)} accepted draft tokens, "
            f"first token mismatch {row['first_token_mismatch']}",
            flush=True,
        )

    all_rounds = [entry for row in rows for entry in row["verify_rounds"]]
    active_rounds = [entry for entry in all_rounds if entry["committed"]]
    summary = {
        "verify_rounds": len(all_rounds),
        "committing_verify_rounds": len(active_rounds),
        "physical_queries": sum(entry["physical_queries"] for entry in all_rounds),
        "speculative_output_tokens": sum(len(row["speculative_token_ids"]) for row in rows),
        "accepted_draft_tokens": sum(entry["accepted_draft"] for entry in all_rounds),
        "committed_tokens_in_verify_rounds": sum(entry["committed"] for entry in all_rounds),
        "identical_token_prompts": sum(row["first_token_mismatch"] is None for row in rows),
        "total_prompts": len(rows),
    }
    if active_rounds:
        summary["accepted_draft_per_committing_round"] = summary["accepted_draft_tokens"] / len(
            active_rounds
        )
        summary["committed_per_committing_round"] = summary[
            "committed_tokens_in_verify_rounds"
        ] / len(active_rounds)
    if all_rounds:
        summary["full_block_prefix_survival_including_terminal_overrun"] = (
            [
                sum(entry["accepted_before_output_cap"] >= depth for entry in all_rounds)
                / len(all_rounds)
                for depth in range(1, config["block_size"] + 1)
            ]
            if args.confidence_threshold == 0.0 and args.fixed_output
            else None
        )

    receipt = {
        "runtime": "DeepSpec reference evaluator with Transformers SDPA, BF16, single-request greedy",
        "deepspec_revision": DEEPSPEC_REVISION,
        "draft_revision": DRAFT_REVISION,
        "draft_expected_sha256": DRAFT_WEIGHT_SHA256,
        "draft_weight_sha256_verified": args.check_weight_sha256,
        "target_path": str(args.target.resolve()),
        "draft_path": str(args.draft.resolve()),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "confidence_threshold": args.confidence_threshold,
        "fixed_output": args.fixed_output,
        "stop_token_ids": eos,
        "prompt_file_sha256": prompt_sha256,
        "max_new_tokens": args.max_new_tokens,
        "max_proposed_candidates": config["block_size"],
        "max_physical_verify_queries_per_round": config["block_size"] + 1,
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

"""Recompute exact G0 prefixes from frozen Qwen weights in independent HF FP32 eager mode."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from benchmarks.next_correctness import recompute
from benchmarks.next_sglang_inputs import MODEL
from benchmarks.paired_rom import file_digest, load_model, save_json
from phase2.oracle_contract import digest, read_jsonl
from phase2.oracle_report import require


def cases(g0):
    summary_file = g0 / "g0_summary.json"
    events_file = g0 / "g0_q8_events.jsonl"
    summary = json.loads(summary_file.read_text())
    cap8 = next(r for r in summary["capabilities"] if r["cap"] == 8)
    require(summary["observed_trial_contracts_passed"] and cap8["event_sha256"] == file_digest(events_file),
            "A passed same-engine prefix audit with intact raw Q8 events is required")
    events = read_jsonl(events_file)
    focus = next(e for e in events if e["phase"] == "decode" and e["lookup"]["kind"] == "probe"
                 and e["rows"][0]["id"] == "q8.ordered.archived")
    rows = {}
    for row in focus["rows"]:
        name = row["id"].rpartition(".")[2]
        if name not in ("archived", "forced-stop", "natural-eos"):
            continue
        prefixes = row["prefix"]
        root = row["witness"][0]
        candidate_ids = summary["pair_ids"] if name == "archived" else root["top_ids"]
        identity = digest(prefixes)
        require(identity == row["prefix_sha256"], f"Exact archived input drift for {name}")
        rows[name] = dict(input_ids=prefixes, prefix_sha256=identity,
                          candidate_ids=candidate_ids, observed_q8_root=root)
    require("archived" in rows and "forced-stop" in rows, "Required observed prefixes are absent")
    return dict(source_g0_summary_sha256=file_digest(summary_file),
                source_g0_events_sha256=file_digest(events_file), rows=rows)


def storage_dtype():
    from safetensors import safe_open

    index = MODEL / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"]
    tensor_name = "model.embed_tokens.weight"
    with safe_open(MODEL / shards[tensor_name], framework="pt", device="cpu") as checkpoint:
        precision = checkpoint.get_slice(tensor_name).get_dtype()
    require(precision == "BF16", "The frozen embedding is no longer stored as BF16")
    return dict(checkpoint_index_sha256=file_digest(index), config_sha256=file_digest(MODEL / "config.json"),
                verified_checkpoint_tensor=tensor_name, checkpoint_storage_dtype=precision)


@torch.inference_mode()
def run(out, protocol):
    device = torch.device("cuda", 0)
    torch.set_float32_matmul_precision("highest")
    # Torch's allocator has no registered CUDA device before the first allocation.
    # Materialize the runtime before resetting its counters.
    torch.empty(1, device=device)
    free_before, total = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    # The existing loader widens the stored BF16 weights before moving them to CUDA.
    # Its attention path is independent of the production SGLang Triton path.
    model, _tokenizer = load_model(MODEL, "float32", device, "eager")
    dtypes = {str(param.dtype) for param in model.parameters() if param.is_floating_point()}
    devices = {str(param.device) for param in model.parameters()}
    require(dtypes == {"torch.float32"} and devices == {"cuda:0"} and model.config._attn_implementation == "eager",
            "The reference did not load the exact target into FP32 eager execution")
    require(torch.get_float32_matmul_precision() == "highest", "Full FP32 matmul did not stay enabled")
    memory = dict(free_before_bytes=free_before, device_total_bytes=total,
                  parameter_bytes=sum(tensor.numel() * tensor.element_size() for tensor in model.parameters()),
                  allocated_after_load_bytes=torch.cuda.memory_allocated(device))
    observations = {}
    for name, case in protocol["rows"].items():
        first, _ = recompute(model, case["input_ids"])
        second, _ = recompute(model, case["input_ids"])
        require(first.dtype == torch.float32 and first.shape == (model.config.vocab_size,)
                and torch.isfinite(first).all() and torch.equal(first, second),
                f"The repeated independent reference failed at {name}")
        vector = out / f"{name}_fp32_logits.npy"
        np.save(vector, first.numpy(), allow_pickle=False)
        restored = np.load(vector, allow_pickle=False)
        require(restored.dtype == np.float32 and np.array_equal(restored, first.numpy()),
                "The persisted full-vocabulary logits differ from the device readback")
        vals, ids = first.topk(5)
        pair = first[case["candidate_ids"]].tolist()
        observations[name] = dict(prefix_sha256=case["prefix_sha256"], input_tokens=len(case["input_ids"]),
                                  top_ids=ids.tolist(), top_scores=vals.tolist(), winner=int(first.argmax()),
                                  candidate_ids=case["candidate_ids"], candidate_scores=pair,
                                  signed_pair_margin=pair[0] - pair[1], repeated_bitwise_exact=True,
                                  vector_file=vector.name, vector_sha256=file_digest(vector), rows=len(first))
    memory.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    save_json(out / "g0_fp32_summary.json", dict(reference="HF eager full-prefix Qwen FP32, TF32 disabled",
              target=str(MODEL.resolve()), tensors=dtypes.pop(), torch_version=torch.__version__,
              memory=memory, case_protocol_sha256=file_digest(out / "g0_fp32_protocol.json"),
              observations=observations))
    print(json.dumps(observations), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g0-run", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = Path(os.environ["ROM_NEXT_RUN"])
    protocol = cases(args.g0_run) | storage_dtype()
    save_json(out / "g0_fp32_protocol.json", protocol)
    print("Verified exact prefixes", ", ".join(protocol["rows"]), flush=True)
    if not args.prepare_only:
        run(out, protocol)


if __name__ == "__main__":
    main()

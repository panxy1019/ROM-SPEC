"""Paired verification of learned rank-512 context fusion on fresh RTX 4090 traffic."""

import json
import random
from statistics import mean, median
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from aux_target_bank import LAYERS, ROOT, digest
from dspark_projected_reference_4090 import Reference, autoregression
from dspark_verify_width_4090 import crop_compatibility
from live_head_oracle_4090 import prompts as short_prompts
from long_context_4090 import prompts as long_prompts
from stage_public_teachers import PIN


TRAINED = ROOT / "shared_context_fit_4090_r1"
OUT = ROOT / "dspark_shared_context_service_4090.json"
ARMS = ("autoregressive", "official", "trained_pod512", "trained_joint512")
PREFIX = 512
HORIZON = 512
COUNT = 24


class FactorizedFusion(nn.Module):
    """Batched feature projections followed by the learned blockwise linear reconstruction."""

    def __init__(self, path, expected_sha, teacher="dspark"):
        super().__init__()
        if digest(path) != expected_sha:
            raise ValueError(f"Changed trained context map: {path.name}")
        packet = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        if (packet["rank"], tuple(packet["layers"]), packet["selected_step"]) != (512, LAYERS, 1200):
            raise ValueError("Unexpected frozen mapping or training budget")
        factors = packet["weights"]
        center, encoder, decoder, bias = (factors[k] for k in ("center", "encoder", "decoder", "origin"))
        if (center.shape, encoder.shape, decoder.shape, bias.shape) != (
            (5, 4096), (5, 4096, 512), (5, 512, 8192), (8192,)
        ):
            raise ValueError("Expected five shared encoders and two teacher decoders")
        start = ("dspark", "eagle").index(teacher) * 4096
        columns = slice(start, start + 4096)
        self.register_buffer("center", center.cuda())
        self.register_buffer("encoder", encoder.cuda())
        self.register_buffer("decoder", decoder[..., columns].reshape(-1, 4096).T.contiguous().cuda().bfloat16())
        self.register_buffer("bias", bias[columns].cuda().bfloat16())

    def coordinates(self, raw):
        centered = (raw.reshape(-1, 5, 4096).float() - self.center).transpose(0, 1)
        return torch.bmm(centered, self.encoder).transpose(0, 1).reshape(-1, 2560).to(raw.dtype)

    def forward(self, raw):
        fused = F.linear(self.coordinates(raw), self.decoder, self.bias)
        return fused.reshape(*raw.shape[:-1], 4096)


def selection():
    used = set(short_prompts(0, 112) + short_prompts(1024, 48))
    for name in ("long_context_4090_receipt.json", "context_train_long_receipt.json", "context_confirm_long_receipt.json"):
        receipt = json.loads((ROOT / name).read_text())
        used.update((row["id"], row["text"]) for row in receipt["prompt_spec"])
    selected = [dict(id=key, stratum=group, text=text) for key, group, text in long_prompts(COUNT, seed_start=66191)]
    previous_ids = {key for key, _ in used}
    previous_texts = {text for _, text in used}
    if (len({r["id"] for r in selected}) != COUNT
            or any(r["id"] in previous_ids or r["text"] in previous_texts for r in selected)):
        raise ValueError("Confirmation prompts overlap data or previously evaluated prompts")
    return selected


def sample(evaluator, fusion, ids, horizon):
    if fusion is None:
        return dict(tokens=autoregression(evaluator.target_model, ids, horizon))
    evaluator.draft_model.fc = fusion
    evaluator.args.max_new_tokens = horizon
    evaluator.physical.clear()
    result = evaluator.generate_one_sample(input_ids=ids, stop_token_ids=None)
    tokens = result.output_ids[0, ids.shape[1]:].tolist()
    accepted = result.accepted_draft_lengths
    if len(tokens) != horizon or len(accepted) != len(evaluator.physical):
        raise ValueError("The target output cannot be paired with exactly one declared verifier trace")
    if set(evaluator.physical) != {8} or not 0 <= min(accepted) <= max(accepted) <= 7:
        raise ValueError("The full official seven-draft-position verification contract changed")
    return dict(tokens=tokens, rounds=len(accepted), accepted=sum(accepted),
                verification_rows=sum(evaluator.physical), accepted_per_round=mean(accepted),
                realized_u=(len(tokens) - 1) / len(accepted))


def paired(rows, other, control):
    speed = [r["arms"][other]["tokens_per_second"] / r["arms"][control]["tokens_per_second"] for r in rows]
    gains = [r["arms"][other]["accepted_per_round"] - r["arms"][control]["accepted_per_round"] for r in rows]
    rng = random.Random(813123)
    speed_boot, gain_boot = [], []
    for _ in range(6000):
        held = rng.choices(range(len(rows)), k=len(rows))
        speed_boot.append(median(speed[i] for i in held))
        gain_boot.append(mean(gains[i] for i in held))
    return dict(median_speed_ratio=median(speed), speed_ci95=interval(speed_boot),
                mean_per_prompt_delta_A=mean(gains), delta_A_ci95=interval(gain_boot))


def interval(samples):
    ordered = sorted(samples)
    return [ordered[round(q * (len(ordered) - 1))] for q in (0.025, 0.975)]


@torch.inference_mode()
def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    crop_compatibility()
    torch.set_float32_matmul_precision("high")
    reference = "dspark_qwen3_8b_block7"
    public_sha = digest(ROOT / reference / "model.safetensors")
    if public_sha != PIN[reference][1]:
        raise ValueError("Official DSpark bytes changed")
    proof = json.loads((TRAINED / "dspark.json").read_text())
    if proof["checkpoint_sha256"] != public_sha:
        raise ValueError("The trained maps were fitted to a different official teacher")
    choices = selection()
    evaluator = Reference(reference)
    official_fc = evaluator.draft_model.fc
    checkpoint_hashes = {name: proof["training"][name]["checkpoint_sha256"] for name in ("pod512", "joint512")}
    fusions = {"autoregressive": None, "official": official_fc}
    fusions.update({f"trained_{name}": FactorizedFusion(TRAINED / f"{name}.pt", sha)
                    for name, sha in checkpoint_hashes.items()})
    rows = []
    for i, rec in enumerate(choices):
        encoded = evaluator.tokenizer.apply_chat_template(
            [dict(role="user", content=rec["text"])], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        user_ids = torch.tensor([encoded], device="cuda")
        burn = autoregression(evaluator.target_model, user_ids, PREFIX)
        inputs = torch.cat((user_ids, user_ids.new_tensor([burn])), dim=1)
        if not i:
            for arm in ARMS:
                sample(evaluator, fusions[arm], inputs, 16)
        offset = (i // 4 + i % 4) % len(ARMS)
        order = [ARMS[(offset + shift) % len(ARMS)] for shift in (0, 1, 3, 2)]
        arms = {}
        for name in order:
            torch.cuda.synchronize()
            start = perf_counter()
            row = sample(evaluator, fusions[name], inputs, HORIZON)
            torch.cuda.synchronize()
            row["seconds"] = perf_counter() - start
            row["tokens_per_second"] = HORIZON / row["seconds"]
            arms[name] = row
        expected = arms["autoregressive"]["tokens"]
        for row in arms.values():
            row["first_difference_from_autoregressive"] = next(
                (j for j, (a, b) in enumerate(zip(row["tokens"], expected, strict=True)) if a != b), None
            )
        rows.append(dict(id=rec["id"], stratum=rec["stratum"], input_ids=encoded,
                         prefix_new_tokens=burn, order=order, arms=arms))
        print(i + 1, rec["id"],
              {k: (round(v["tokens_per_second"], 2), round(v.get("accepted_per_round", 0), 3))
               for k, v in arms.items()}, flush=True)

    metrics = {}
    for name in ARMS:
        arms = [row["arms"][name] for row in rows]
        qualifies = name != "autoregressive"
        metrics[name] = dict(
            median_tokens_per_second=median(x["tokens_per_second"] for x in arms),
            exact_sequences=sum(x["first_difference_from_autoregressive"] is None for x in arms),
            accepted_per_round=sum(x["accepted"] for x in arms) / sum(x["rounds"] for x in arms) if qualifies else None,
            realized_u=sum(len(x["tokens"]) - 1 for x in arms) / sum(x["rounds"] for x in arms) if qualifies else None,
            fusion_logical_mib=(sum(t.numel() * t.element_size() for t in fusions[name].state_dict().values()) / (1 << 20)
                                if qualifies else None),
        )
    effects = {f"{left}_vs_{right}": paired(rows, left, right) for left, right in (
        ("trained_joint512", "trained_pod512"), ("trained_joint512", "official"), ("trained_pod512", "official")
    )}
    report = dict(hardware=torch.cuda.get_device_name(), target_receipt_sha256=digest(ROOT / "qwen_public_receipt.json"),
                  dspark_sha256=public_sha, context_checkpoint_sha256=checkpoint_hashes,
                  prefix_generated_tokens=PREFIX, horizon=HORIZON, rows=rows, metrics=metrics,
                  paired=effects, highest_allocated_mib=torch.cuda.max_memory_allocated() / (1 << 20),
                  scope="Sequential batch-one DeepSpec reference. The frozen target re-prefills the exact same "
                        "verified late prefix in every arm. All speculative runs retain the official backbone, head, "
                        "seven-token Markov block and full target verification. Timing includes re-prefill. The site "
                        "models and prompts are kept locally, and all three fusion variants are co-resident.")
    partial = OUT.with_suffix(".partial.json")
    with partial.open("x") as handle:
        json.dump(report, handle, indent=2)
    partial.rename(OUT)
    print(metrics, effects, flush=True)


if __name__ == "__main__":
    main()

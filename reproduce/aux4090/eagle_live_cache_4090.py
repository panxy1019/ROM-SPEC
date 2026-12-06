"""Measure a reduced verified EAGLE-3 cache inside the unmodified DeepSpec verifier."""

import argparse
import json
import random
from statistics import mean, median
import sys
from time import perf_counter
from types import MethodType, SimpleNamespace

import torch
import torch.nn.functional as F

from aux_target_bank import LAYERS, ROOT, TARGET, digest
from dspark_projected_reference_4090 import autoregression
from dspark_verify_width_4090 import crop_compatibility
from eagle_cache_far_4090 import token_budget
from eagle_cache_projection_4090 import KEEP, STEPS, FlashProjectedCache, FusedProjectedCache, fit
from stage_public_teachers import PIN


sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
from deepspec.eval.base_evaluator import generate_decoding_sample
from deepspec.eval.eagle3.evaluator import Qwen3Eagle3Evaluator
from deepspec.modeling.eagle3.qwen3.modeling import apply_rotary_pos_emb


TEACHER = "eagle3_qwen3_8b_ttt7"
RANK = 64
SPILL = 32
CONTEXT = 8192
HORIZON = 256
PROMPTS = 18
ARMS = ("autoregressive", "official", "projected")


class VerifiedProjectedCache(FusedProjectedCache):
    """Keep a rolling exact verified tail and isolate each temporary branch."""

    def __init__(self, pair, used, basis, rank, capacity):
        if not KEEP < used < capacity:
            raise ValueError("The experiment needs a long verified prefix and room for a proposal")
        super().__init__(pair, used, basis, rank)
        self.far_count = used - KEEP
        self.tail_verified = KEEP
        self.scratch_count = 0
        self.drafting = False
        self.spilled = 0
        self.spill_calls = 0
        self.far_storage = [
            x.new_empty((*x.shape[:-2], capacity - KEEP, x.shape[-1])) for x in self.old
        ]
        self.tail_storage = [
            x.new_empty((*x.shape[:-2], KEEP + SPILL + STEPS + 1, x.shape[-1])) for x in self.recent
        ]
        for dst, src in zip(self.far_storage, self.old, strict=True):
            dst[..., :self.far_count, :].copy_(src)
        for dst, src in zip(self.tail_storage, self.recent, strict=True):
            dst[..., :KEEP, :].copy_(src)
        self.refresh()

    @property
    def reserved_bytes(self):
        buffers = (*self.far_storage, *self.tail_storage)
        return sum(x.numel() * x.element_size() for x in buffers)

    def refresh(self):
        tail = self.tail_verified + self.scratch_count
        self.old = [x[..., :self.far_count, :] for x in self.far_storage]
        self.recent = [x[..., :tail, :] for x in self.tail_storage]
        self.length = self.far_count + tail

    def spill_verified(self, count):
        start, end = self.far_count, self.far_count + count
        remaining = self.tail_verified - count
        if end > self.far_storage[0].size(-2):
            raise ValueError("The projected cache exhausted its reserved context")
        for tail, far, (center, axis) in zip(self.tail_storage, self.far_storage, self.basis, strict=True):
            far[..., start:end, :].copy_((tail[..., :count, :] - center[:, None, :]) @ axis)
            tail[..., :remaining, :].copy_(tail[..., count:self.tail_verified, :].clone())
        self.far_count = end
        self.tail_verified = remaining
        self.spilled += count
        self.spill_calls += 1

    def append(self, key, value):
        count = key.size(-2)
        start = self.tail_verified + self.scratch_count
        if not 0 < count <= STEPS + 1 or start + count > self.tail_storage[0].size(-2):
            raise ValueError("The draft cache cannot append past the bound of one verifier block")
        if not self.drafting and self.scratch_count:
            raise ValueError("Discard speculative rows before appending target-verified rows")
        for dst, src in zip(self.tail_storage, (key, value), strict=True):
            dst[..., start:start + count, :].copy_(src)
        if self.drafting:
            self.scratch_count += count
        else:
            self.tail_verified += count
            spill = ((self.tail_verified - KEEP) // SPILL) * SPILL
            if spill:
                self.spill_verified(spill)
        self.refresh()

    def crop(self, length):
        if self.drafting or length != self.far_count + self.tail_verified:
            raise ValueError("A draft update must roll back to its exact prior verified length")
        self.scratch_count = 0
        self.refresh()

    def attend(self, query, key, value, scale):
        if query.size(-2) == 1:
            return super().attend(query, key, value, scale)
        # A noncausal committed extension evaluates a few query rows together.
        return FlashProjectedCache.attend(self, query, key, value, scale)


def install(draft):
    attention = draft.layers[0].self_attn
    original = attention.forward

    def forward(layer, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        if not isinstance(past_key_values, VerifiedProjectedCache):
            return original(hidden_states=hidden_states, position_embeddings=position_embeddings,
                            attention_mask=attention_mask, past_key_values=past_key_values, **kwargs)
        b, n = hidden_states.shape[:2]
        if b != 1 or attention_mask is not None or kwargs.get("is_causal"):
            raise ValueError("The verified-cache intervention requires a single request without a causal mask")
        q = layer.q_norm(layer.q_proj(hidden_states).view(b, n, -1, layer.head_dim)).transpose(1, 2)
        k = layer.k_norm(layer.k_proj(hidden_states).view(b, n, -1, layer.head_dim)).transpose(1, 2)
        v = layer.v_proj(hidden_states).view(b, n, -1, layer.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        result = past_key_values.attend(q, k, v, layer.scaling)
        return layer.o_proj(result.transpose(1, 2).reshape(b, n, -1).contiguous()), None

    attention.forward = MethodType(forward, attention)


def install_target_capture(target):
    """Expose only the target layer outputs that the fixed teacher consumes."""
    selected = {}
    capturing = False
    layers = target.model.layers
    original = target.forward

    def witness(index):
        def record(_module, _inputs, output):
            if capturing:
                selected[index + 1] = output[0] if isinstance(output, tuple) else output
        return record

    for index in LAYERS:
        layers[index].register_forward_hook(witness(index))

    def forward(_model, *args, output_hidden_states=None, **kwargs):
        nonlocal capturing
        if not output_hidden_states:
            return original(*args, output_hidden_states=output_hidden_states, **kwargs)
        capturing = True
        try:
            result = original(*args, output_hidden_states=False, **kwargs)
            if len(selected) != len(LAYERS):
                raise ValueError("The target did not supply the pinned five live decoder layers")
            result.hidden_states = tuple(selected.get(index) for index in range(len(layers) + 1))
            return result
        finally:
            selected.clear()
            capturing = False

    target.forward = MethodType(forward, target)


def verify_target_capture(target, tokenizer):
    ids = torch.tensor([tokenizer.encode("Verify the exact target hidden states and logits.",
                                        add_special_tokens=False)], device="cuda")
    options = dict(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    full = target(**options)
    install_target_capture(target)
    selected = target(**options)
    torch.testing.assert_close(full.logits, selected.logits, atol=0., rtol=0.)
    for index in LAYERS:
        torch.testing.assert_close(full.hidden_states[index + 1], selected.hidden_states[index + 1], atol=0., rtol=0.)
    print("The five captured target layers and target logits match the original forward exactly", flush=True)


class Reference(Qwen3Eagle3Evaluator):
    def __init__(self):
        self.device = torch.device("cuda", 0)
        self.args = SimpleNamespace(target_name_or_path=str(TARGET), draft_name_or_path=str(ROOT / TEACHER),
                                    max_new_tokens=HORIZON, temperature=0.)
        self.target_model, self.draft_model, self.tokenizer = self.build_models()
        if tuple(self.draft_model.target_layer_ids) != LAYERS or self.draft_model.ttt_length != STEPS:
            raise ValueError("The exact one-layer shifted EAGLE-3 teacher is required")
        if len(self.draft_model.layers) != 1:
            raise ValueError("Compressed verified extension is specific to the pinned one-layer teacher")

    def _init_context(self, **kwargs):
        context = super()._init_context(**kwargs)
        if self.arm == "projected":
            dense = context.draft_cache
            kv = dense.layers[0]
            context.draft_cache = VerifiedProjectedCache(
                (kv.keys, kv.values), dense.get_seq_length(), self.basis, RANK,
                kwargs["position_ids"].size(1),
            )
        self.active_cache = context.draft_cache
        return context

    def _propose(self, **kwargs):
        cache = kwargs["context"].draft_cache
        if isinstance(cache, VerifiedProjectedCache):
            if cache.scratch_count or cache.get_seq_length() != kwargs["start"]:
                raise ValueError("A proposal must begin at an unchanged verified boundary")
            cache.drafting = True
        return super()._propose(**kwargs)

    def _update(self, context, verification):
        cache = context.draft_cache
        if isinstance(cache, VerifiedProjectedCache):
            cache.drafting = False
        super()._update(context, verification)
        if cache.get_seq_length() != context.current_pos:
            raise ValueError("A commit changed the logical verifier boundary")

    def _post_verify(self, proposal, verification):
        self.widths.append(proposal.verify_input_ids.shape[1])
        cache = self.active_cache
        if isinstance(cache, VerifiedProjectedCache):
            allocated = cache.reserved_bytes
        else:
            pair = (cache.layers[0].keys, cache.layers[0].values)
            allocated = sum(x.untyped_storage().nbytes() for x in pair)
        self.visible_peak = max(self.visible_peak, allocated)

    def run_speculative(self, inputs, arm, horizon):
        self.arm = arm
        self.widths = []
        self.visible_peak = 0
        output = generate_decoding_sample(
            target_model=self.target_model, input_ids=inputs, max_new_tokens=horizon, temperature=0.,
            max_proposal_tokens=self.max_proposal_tokens, stop_token_ids=None, init_context=self._init_context,
            propose=self._propose, update=self._update, post_verify=self._post_verify,
        )
        tokens = output.output_ids[0, inputs.size(1):].tolist()
        if len(tokens) != horizon or set(self.widths) != {STEPS + 1} or len(self.widths) != output.verify_count:
            raise ValueError("The time measurement did not use the full declared target verification")
        raw = output.accepted_draft_lengths
        if not raw or max(raw) > STEPS or len(raw) != output.verify_count:
            raise ValueError("Accepted-token accounting changed")
        cache = self.active_cache
        result = dict(tokens=tokens, accepted=sum(raw), rounds=len(raw), accepted_per_round=mean(raw),
                      realized_u=(horizon - 1) / len(raw), verifier_rows=sum(self.widths),
                      peak_draft_cache_tensor_bytes=self.visible_peak,
                      spilled=cache.spilled if isinstance(cache, VerifiedProjectedCache) else 0)
        self.active_cache = None
        return result


def verify_rollover():
    rng = torch.Generator(device="cuda").manual_seed(7224)
    def features(n):
        return torch.randn(1, 2, n, 128, dtype=torch.bfloat16, device="cuda", generator=rng)
    basis = [(torch.zeros((2, 128), device="cuda", dtype=torch.bfloat16),
              torch.eye(128, device="cuda", dtype=torch.bfloat16).expand(2, -1, -1).contiguous())] * 2
    full = [features(KEEP + 8), features(KEEP + 8)]
    cache = VerifiedProjectedCache(full, KEEP + 8, basis, RANK, 512)
    for size, draft in [(7, True), (8, False), (8, False), (8, False), (7, True), (8, False), (1, True)]:
        chosen = [features(size), features(size)]
        cache.drafting = draft
        start = full[0].size(-2)
        if cache.scratch_count and not draft:
            cache.crop(start)
        proposed = [torch.cat((a, b), dim=-2) for a, b in zip(full, chosen, strict=True)]
        query = torch.randn(1, 8, size, 128, dtype=torch.bfloat16, device="cuda", generator=rng)
        observed = cache.attend(query, *chosen, 128 ** -.5)
        rebuilt = [p.clone() for p in proposed]
        for x in rebuilt:
            x[..., :cache.far_count, RANK:] = 0
        expected = F.scaled_dot_product_attention(query, *rebuilt, is_causal=False, enable_gqa=True)
        torch.testing.assert_close(observed, expected, atol=.008, rtol=.04)
        if not draft:
            full = proposed
            for x, p in zip(cache.old, full, strict=True):
                torch.testing.assert_close(x, p[..., :cache.far_count, :RANK], atol=0., rtol=0.)
    assert cache.spill_calls == 1 and cache.spilled == SPILL
    cache.drafting = False
    cache.crop(full[0].size(-2))
    for x, p in zip(cache.recent, full, strict=True):
        torch.testing.assert_close(x, p[..., cache.far_count:, :], atol=0., rtol=0.)
    print("A rejected branch never changed the exact verified tail or projected older cache", flush=True)


def compared(cases):
    a, b = ("projected", "official")
    ratios = [r["arms"][a]["tokens_per_second"] / r["arms"][b]["tokens_per_second"] for r in cases]
    differences = [r["arms"][a]["accepted_per_round"] - r["arms"][b]["accepted_per_round"] for r in cases]
    rng = random.Random(88413)
    samples = [rng.choices(range(len(cases)), k=len(cases)) for _ in range(6000)]
    def interval(series, statistic):
        values = sorted(statistic(series[i] for i in indices) for indices in samples)
        return [values[round(q * (len(values) - 1))] for q in (.025, .975)]
    return dict(paired_throughput_ratio=median(ratios), ratio_ci95=interval(ratios, median),
                mean_paired_delta_A=mean(differences), delta_A_ci95=interval(differences, mean),
                exact_output_pairs=sum(r["arms"][a]["tokens"] == r["arms"][b]["tokens"] for r in cases))


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-stem", default="eagle_live_cache_4090")
    args = cli.parse_args()
    if not args.output_stem.replace("_", "").isalnum():
        cli.error("Use a fresh site-local directory name")
    out = ROOT / args.output_stem
    out.mkdir(exist_ok=False)
    crop_compatibility()
    torch.set_float32_matmul_precision("high")
    teacher_hash = digest(ROOT / TEACHER / "model.safetensors")
    train = ROOT / "target_bank_train.pt"
    train_hash = digest(train)
    if teacher_hash != PIN[TEACHER][1] or train_hash != json.loads(
            (ROOT / "target_bank_receipt.json").read_text())["files"]["train"]["sha256"]:
        raise ValueError("Changed official weights or train-only KV calibration source")
    verify_rollover()
    evaluator = Reference()
    torch.cuda.synchronize()
    start = perf_counter()
    evaluator.basis, energy, calibrated = fit(evaluator.draft_model, train)
    torch.cuda.synchronize()
    calibration_seconds = perf_counter() - start
    basis_path = out / "basis.pt"
    torch.save(dict(axes=[(mean.cpu(), axes[..., :RANK].contiguous().cpu())
                          for mean, axes in evaluator.basis], train_sha256=train_hash,
                    teacher_sha256=teacher_hash, fit_positions=calibrated), basis_path)
    basis_hash = digest(basis_path)
    verify_target_capture(evaluator.target_model, evaluator.tokenizer)
    install(evaluator.draft_model)
    cases = []
    for i in range(PROMPTS):
        seed = 771771 + i
        ids, target_reference, records = token_budget(evaluator.tokenizer, seed, CONTEXT)
        inputs = torch.tensor([ids], device="cuda")
        if not i:
            for arm in ARMS:
                if arm == "autoregressive":
                    autoregression(evaluator.target_model, inputs, 16)
                else:
                    evaluator.run_speculative(inputs, arm, 16)
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        observed = {}
        for arm in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = perf_counter()
            row = (dict(tokens=autoregression(evaluator.target_model, inputs, HORIZON))
                   if arm == "autoregressive" else evaluator.run_speculative(inputs, arm, HORIZON))
            torch.cuda.synchronize()
            row["seconds"] = perf_counter() - begin
            row["tokens_per_second"] = HORIZON / row["seconds"]
            row["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
            observed[arm] = row
        baseline = observed["autoregressive"]["tokens"]
        for row in observed.values():
            row["exact_vs_autoregressive"] = row["tokens"] == baseline
        case = dict(seed=seed, input_ids=ids, target_reference=target_reference, input_records=records,
                    order=order, arms=observed)
        cases.append(case)
        with (out / "measured_cases.jsonl").open("a", encoding="utf-8") as raw:
            raw.write(json.dumps(case, separators=(",", ":")) + "\n")
        print(i + 1, seed, len(ids), {name: round(r["tokens_per_second"], 2) for name, r in observed.items()},
              "committed compression rows", observed["projected"]["spilled"], flush=True)
    measures = {}
    for arm in ARMS:
        rows = [r["arms"][arm] for r in cases]
        measures[arm] = dict(
            median_tokens_per_second=median(r["tokens_per_second"] for r in rows),
            exact_vs_autoregressive=sum(r["exact_vs_autoregressive"] for r in rows),
            median_peak_allocated_mib=median(r["peak_torch_allocated_bytes"] for r in rows) / 2**20,
        )
        if arm != "autoregressive":
            measures[arm]["accepted_per_round"] = sum(r["accepted"] for r in rows) / sum(r["rounds"] for r in rows)
            measures[arm]["median_draft_cache_mib"] = median(r["peak_draft_cache_tensor_bytes"] for r in rows) / 2**20
    packet = dict(metrics=measures, effects=compared(cases), cases=cases, hardware=torch.cuda.get_device_name(),
                  target_sha256=digest(ROOT / "qwen_public_receipt.json"), train_sha256=train_hash,
                  teacher_sha256=teacher_hash, fit_positions=calibrated, calibration_energy=energy,
                  calibration_seconds=calibration_seconds,
                  axes_sha256=basis_hash, nominal_context=CONTEXT, horizon=HORIZON, rank=RANK, exact_tail=KEEP,
                  target_verifier="Pinned local DeepSpec 005e03b81cec38b7da6399833d609ee89a2587f2",
                  scope="Sequential BF16 end-to-end after warmup, with official target verification and "
                        "physical width eight. Fixed output length. Timing includes full prefill, initial "
                        "dense draft prefill and conversion, tentative branches, rollback and commits. "
                        "Both speculative arms capture the same five real target feature layers. "
                        "Rank reduction changes only the older verified drafter cache. The draft-cache "
                        "allocation excludes calibration axes and model weights. Full Torch peak includes those.")
    path = out / "report.json"
    partial = path.with_suffix(".pending")
    partial.write_text(json.dumps(packet, indent=2), encoding="utf-8")
    partial.replace(path)
    print(measures, packet["effects"], flush=True)


if __name__ == "__main__":
    main()

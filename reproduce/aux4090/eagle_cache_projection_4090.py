"""Measure POD-compressed EAGLE-3 draft KV on unchanged, verified long target prefixes."""

import argparse
import json
from statistics import median
import sys
from time import perf_counter
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from aux_target_bank import LAYERS, ROOT, digest
from long_context_4090 import BANK, RECEIPT
from stage_public_teachers import PIN

OFFSETS = (128, 512, 1024)
RANKS = (32, 64, 96)
KEEP = 192
STEPS = 7
OUTPUT = ROOT / "eagle_cache_projection_4090.json"
FLASH_OUTPUT = ROOT / "eagle_cache_flash_4090.json"
FUSED_OUTPUT = ROOT / "eagle_cache_fused_4090.json"


def prefetched(model, row, features):
    source = torch.cat((row["initial"], row["generated"])).cuda().long()
    inputs = row[features].flatten(1).cuda()[None]
    positions = torch.arange(inputs.size(1), device="cuda")[None]
    cache = DynamicCache()
    states = model(input_ids=source[1:][None], hidden_states=inputs,
                   position_ids=positions, use_cache=True, past_key_values=cache,
                   attention_mask=torch.ones_like(positions))
    if len(cache.layers) != 1 or cache.get_seq_length() != source.numel() - 1:
        raise ValueError("Expected the exact shifted one-layer verified cache")
    pair = cache.layers[0].keys, cache.layers[0].values
    return source, states, pair


@torch.inference_mode()
def fit(model, bank):
    first, second = [None, None], [None, None]
    count = 0
    for row in torch.load(bank, map_location="cpu", mmap=True, weights_only=True):
        _, _, kv = prefetched(model, row, "history")
        count += kv[0].size(-2)
        for j, x in enumerate(kv):
            feature = x[0].float()
            sums = feature.sum(dim=1)
            outer = feature.transpose(-1, -2) @ feature
            first[j] = sums if first[j] is None else first[j] + sums
            second[j] = outer if second[j] is None else second[j] + outer
    pairs, energy = [], []
    for total, moments in zip(first, second, strict=True):
        mean = total / count
        covariance = moments / count - mean[:, :, None] * mean[:, None, :]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        pairs.append((mean.to(torch.bfloat16), eigenvectors.flip(-1).to(torch.bfloat16)))
        eigenvalues = eigenvalues.clamp_min(0).flip(-1)
        energy.append({str(r): (eigenvalues[:, :r].sum(-1) / eigenvalues.sum(-1)).tolist() for r in RANKS})
    return pairs, energy, count


class ProjectedCache:
    """Verified older rows remain in two low-rank arrays. The recent/temporary rows remain exact."""

    def __init__(self, pair, used, basis, rank):
        far = max(0, used - KEEP) if rank else 0
        self.length = used
        self.rank = rank
        self.recent = [p[..., far:used, :].contiguous() for p in pair]
        self.old = []
        self.basis = []
        if far:
            for stream, (center, full) in zip(pair, basis, strict=True):
                axis = full[:, :, :rank].contiguous()
                reduced = (stream[..., :far, :] - center[:, None, :]) @ axis
                self.basis.append((center, axis))
                self.old.append(reduced.contiguous())

    def get_seq_length(self):
        return self.length

    @property
    def storage_bytes(self):
        return sum(p.numel() * p.element_size() for p in (*self.old, *self.recent))

    def append(self, key, value):
        self.recent = [torch.cat((now, entry), dim=-2)
                       for now, entry in zip(self.recent, (key, value), strict=True)]
        self.length += key.size(-2)

    def attend(self, query, key, value, scale):
        self.append(key, value)
        # [B, KV heads, query heads per KV head, query tokens, head dimension]
        group = query.reshape(query.size(0), key.size(1), -1, query.size(-2), query.size(-1))
        dense_scores = (group @ self.recent[0][:, :, None].mT).float()
        if not self.old:
            p = torch.softmax(dense_scores * scale, dim=-1).to(query.dtype)
            return (p @ self.recent[1][:, :, None]).reshape_as(query)
        mk, dk = self.basis[0]
        mv, dv = self.basis[1]
        new = group @ dk[:, None]
        prefix_scores = (new @ self.old[0][:, :, None].mT).float()
        prefix_scores += (group @ mk[:, None, :, None]).float()
        prob = torch.softmax(torch.cat((prefix_scores, dense_scores), dim=-1) * scale, dim=-1).to(query.dtype)
        original, recent = prob.split((self.old[0].size(-2), self.recent[0].size(-2)), dim=-1)
        old_result = (original @ self.old[1][:, :, None]) @ dv[:, None].mT
        old_result += original.float().sum(dim=-1, keepdim=True).to(query.dtype) * mv[:, None, None, :]
        return (old_result + recent @ self.recent[1][:, :, None]).reshape_as(query)


def flash_block(query, key, value, scale):
    result, log_mass, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        query, key, value, 0., False, False, scale=scale,
    )
    return result, log_mass[:, :, :query.size(-2)]


class FlashProjectedCache(ProjectedCache):
    """Attend separately to the reduced prefix and the exact recent and branch rows."""

    def attend(self, query, key, value, scale):
        self.append(key, value)
        recent, recent_log_mass = flash_block(query, *self.recent, scale)
        if not self.old:
            return recent
        mk, dk = self.basis[0]
        mv, dv = self.basis[1]
        group = query.reshape(query.size(0), key.size(1), -1, query.size(-2), query.size(-1))
        old_query = (group @ dk[:, None]).reshape(*query.shape[:-1], self.rank)
        old, old_log_mass = flash_block(old_query, *self.old, scale)
        # The centered key term is constant within the old prefix. It affects
        # the total prefix probability but cancels in its local softmax.
        shift = (group.float() @ mk[:, None, :, None].float()).reshape_as(old_log_mass)
        prefix_mass = torch.sigmoid(old_log_mass + shift * scale - recent_log_mass)[..., None]
        old_group = old.reshape(*group.shape[:-1], self.rank)
        prefix = (old_group.float() @ dv[:, None].mT.float() + mv[:, None, None, :].float()).reshape_as(query)
        return (recent.float() + prefix_mass * (prefix - recent.float())).to(query.dtype)


class FusedProjectedCache(FlashProjectedCache):
    """Preserve the two attention dispatches and fuse their surrounding transforms."""

    def attend(self, query, key, value, scale):
        from eagle_cache_kernels import project_query, restore_and_mix

        self.append(key, value)
        recent, recent_log_mass = flash_block(query, *self.recent, scale)
        if not self.old:
            return recent
        mk, dk = self.basis[0]
        mv, dv = self.basis[1]
        old_query, shift = project_query(query, dk, mk)
        old, old_log_mass = flash_block(old_query, *self.old, scale)
        return restore_and_mix(old, recent, old_log_mass, recent_log_mass, dv, mv, shift, scale)


def verify_flash(basis, implementation=FlashProjectedCache):
    scale = 128 ** -.5
    seed = torch.Generator(device="cuda").manual_seed(791)
    errors = {}
    for distribution in ("centered", "shifted"):
        for rank in RANKS:
            source = [
                torch.randn((1, 8, 1024, 128), device="cuda", dtype=torch.bfloat16, generator=seed)
                for _ in range(2)
            ]
            if distribution == "centered":
                source = [value + center[:, None, :] for value, (center, _) in zip(source, basis, strict=True)]
            query = torch.randn((1, 32, 1, 128), device="cuda", dtype=torch.bfloat16, generator=seed)
            latest = [rows[..., 1023:, :] for rows in source]
            fused = implementation(source, 1023, basis, rank)
            manual = ProjectedCache(source, 1023, basis, rank)
            actual = fused.attend(query, *latest, scale).float()
            baseline = manual.attend(query, *latest, scale).float()
            restored = []
            for latent, recent, (center, axis) in zip(fused.old, fused.recent, fused.basis, strict=True):
                exact_rows = latent.float() @ axis.float().mT + center[:, None, :].float()
                restored.append(torch.cat((exact_rows, recent.float()), dim=-2).repeat_interleave(4, dim=1))
            logits = (query.float() @ restored[0].mT) * scale
            reference = logits.softmax(-1) @ restored[1]
            if distribution == "centered":
                torch.testing.assert_close(actual, reference, rtol=.02, atol=.004)
            fused_error, manual_error = (x - reference for x in (actual, baseline))
            fused_rmse = fused_error.square().mean().sqrt().item()
            manual_rmse = manual_error.square().mean().sqrt().item()
            if fused_rmse > 1.25 * manual_rmse + .0003:
                raise ValueError(f"Flash KV projection increases BF16 error at rank {rank}:"
                                 f" {fused_rmse:.6f} versus {manual_rmse:.6f}")
            errors[f"{distribution}-{rank}"] = dict(
                flash_rmse=fused_rmse, manual_rmse=manual_rmse,
                flash_max=fused_error.abs().amax().item(), manual_max=manual_error.abs().amax().item(),
            )
    return errors


def make_cache(arm, pair, anchor, basis):
    if arm == "native":
        cache = DynamicCache()
        cache.update(pair[0][..., :anchor, :].contiguous(), pair[1][..., :anchor, :].contiguous(), 0)
        size = sum(p[..., :anchor, :].numel() * p.element_size() for p in pair)
        return cache, size
    if arm.startswith("flash"):
        cache = FlashProjectedCache(pair, anchor, basis, int(arm.removeprefix("flash")))
    elif arm.startswith("fused"):
        cache = FusedProjectedCache(pair, anchor, basis, int(arm.removeprefix("fused")))
    else:
        rank = 0 if arm == "dense_math" else int(arm.removeprefix("pod"))
        cache = ProjectedCache(pair, anchor, basis, rank)
    return cache, cache.storage_bytes


def activate(model, apply_rotary):
    attention = model.layers[0].self_attn
    original = attention.forward

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, **kwargs):
        if not isinstance(past_key_values, ProjectedCache):
            return original(hidden_states=hidden_states, position_embeddings=position_embeddings,
                            attention_mask=attention_mask, past_key_values=past_key_values, **kwargs)
        if attention_mask is not None or hidden_states.size(1) != 1:
            raise ValueError("A cache intervention is valid only for a single known branch step")
        b, n = hidden_states.shape[:2]
        q = self.q_norm(self.q_proj(hidden_states).view(b, n, -1, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(b, n, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, n, -1, self.head_dim).transpose(1, 2)
        q, k = apply_rotary(q, k, *position_embeddings)
        result = past_key_values.attend(q, k, v, self.scaling)
        return self.o_proj(result.transpose(1, 2).reshape(b, n, -1).contiguous()), None

    attention.forward = MethodType(forward, attention)


def decode(model, state, cache, anchor):
    words = []
    for i in range(STEPS):
        token = model.compute_logits(state).argmax(dim=-1)
        words.append(token)
        if i + 1 < STEPS:
            state = model(hidden_states=state, input_ids=token, position_ids=token.new_full((1, 1), anchor+i),
                          use_cache=True, past_key_values=cache)
    return torch.cat(words, dim=-1)[0]


def outcome(rows):
    totals = {}
    for position in OFFSETS:
        cases = [row for row in rows if row["offset"] == position]
        native = sum(case["arms"]["native"]["accepted"] for case in cases)
        totals[str(position)] = {}
        for arm in cases[0]["arms"]:
            measured = [case["arms"][arm] for case in cases]
            result = dict(
                anchors=len(measured), A=sum(row["accepted"] for row in measured) / len(measured),
                A_retention=sum(row["accepted"] for row in measured) / native if native else None,
                A_exact_agreement=sum(a["accepted"] == ref["arms"]["native"]["accepted"]
                                      for a, ref in zip(measured, cases, strict=True)) / len(measured),
                exact_proposal_agreement=sum(a["tokens"] == ref["arms"]["native"]["tokens"]
                                             for a, ref in zip(measured, cases, strict=True)) / len(cases),
                median_cache_bytes=median(row["cache_bytes"] for row in measured),
                paired_median_decode_ratio=median(row["decode_s"] / ref["arms"]["native"]["decode_s"]
                                                 for row, ref in zip(measured, cases, strict=True)),
            )
            totals[str(position)][arm] = result
    return totals


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=int, default=32)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--flash", action="store_true")
    variants.add_argument("--kernel-fusion", action="store_true")
    parser.add_argument("--trials", type=int, default=1)
    opts = parser.parse_args()
    if not 1 <= opts.prompts <= 40 or opts.trials < 1:
        parser.error("Use between one and forty distinct existing auxiliary prompts and positive trial counts")
    sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model, apply_rotary_pos_emb

    tag = "eagle3_qwen3_8b_ttt7"
    weights = digest(ROOT / tag / "model.safetensors")
    train = ROOT / "target_bank_train.pt"
    receipt = json.loads((ROOT / "target_bank_receipt.json").read_text())
    check = json.loads(RECEIPT.read_text())
    if (weights != PIN[tag][1] or digest(train) != receipt["files"]["train"]["sha256"]
            or digest(BANK) != check["bank_sha256"]):
        raise ValueError("Changed teacher or auxiliary trajectory bank")
    model = Qwen3Eagle3Model.from_pretrained(
        ROOT / tag, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()
    if tuple(model.target_layer_ids) != LAYERS or model.ttt_length != STEPS:
        raise ValueError("Changed EAGLE teacher semantics")
    basis, fit_energy, examples = fit(model, train)
    activate(model, apply_rotary_pos_emb)
    kinds = ("native", "dense_math", *(f"pod{r}" for r in RANKS))
    flash_check = None
    if opts.flash or opts.kernel_fusion:
        implementation = FusedProjectedCache if opts.kernel_fusion else FlashProjectedCache
        flash_check = verify_flash(basis, implementation)
        print("FP32 reconstructed-attention check", flash_check, flush=True)
        kinds = (("native", "pod96", "flash96", "fused96") if opts.kernel_fusion else
                 ("native", "dense_math", "pod96", "flash96", "flash64"))
    rows = []
    for index, row in enumerate(torch.load(BANK, map_location="cpu", mmap=True, weights_only=True)[:opts.prompts]):
        source, hidden, pair = prefetched(model, row, "hidden")
        truth = row["generated"].cuda()
        valid = truth.eq(row["replayed"].cuda())
        for off in OFFSETS:
            known = valid[off + 1:off + STEPS + 1]
            if known.numel() != STEPS or not bool(known[0]):
                continue
            anchor = len(row["initial"]) + off
            expected = source[anchor + 1:anchor + STEPS + 1]
            state = hidden[:, anchor - 1:anchor]
            if (opts.flash or opts.kernel_fusion) and not rows:
                for arm in kinds:
                    warm_cache, _ = make_cache(arm, pair, anchor, basis)
                    decode(model, state, warm_cache, anchor)
            trials = {arm: [] for arm in kinds}
            for trial in range(opts.trials):
                shift = (index + OFFSETS.index(off) + trial) % len(kinds)
                for arm in kinds[shift:] + kinds[:shift]:
                    torch.cuda.synchronize()
                    started = perf_counter()
                    cache, size = make_cache(arm, pair, anchor, basis)
                    torch.cuda.synchronize()
                    ready = perf_counter()
                    guess = decode(model, state, cache, anchor)
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - ready
                    proposed = guess.tolist()
                    accepted = int((guess.eq(expected) & known).cumprod(-1).sum())
                    trials[arm].append(dict(accepted=accepted, tokens=proposed, cache_bytes=size,
                                            build_s=ready-started, decode_s=elapsed))
            arms = {}
            for arm, measures in trials.items():
                if any(row["tokens"] != measures[0]["tokens"] for row in measures):
                    raise ValueError(f"Repeated greedy proposals changed for {arm}")
                arms[arm] = dict(measures[0], build_s=median(x["build_s"] for x in measures),
                                 decode_s=median(x["decode_s"] for x in measures))
            rows.append(dict(id=row["id"], offset=off, verified_steps=int(known.cumprod(-1).sum()), arms=arms))
        if (index + 1) % 8 == 0:
            print(f"{index+1} unchanged prefixes passed through official recursion", flush=True)
    result = dict(
        hardware=torch.cuda.get_device_name(0), fit_positions=examples, verified_dense_window=KEEP,
        checkpoint_sha256=weights, calibration_sha256=receipt["files"]["train"]["sha256"],
        heldout_sha256=check["bank_sha256"], energy_by_key_and_value_head=fit_energy,
        basis_bytes_by_rank={str(r): sum(m.numel()*m.element_size()+
                              b[..., :r].numel()*b.element_size() for m,b in basis) for r in RANKS},
        totals=outcome(rows), cases=rows, trials_each=opts.trials,
        scope="Auxiliary DeepSpec teacher decode, normalized post-RoPE K and V coordinate bases fitted "
              "on separate local training paths. Head and target labels stay unchanged. Timing covers "
              "serial draft generation only. A dense manual-attention control isolates numerical dispatch.",
    )
    output = OUTPUT
    if opts.flash or opts.kernel_fusion:
        output = FUSED_OUTPUT if opts.kernel_fusion else FLASH_OUTPUT
        result["flash_reconstruction_error"] = flash_check
        result["scope"] += (
            " Flash arms use two grouped-query FlashAttention dispatches and combine their exact"
            " softmax log masses, without reconstructing old key and value rows."
        )
    if opts.kernel_fusion:
        result["scope"] += " Fused arms combine query projection with key centering and value recovery with output mixing."
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for offset, values in result["totals"].items():
        print(offset, {k: (round(v["A"], 3), int(v["median_cache_bytes"]),
                           round(v["paired_median_decode_ratio"], 3)) for k,v in values.items()}, flush=True)


if __name__ == "__main__":
    main()

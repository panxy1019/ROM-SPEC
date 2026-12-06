"""Compare packed and scalar official EAGLE-3 captures on independently generated prefixes."""

from copy import deepcopy
import json
from statistics import median
import sys
from time import perf_counter

import torch
from torch.nn.functional import cosine_similarity
from transformers import DynamicCache

from aux_target_bank import LAYERS, ROOT, digest
from eagle_rollout import packed_rollout
from long_context_4090 import BANK, RECEIPT
from stage_public_teachers import PIN


@torch.inference_mode()
def scalar(model, latent, cache, anchors, truth):
    count, steps = truth.shape
    results = []
    for free in (False, True):
        mode = []
        for a, target in zip(anchors.tolist(), truth, strict=True):
            local = deepcopy(cache)
            remove = local.get_seq_length() - a
            if remove:
                local.crop(-remove)
            state = latent[:, a - 1:a]
            visible = []
            for k in range(steps):
                normalized = model.norm(state[:, 0])
                logits = model.lm_head(normalized)
                visible.append((normalized, logits))
                if k + 1 < steps:
                    word = logits.argmax(-1) if free else target[k:k + 1]
                    state = model(hidden_states=state, input_ids=word[:, None],
                                  position_ids=truth.new_full((1, 1), a + k),
                                  past_key_values=local, use_cache=True)
            mode.append(visible)
        results.extend(mode)
    return [
        tuple(torch.cat([results[i][k][j] for i in range(2 * count)]) for j in range(2))
        for k in range(steps)
    ]


@torch.inference_mode()
def main():
    sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model

    tag = "eagle3_qwen3_8b_ttt7"
    checkpoint = digest(ROOT / tag / "model.safetensors")
    if checkpoint != PIN[tag][1]:
        raise ValueError("Unexpected EAGLE-3 teacher")
    short_path = ROOT / "target_bank_development.pt"
    short_receipt = json.loads((ROOT / "target_bank_receipt.json").read_text())
    long_receipt = json.loads(RECEIPT.read_text())
    if digest(short_path) != short_receipt["files"]["development"]["sha256"] or digest(BANK) != long_receipt["bank_sha256"]:
        raise ValueError("A target prefix bank changed")
    model = Qwen3Eagle3Model.from_pretrained(
        ROOT / tag, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()
    if tuple(model.target_layer_ids) != LAYERS:
        raise ValueError("Unexpected target layer epochs")
    stats = []
    for lane, path in (("short", short_path), ("long", BANK)):
        rows = torch.load(path, map_location="cpu", mmap=True, weights_only=True)[:16]
        for row in rows:
            initial, generated = row["initial"], row["generated"]
            source = torch.cat((initial, generated)).cuda().long()
            history = row["history" if lane == "short" else "hidden"].flatten(1).cuda()[None]
            length = len(generated)
            possible = (0, 3, 12, 32, 96, 128, 256, 512, 768, 1024, length - 8)
            offset = sorted({i for i in possible if 0 <= i <= length - 8})
            if len(offset) < 2:
                continue
            anchors = source.new_tensor([len(initial) + i for i in offset])
            truth = source[anchors[:, None] + 1 + torch.arange(7, device=source.device)]
            cache = DynamicCache()
            positions = torch.arange(history.shape[1], device=source.device)[None]
            latent = model(hidden_states=history, input_ids=source[1:][None], position_ids=positions,
                           past_key_values=cache, use_cache=True, attention_mask=torch.ones_like(positions))
            timing, result = {}, {}
            order = ("scalar", "packed") if len(stats) % 2 == 0 else ("packed", "scalar")
            for mode in order:
                torch.cuda.synchronize()
                start = perf_counter()
                if mode == "scalar":
                    result[mode] = scalar(model, latent, cache, anchors, truth)
                else:
                    result[mode] = list(packed_rollout(model, latent, cache, anchors, truth))
                torch.cuda.synchronize()
                timing[mode] = perf_counter() - start
            count = len(anchors)
            dense, packed = result["scalar"], result["packed"]
            old = torch.stack([scores.argmax(-1) for _, scores in dense], 1)
            new = torch.stack([scores.argmax(-1) for _, scores in packed], 1)
            ref_a = old[count:].eq(truth).cumprod(-1).sum(-1)
            new_a = new[count:].eq(truth).cumprod(-1).sum(-1)
            deep_state = torch.cat([a[:count] for a, _ in dense]).float()
            packed_state = torch.cat([a[:count] for a, _ in packed]).float()
            old_probs = torch.stack([torch.logsumexp(b.float(), dim=-1) for _, b in dense], 1)
            new_probs = torch.stack([torch.logsumexp(b.float(), dim=-1) for _, b in packed], 1)
            record = dict(
                id=row["id"], lane=lane, context=history.shape[1], anchors=count, timing=timing,
                first_equal=int(old[:count, 0].eq(new[:count, 0]).sum()),
                forced_equal=int(old[:count].eq(new[:count]).sum()),
                full_accept=sum(ref_a.tolist()), packed_accept=sum(new_a.tolist()),
                accepted_prefix_agreement=int(ref_a.eq(new_a).sum()),
                normalized_state_min_cosine=float(cosine_similarity(deep_state, packed_state).min()),
                mean_log_normalizer_delta=float((old_probs[:count] - new_probs[:count]).abs().mean()),
            )
            stats.append(record)
            print(lane, record["id"], count, round(timing["scalar"] / timing["packed"], 2),
                  record["accepted_prefix_agreement"], flush=True)
    totals = {}
    for lane in ("short", "long"):
        scope = [case for case in stats if case["lane"] == lane]
        total = sum(row["anchors"] for row in scope)
        totals[lane] = dict(
            prompts=len(scope), anchors=total,
            paired_median_wall_speedup=median(row["timing"]["scalar"] / row["timing"]["packed"] for row in scope),
            first_agreement=sum(row["first_equal"] for row in scope) / total,
            forced_token_agreement=sum(row["forced_equal"] for row in scope) / (7 * total),
            accept_length_agreement=sum(row["accepted_prefix_agreement"] for row in scope) / total,
            scalar_A=sum(row["full_accept"] for row in scope) / total,
            packed_A=sum(row["packed_accept"] for row in scope) / total,
            minimum_state_cosine=min(row["normalized_state_min_cosine"] for row in scope),
            mean_log_normalizer_delta=sum(row["mean_log_normalizer_delta"] for row in scope) / len(scope),
        )
    report = dict(device=torch.cuda.get_device_name(0), teacher_sha256=checkpoint,
                  code_sha256=digest(ROOT / "eagle_rollout.py"), totals=totals, cases=stats,
                  scope="Same verified prefill cache. Uses exact absolute RoPE positions and separately masked "
                        "temporary branches. Wall clock includes graph-independent Python and cache work after prefill.")
    (ROOT / "eagle_packed_anchors_4090.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(totals, flush=True)


if __name__ == "__main__":
    main()

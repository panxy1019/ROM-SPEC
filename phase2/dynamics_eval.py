"""Same-prefix observation, one-step, rollout, and actual token feedback diagnostics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.fit_rom import load_frozen_head
from benchmarks.next_oracle import MODEL
from benchmarks.next_output_metric import resampling
from benchmarks.paired_rom import file_digest


@dataclass
class FrozenHead:
    weight: torch.Tensor
    bias: torch.Tensor | None
    ids: torch.Tensor
    shortlist: torch.Tensor
    short_bias: torch.Tensor | None
    local: torch.Tensor
    sources: dict


def frozen_head(ids):
    _, weight, bias = load_frozen_head(MODEL)
    cpu_ids = ids.cpu()
    short_bias = None if bias is None else bias[cpu_ids].to(device=ids.device, dtype=torch.float32)
    local = torch.full((len(weight),), -100, device=ids.device, dtype=torch.long)
    local[ids] = torch.arange(len(ids), device=ids.device)
    index = MODEL / "model.safetensors.index.json"
    config = MODEL / "config.json"
    return FrozenHead(
        weight, bias, ids, weight[cpu_ids].to(device=ids.device, dtype=torch.float32),
        short_bias, local, {str(path): file_digest(path) for path in (config, index) if path.exists()},
    )


def full_projected_top5(exact, decoder, mean, head, adjustment=None):
    flat = exact.flatten(0, -2)
    device = flat.device
    best = torch.full((len(flat), 5), -torch.inf, device=device)
    best_ids = torch.zeros_like(best, dtype=torch.long)
    global_score = best[:, 0].clone()
    global_id = best_ids[:, 0].clone()
    for start, source in enumerate(head.weight.split(8192)):
        first = start * 8192
        w = source.to(device=device, dtype=torch.float32)
        b = None if head.bias is None else head.bias[first:first + len(w)].to(device=device, dtype=torch.float32)
        projected = w @ decoder
        if adjustment is not None:
            included = (head.ids >= first) & (head.ids < first + len(w))
            projected[head.ids[included] - first] += adjustment[included]
        logits = F.linear(flat, projected, F.linear(mean, w, b))
        score, ix = logits.max(dim=1)
        global_id = torch.where(score > global_score, ix + first, global_id)
        global_score = torch.maximum(score, global_score)
        scores, ids = logits.topk(5, dim=1)
        combined_ids = torch.cat((best_ids, ids + first), dim=1)
        best, positions = torch.cat((best, scores), dim=1).topk(5, dim=1)
        best_ids = combined_ids.gather(1, positions)
    return global_id.reshape(exact.shape[:-1]), best_ids.reshape(*exact.shape[:-1], 5)


def free_rollout(transition, initial, past, known, consumed, targets, embedding, ids, projected, bias, eos):
    n, horizon = targets.shape
    coords = initial.new_zeros(n, horizon, initial.shape[-1])
    attempted = torch.zeros_like(targets, dtype=torch.bool)
    matched = torch.zeros_like(attempted)
    choices = torch.full_like(targets, -1)
    censored = torch.zeros_like(attempted)
    eos_stops = torch.zeros_like(attempted)
    active = torch.arange(n, device=targets.device)
    z, previous, available, token = initial, past, known, consumed[:, 0]
    for k in range(horizon):
        if not len(active):
            break
        next_z = transition(z, embedding[token], previous, available)
        predicted = ids[F.linear(next_z, projected, bias).argmax(dim=-1)]
        hit = predicted.eq(targets[active, k])
        coords[active, k] = next_z
        attempted[active, k] = True
        matched[active, k] = hit
        choices[active, k] = predicted
        stopped = hit & torch.isin(predicted, eos)
        eos_stops[active, k] = stopped
        if k + 1 < horizon:
            follows_archive = predicted.eq(consumed[active, k + 1])
            censored[active, k] = hit & ~stopped & ~follows_archive
            carry = hit & ~stopped & follows_archive
            active, z, previous, token = active[carry], next_z[carry], z[carry], predicted[carry]
            available = torch.ones_like(token, dtype=torch.bool)
    return coords, attempted, matched, censored, eos_stops, choices


def summary(hit, attempted, censored, eos_stops):
    survival = hit.long().cumprod(dim=1)
    prefix = survival.sum(dim=1)
    count = int(attempted.sum())
    return dict(
        positions=count, per_depth_attempts=attempted.sum(dim=0).tolist(),
        top1=float(hit.sum() / count) if count else None,
        per_depth_hits=hit.sum(dim=0).tolist(), survival=survival.float().mean(dim=0).tolist(),
        mean_prefix=float(prefix.float().mean()), prefix_counts=prefix.tolist(),
        censored_paths=int(censored.sum()), eos_stops=int(eos_stops.sum()),
    )


@torch.inference_mode()
def evaluate(transition, enc, dec, mean, embedding, readout, bias, head, anchors, stop_tokens,
             full_vocab, winner_counts=None, adjustment=None):
    results = {}
    rows = []
    full_predictions = {}
    for at, anchor in anchors.items():
        initial = (anchor.initial - mean) @ enc
        exact = (anchor.later - mean) @ enc
        past = (anchor.previous - mean) @ enc
        inputs = embedding[anchor.consumed]
        single = transition.one_step(initial, exact, inputs, past, anchor.known_previous)
        aligned = transition.rollout(initial, inputs, past, anchor.known_previous)
        eos = torch.tensor(sorted(stop_tokens), device=initial.device)
        free_inputs = (transition, initial, past, anchor.known_previous, anchor.consumed)
        free_bf16 = free_rollout(*free_inputs, anchor.bf16, embedding, head.ids, readout, bias, eos)
        free_fp32 = free_rollout(*free_inputs, anchor.target, embedding, head.ids, readout, bias, eos)
        if free_bf16[3].any():
            raise ValueError("BF16 free rollout visited an unsupported continuation")
        # Same-prefix recurrence must agree up until failure, independent of teacher/free loop batching.
        torch.testing.assert_close(free_bf16[0][free_bf16[1]], aligned[free_bf16[1]], atol=3e-5, rtol=3e-5)

        if full_vocab:
            if anchor.supplemental:
                full_predictions[at] = tuple(v[:, 1:] for v in full_predictions[at - 1])
            else:
                full_predictions[at] = full_projected_top5(exact, dec, mean, head, adjustment)

        full_pair = (head.weight[anchor.target.cpu()].float() - head.weight[anchor.runner.cpu()].float()).to(initial.device)
        full_pair_bias = 0.0 if head.bias is None else (
            head.bias[anchor.target.cpu()].float() - head.bias[anchor.runner.cpu()].float()
        ).to(initial.device)
        pair_dir = full_pair @ dec
        pair_offset = (full_pair * mean).sum(dim=-1) + full_pair_bias
        oracle_pair = (exact * pair_dir).sum(dim=-1) + pair_offset
        projection_error = oracle_pair - anchor.margin
        if adjustment is not None:
            target_local, runner_local = head.local[anchor.target], head.local[anchor.runner]
            adjust_y = adjustment[target_local.clamp_min(0)].masked_fill(target_local.lt(0)[..., None], 0)
            adjust_j = adjustment[runner_local.clamp_min(0)].masked_fill(runner_local.lt(0)[..., None], 0)
            adaptation_dir = adjust_y - adjust_j
        else:
            adaptation_dir = None
        exact_rms = exact.square().mean(dim=(0, 1)).sqrt().clamp_min(1e-4)
        full_short_logits = F.linear(anchor.later, head.shortlist, head.short_bias)
        exact_logits = F.linear(exact, readout, bias)
        reference_p = full_short_logits.softmax(dim=-1)
        reference_log_p = full_short_logits.log_softmax(dim=-1)
        label_index = head.local[anchor.target]
        bf16_index = head.local[anchor.bf16]
        all_positions = torch.ones_like(anchor.target, dtype=torch.bool)
        blank = torch.zeros_like(all_positions)
        metrics = {}
        for name, coords, target, idx, valid, censor, stopped, generated in (
            ("O1", exact, anchor.target, label_index, all_positions, blank, blank, None),
            ("O2", single, anchor.target, label_index, all_positions, blank, blank, None),
            ("O3", aligned, anchor.target, label_index, all_positions, blank, blank, None),
            ("O4", free_bf16[0], anchor.bf16, bf16_index, free_bf16[1], free_bf16[3], free_bf16[4], free_bf16[5]),
            ("O4_FP32_prefix", free_fp32[0], anchor.target, label_index, free_fp32[1], free_fp32[3], free_fp32[4], free_fp32[5]),
        ):
            logits = F.linear(coords, readout, bias)
            guess = head.ids[logits.argmax(dim=-1)] if generated is None else generated
            hit = guess.eq(target) & valid
            top5 = hit | head.ids[logits.topk(5, dim=-1).indices].eq(target[..., None]).any(dim=-1)
            covered = idx.ge(0)
            nll = logits.logsumexp(dim=-1) - logits.gather(-1, idx.clamp_min(0)[..., None]).squeeze(-1)
            kl = (reference_p * (reference_log_p - logits.log_softmax(dim=-1))).sum(dim=-1)
            dynamics_error = ((coords - exact) * pair_dir).sum(dim=-1)
            adaptation_error = blank.float() if adaptation_dir is None else (coords * adaptation_dir).sum(dim=-1)
            pair_margin = (coords * pair_dir).sum(dim=-1) + pair_offset + adaptation_error
            torch.testing.assert_close(
                pair_margin - anchor.margin, projection_error + dynamics_error + adaptation_error, atol=5e-5, rtol=5e-5,
            )
            fields = dict(
                attempted=valid, hit=hit, guessed_token=guess, reference_token=target, top5=top5,
                shortlisted=covered, ce_shortlist=nll, kl_renormalized_shortlist=kl,
                latent_normalized_rmse=((coords - exact) / exact_rms).square().mean(dim=-1).sqrt(),
                projected_logits_rmse=(logits - exact_logits).square().mean(dim=-1).sqrt(),
                target_short_logits_rmse=(logits - full_short_logits).square().mean(dim=-1).sqrt(),
                projection_margin_error=projection_error, dynamics_margin_error=dynamics_error,
                output_adaptation_margin_error=adaptation_error,
                total_margin_error=pair_margin - anchor.margin, censored=censor, eos_stop=stopped,
            )
            if name == "O1" and at in full_predictions:
                full_guess, full_top5 = full_predictions[at]
                fields["full_vocab_guessed_token"] = full_guess
                fields["full_vocab_hit"] = full_guess.eq(target)
                fields["full_vocab_top5"] = full_guess.eq(target) | full_top5.eq(target[..., None]).any(dim=-1)
            metric = summary(hit, valid, censor, stopped)
            if valid.any():
                metric.update(
                    shortlist_recall=float(covered[valid].float().mean()),
                    top5=float(top5[valid].float().mean()),
                    ce_when_covered=float(nll[valid & covered].mean()) if (valid & covered).any() else None,
                    kl_renormalized_shortlist=float(kl[valid].mean()),
                    normalized_latent_rmse=float(fields["latent_normalized_rmse"][valid].mean()),
                    projected_logit_rmse=float(fields["projected_logits_rmse"][valid].mean()),
                    mean_abs_total_margin_error=float(fields["total_margin_error"][valid].abs().mean()),
                )
            if "full_vocab_hit" in fields:
                metric["full_vocab_top1"] = float(fields["full_vocab_hit"].float().mean())
                metric["full_vocab_top5"] = float(fields["full_vocab_top5"].float().mean())
            metrics[name] = metric
            fields["fp32_target_margin"] = anchor.margin
            fields["fp32_target"] = anchor.target
            fields["fp32_runner"] = anchor.runner
            fields["bf16_target"] = anchor.bf16
            fields["consumed_token"] = anchor.consumed
            fields["history_at_anchor"] = anchor.known_previous[:, None].expand_as(target)
            fields["fp32_margin_quartile"] = torch.bucketize(anchor.margin.contiguous(), torch.quantile(anchor.margin, torch.tensor([.25, .5, .75], device=initial.device)))
            if winner_counts is not None:
                fields["training_winner_count"] = winner_counts[target]
            py_fields = {key: value.cpu().tolist() for key, value in fields.items()}
            for i, (problem, domain, ctx) in enumerate(zip(anchor.problems, anchor.domains, anchor.contexts, strict=True)):
                for k in range(anchor.target.shape[1]):
                    row = dict(
                        anchor=at, supplemental_history_anchor=anchor.supplemental,
                        prompt_id=problem, domain=domain, context_tokens=ctx + k + 1, depth=k + 1, mode=name,
                    )
                    row.update({key: value[i][k] for key, value in py_fields.items()})
                    if not row["attempted"]:
                        for key in (
                            "guessed_token", "hit", "top5", "ce_shortlist", "kl_renormalized_shortlist",
                            "latent_normalized_rmse", "projected_logits_rmse", "target_short_logits_rmse",
                            "dynamics_margin_error", "output_adaptation_margin_error", "total_margin_error", "eos_stop",
                        ):
                            row[key] = None
                    elif not row["shortlisted"]:
                        row["ce_shortlist"] = None
                    rows.append(row)
        results[str(at)] = metrics
    return results, rows


def paired(records, anchors, comparisons, mode):
    output = []
    for method, control in comparisons:
        a = {x["seed"]: x for x in records if x["arm"] == method and x["status"] == "passed"}
        b = {x["seed"]: x for x in records if x["arm"] == control and x["status"] == "passed"}
        seeds = sorted(a.keys() & b.keys())
        if not seeds:
            continue
        for at, anchor in anchors.items():
            def values(fits):
                return np.array([fits[s]["anchors"][str(at)][mode]["prefix_counts"] for s in seeds])
            new, baseline = values(a), values(b)
            delta = new - baseline
            draws = resampling(anchor.domains, 88433 + at)
            interval = np.quantile(delta.mean(axis=0)[draws].mean(axis=1), [.025, .975])
            item = dict(
                mode=mode, arm=method, control=control, anchor=at, supplemental=anchor.supplemental,
                paired_seeds=seeds, prefixes=int(delta.size), candidate=float(new.mean()), baseline=float(baseline.mean()),
                delta=float(delta.mean()), relative=float(delta.mean() / baseline.mean()) if baseline.mean() else None,
                ci95_conditional_on_training_seeds=interval.tolist(), per_seed_delta=delta.mean(axis=1).tolist(),
                per_domain_delta={
                    domain: float(delta[:, np.array(anchor.domains) == domain].mean())
                    for domain in sorted(set(anchor.domains))
                },
            )
            output.append(item)
    return output


def write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        return
    # Arrow's pylist inference starts at the first row. Widen to every recorded field.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    table = pa.Table.from_pydict({key: [row.get(key) for row in rows] for key in fields})
    temporary = Path(path).with_suffix(".parquet.part")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)

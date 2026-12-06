"""Compare response and shifted-rollout supervision for an equal-budget EAGLE readout."""

import argparse
import json
import random
from statistics import mean
import sys
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from aux_target_bank import LAYERS, ROOT, digest
from dspark_shared_context_service_4090 import TRAINED, FactorizedFusion
from eagle_live_cache_4090 import TEACHER, crop_compatibility
from eagle_rollout import packed_rollout
from stage_public_teachers import PIN
from train_shared_context_4090 import verify_bank


DEPTH = 7
OFFSETS = (0, 32, 128, 256, 384, 512, 640, 768, 896, 1024)
BASE = TRAINED / "joint512.pt"


def cohort(name):
    receipt = json.loads((ROOT / f"context_{name}_long_receipt.json").read_text())
    if receipt["target_manifest_sha256"] != digest(ROOT / "qwen_public_receipt.json"):
        raise ValueError("Expected labels and five feature layers from the same pinned target")
    return verify_bank(ROOT / f"context_{name}_long.pt", receipt["bank_sha256"]), receipt["bank_sha256"]


def sample(row, positions):
    initial, output = row["initial"], row["generated"]
    positions = sorted({min(max(0, k), len(output) - DEPTH - 1) for k in positions})
    offsets = torch.tensor(positions)
    grid = offsets[:, None] + 1 + torch.arange(DEPTH)
    truth = output[grid].cuda().long()
    valid = output[grid].eq(row["replayed"][grid]).cumprod(-1).bool().cuda()
    source = torch.cat((initial, output)).cuda().long()
    anchors = offsets.cuda() + len(initial)
    end = int(anchors[-1])
    history = row["hidden"][:end].flatten(1).cuda()[None]
    return history, source[:end+1], anchors, truth, valid


def shifted(model, fused, source, anchors, truth):
    cache = DynamicCache()
    positions = torch.arange(fused.size(1), device=fused.device)[None]
    latent = model(hidden_states=fused, input_ids=source[None, 1:], position_ids=positions,
                   past_key_values=cache, use_cache=True, attention_mask=torch.ones_like(positions))
    return packed_rollout(model, latent, cache, anchors, truth)


def expert_support(model, fused, source, anchors, truth):
    with torch.no_grad():
        result = []
        for _, logits in shifted(model, fused, source, anchors, truth):
            known, ids = logits[:len(anchors)].float().log_softmax(-1).topk(32)
            result.append((ids, known))
        return result


def rollout_loss(model, fused, source, anchors, truth, valid, expert):
    active = torch.ones(len(anchors), device=fused.device, dtype=torch.bool)
    kd, ce, count = (fused.new_zeros((), dtype=torch.float32) for _ in range(3))
    for depth, (_, logits) in enumerate(shifted(model, fused, source, anchors, truth)):
        logits = logits[len(anchors):]
        active = active & valid[:, depth]
        student = logits.float().log_softmax(-1)
        ids, log_p = expert[depth]
        log_q = student.gather(-1, ids)
        p = log_p.exp()
        tail_p = (1 - p.sum(-1)).clamp_min(1e-7)
        tail_q = (1 - log_q.exp().sum(-1)).clamp_min(1e-7)
        divergence = (p * (log_p-log_q)).sum(-1) + tail_p * (tail_p.log()-tail_q.log())
        nll = -student.gather(-1, truth[:, depth:depth+1]).flatten()
        kd = kd + (divergence * active).sum()
        ce = ce + (nll * active).sum()
        count = count + active.sum()
        active = active & logits.detach().argmax(-1).eq(truth[:, depth])
    return kd / count.clamp_min(1), ce / count.clamp_min(1)


def fit(method, setup, model, base, training, schedule, steps):
    weight = torch.nn.Parameter(base.decoder.float().clone())
    optimizer = torch.optim.AdamW([weight], lr=3e-5, weight_decay=.01, fused=True)
    trace, start = [], perf_counter()
    for step, (row, positions) in enumerate(schedule, start=1):
        features, source, anchors, truth, valid = sample(training[row], positions)
        with torch.no_grad():
            expected = model.fc(features)
            reduced = base.coordinates(features)
        fused = F.linear(reduced, weight.bfloat16(), base.bias)[None]
        response = (fused.float()-expected.float()).square().sum() / expected.float().square().sum().clamp_min(1.)
        loss = response
        if method == "rollout":
            expert = expert_support(model, expected, source, anchors, truth)
            kl, ce = rollout_loss(model, fused, source, anchors, truth, valid, expert)
            loss = response + .15*kl + .04*ce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_([weight], 1.0)
        if not torch.isfinite(grad) or not torch.isfinite(loss) or (step == 1 and not grad > 0):
            raise RuntimeError(f"{method} received invalid training gradients at step {step}")
        optimizer.step()
        if step in (1, steps) or step % 32 == 0:
            trace.append(dict(step=step, objective=float(loss.detach()), response=float(response.detach()),
                              grad_norm=float(grad), seconds=perf_counter()-start))
            print(method, trace[-1], flush=True)
    cpu_weight = weight.detach().bfloat16().cpu()
    target = setup / f"{method}.pt"
    torch.save(dict(decoder=cpu_weight, steps=steps, base_sha256=digest(BASE), trace=trace), target)
    return cpu_weight.cuda(), dict(checkpoint_sha256=digest(target), trace=trace, parameters=weight.numel())


@torch.inference_mode()
def evaluate(model, base, holdout, arms):
    results = []
    methods = ("official", *arms)
    for i, row in enumerate(holdout):
        features, source, anchors, truth, valid = sample(row, OFFSETS)
        coords = base.coordinates(features)
        out = {}
        for method in methods[i % len(methods):] + methods[:i % len(methods)]:
            fused = (model.fc(features) if method == "official"
                     else F.linear(coords, arms[method], base.bias)[None])
            proposed = torch.stack([logits[len(anchors):].argmax(-1)
                                    for _, logits in shifted(model, fused, source, anchors, truth)], dim=1)
            out[method] = (proposed.eq(truth) & valid).cumprod(-1).sum(-1).tolist()
        results.append(dict(id=row["id"], offsets=(anchors-len(row["initial"])).tolist(), acceptance=out))
        if (i+1) % 4 == 0 or i+1 == len(holdout):
            print("confirm",i+1,len(holdout),flush=True)
    return results


def statistics(rows):
    output = {}
    for scope, minimum in (("all",0), ("late",512)):
        per_doc = [{name: mean(value for step, value in zip(row["offsets"], values, strict=True) if step>=minimum)
                    for name, values in row["acceptance"].items()} for row in rows]
        per_arm = {k: mean(r[k] for r in per_doc) for k in per_doc[0]}
        gains = [r["rollout"]-r["response"] for r in per_doc]
        rng = random.Random(104847)
        draws = sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(6000))
        output[scope] = dict(average_accepted=per_arm, mean_paired_gain=mean(gains),
                             gain_ci95=[draws[round(q*(len(draws)-1))] for q in (.025,.975)])
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-stem", default="eagle_rollout_readout_4090")
    cli.add_argument("--steps", type=int, default=320)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if not args.output_stem.replace("_","").isalnum() or args.steps < 2:
        cli.error("Require an unused site-local directory and at least two updates")
    out=ROOT / args.output_stem
    out.mkdir(exist_ok=False)
    torch.manual_seed(13710)
    torch.set_float32_matmul_precision("high")
    crop_compatibility()
    sys.path.insert(0,str((ROOT/"DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model

    teacher_sha = digest(ROOT / TEACHER / "model.safetensors")
    proof = json.loads((TRAINED / "eagle.json").read_text())
    if teacher_sha != PIN[TEACHER][1] or proof["checkpoint_sha256"] != teacher_sha:
        raise ValueError("Unexpected frozen official EAGLE-3 weights")
    model = Qwen3Eagle3Model.from_pretrained(
        ROOT / TEACHER, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval().requires_grad_(False)
    if tuple(model.target_layer_ids) != LAYERS or model.ttt_length != DEPTH:
        raise ValueError("Unexpected feature layers or draft recurrence")
    base_sha = proof["training"]["joint512"]["checkpoint_sha256"]
    base = FactorizedFusion(BASE, base_sha, teacher="eagle")
    training, train_sha = cohort("train")
    confirm, confirm_sha = cohort("confirm")
    if {r["id"] for r in training} & {r["id"] for r in confirm}:
        raise ValueError("Calibration and confirmation need independent native trajectories")
    rng = random.Random(3771131)
    schedule = []
    while len(schedule) < args.steps:
        for row in rng.sample(range(len(training)), len(training)):
            schedule.append((row, tuple(k+rng.randint(-12,12) for k in OFFSETS)))
    schedule = schedule[:args.steps]
    variants, fits = {}, {}
    for method in ("response","rollout"):
        variants[method], fits[method] = fit(method,out,model,base,training,schedule,args.steps)
    variants["initial"] = base.decoder
    rows = evaluate(model,base,confirm[:2] if args.smoke else confirm,variants)
    gains = statistics(rows)
    data = dict(hardware=torch.cuda.get_device_name(), teacher_sha256=teacher_sha,
                train_sha256=train_sha, confirm_sha256=confirm_sha, base_sha256=base_sha,
                training_updates=args.steps, smoke=args.smoke, fits=fits, rows=rows, statistics=gains,
                recipe=dict(seed=3771131, offsets=OFFSETS, lr=3e-5, top_teacher_support=32,
                            kl_weight=.15, token_loss_weight=.04),
                scope="Frozen official EAGLE-3 shifted rollout on verified native prefixes. "
                      "Both maps tune the same rank-512 EAGLE decoder with identical examples and updates. "
                      "Distillation uses the exact official proposal distribution on top-32 support and "
                      "the remaining mass, and scores self-fed steps through the first divergence. "
                      "The confirmation is open-loop decoding on site-local recorded prefixes.")
    pending=out/"report.pending"
    with pending.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2)
    pending.rename(out/"report.json")
    print(gains,flush=True)


if __name__=="__main__":
    main()

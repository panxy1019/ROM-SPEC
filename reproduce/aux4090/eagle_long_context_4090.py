"""Measure EAGLE-3 full and projected heads at the shared auxiliary long-prefix anchors."""

import json
import sys

import numpy as np
import torch
import transformers

from aux_target_bank import LAYERS, ROOT, digest
from aux_teacher_oracle import STEPS, cases, cond_accept, recursive
from long_context_4090 import BANK, OFFSETS, RECEIPT
from stage_public_teachers import PIN

RANK = 2048
SOURCE = "005e03b81cec38b7da6399833d609ee89a2587f2"


@torch.inference_mode()
def main():
    sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model

    torch.manual_seed(814241)
    torch.set_float32_matmul_precision("high")
    receipt = json.loads(RECEIPT.read_text())
    calibration = json.loads((ROOT / "target_bank_receipt.json").read_text())
    training = ROOT / "target_bank_train.pt"
    if digest(BANK) != receipt["bank_sha256"] or digest(training) != calibration["files"]["train"]["sha256"]:
        raise ValueError("The shared prefixes differ from the frozen banks")
    leaf = "eagle3_qwen3_8b_ttt7"
    exact = digest(ROOT / leaf / "model.safetensors")
    if exact != PIN[leaf][1] or tuple(calibration["layers"]) != LAYERS:
        raise ValueError("Unexpected official teacher or target feature layers")
    model = Qwen3Eagle3Model.from_pretrained(
        ROOT / leaf, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()
    if tuple(model.target_layer_ids) != LAYERS:
        raise ValueError("Teacher target-feature structure changed")
    coordinates = []
    for record in torch.load(training, mmap=True, weights_only=True, map_location="cpu"):
        source, _, anchors, valid, _, truth, history = cases(record)
        if len(anchors):
            latent, _ = recursive(model, source, history, anchors, truth, True)
            coordinates.append(latent[valid].cpu())
    data = torch.cat(coordinates).float().cuda()
    center = data.mean(0)
    _, _, vectors = torch.pca_lowrank(data - center, q=RANK + 16, niter=2, center=False)
    samples = len(data)
    del data
    decoder = vectors[:, :RANK].contiguous()
    weights = model.lm_head.weight.float()
    projection = (weights @ decoder).bfloat16()
    bias = (weights @ center).bfloat16()
    del weights, vectors
    encoder = decoder.bfloat16()
    center = center.bfloat16()

    results = []
    for i, record in enumerate(torch.load(BANK, mmap=True, weights_only=True, map_location="cpu")):
        tokens = record["generated"].long().cuda()
        replay = record["replayed"].long().cuda()
        source = torch.cat((record["initial"].long().cuda(), tokens))
        relative = [off for off in OFFSETS if off + 1 < len(tokens)]
        if not relative:
            continue
        offset = torch.tensor(relative, device="cuda")
        anchors = len(record["initial"]) + offset
        depth = offset[:, None] + 1 + torch.arange(STEPS, device="cuda")
        index = depth.clamp_max(len(tokens) - 1)
        truth = tokens[index]
        valid = ((depth < len(tokens)) & truth.eq(replay[index])).cumprod(-1).bool()
        context = record["hidden"].flatten(1).cuda()[None]
        latent, teacher = recursive(model, source, context, anchors, truth, True)
        proposed = (((latent - center) @ encoder) @ projection.T + bias).argmax(-1)
        full = cond_accept(teacher, truth, valid).tolist()
        reduced = cond_accept(proposed, truth, valid).tolist()
        results += [
            dict(id=record["id"], offset=off, verified_steps=legal, full=a, projected2048=b)
            for off, legal, a, b in zip(relative, valid.sum(-1).tolist(), full, reduced, strict=True)
        ]
        if (i + 1) % 10 == 0:
            print(i + 1, "independent long prefixes replayed", flush=True)
    outcome = {}
    for offset in OFFSETS:
        filters = [r for r in results if r["offset"] == offset and r["verified_steps"]]
        if not filters:
            continue
        full = np.asarray([r["full"] for r in filters])
        retained = np.asarray([r["projected2048"] for r in filters])
        draws = np.random.default_rng(offset + 46853).integers(0, len(filters), (4096, len(filters)))
        record = dict(
            anchors=len(filters), A_full=float(full.mean()), A_projected2048=float(retained.mean()),
            retention=float(retained.sum() / full.sum()) if full.sum() else None,
            paired_mean_delta_ci95=np.quantile((retained - full)[draws].mean(-1), [.025, .975]).tolist(),
        )
        outcome[str(offset)] = record
        print(offset, record, flush=True)
    report = dict(
        teacher_sha256=exact, target_bank_sha256=receipt["bank_sha256"], source_revision=SOURCE,
        calibration_bank_sha256=calibration["files"]["train"]["sha256"], calibration_states=samples,
        hardware=torch.cuda.get_device_name(0), torch_version=torch.__version__,
        transformers_version=transformers.__version__, outcomes=outcome, cases=results,
        scope="EAGLE-3 TTT7 reference with full verified history. Draft states use true previous tokens so the "
              "acceptance comparison is valid only up to the first mismatch. Same cap-limited local responses "
              "and BF16 target-replay agreement filter as the paired DSpark history diagnostic.",
    )
    (ROOT / "eagle_long_context_4090.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

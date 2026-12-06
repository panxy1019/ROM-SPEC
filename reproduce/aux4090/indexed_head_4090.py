"""Test a shortlist projection that reads the shared full head without a packed weight copy."""

import json
from statistics import median
import sys

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from aux_target_bank import ROOT, digest
from aux_teacher_oracle import STEPS, cases, parallel
from stage_public_teachers import PIN


@triton.jit
def indexed_head(X, W, SELECT, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    linked = tl.load(SELECT + cols, cols < N, other=0)
    inner = tl.arange(0, BK)
    out = tl.full((BM, BN), 0, dtype=tl.float32)
    for step in range(tl.cdiv(K, BK)):
        ks = step * BK + inner
        a = tl.load(X + rows[:, None] * K + ks[None, :],
                    (rows[:, None] < M) & (ks[None, :] < K), other=0)
        b = tl.load(W + linked[None, :] * K + ks[:, None],
                    (cols[None, :] < N) & (ks[:, None] < K), other=0)
        out = tl.dot(a, b, out)
    tl.store(Y + rows[:, None] * N + cols[None, :], out, (rows[:, None] < M) & (cols[None, :] < N))


def apply(x, w, selected, output, bm, bn, bk, warps):
    m, n, k = x.shape[0], selected.numel(), x.shape[1]
    indexed_head[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        x, w, selected, output, m, n, k, bm, bn, bk, num_warps=warps
    )
    return output


def graph(operation):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            target = operation()
    torch.cuda.current_stream().wait_stream(stream)
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        target = operation()
    return captured, target


def milliseconds(graph_object, passes=36):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(passes):
        graph_object.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / passes


def greedy(logits, words, selected, teacher, weights):
    chosen = []
    for depth in range(STEPS):
        correction = F.linear(teacher.markov_w1(words), weights)
        words = selected[(logits[:, depth] + correction).argmax(-1)]
        chosen.append(words)
    return torch.stack(chosen, 1)


def hidden_states(model, paths):
    scores = torch.zeros(model.lm_head.weight.shape[0], device="cuda", dtype=torch.float32)
    with open(paths["receipt"], encoding="utf-8") as handle:
        receipt = json.load(handle)
    for split in ("train", "development"):
        if digest(paths[split]) != receipt["files"][split]["sha256"]:
            raise ValueError(f"Auxiliary prefix bank changed at {split}")
    records = torch.load(paths["train"], mmap=True, map_location="cpu", weights_only=True)
    for row in records[:96]:
        _, _, anchors, valid, previous, truth, history = cases(row)
        if not anchors.numel():
            continue
        hidden = parallel(model, history, anchors, previous[:, 0])
        top = model.compute_logits(hidden)[valid].topk(48).indices
        top = top.flatten()
        scores.scatter_add_(0, top, torch.ones_like(top, dtype=scores.dtype))
        words = truth[valid]
        scores.scatter_add_(0, words, torch.full_like(words, 6, dtype=scores.dtype))
    scores[151643:] += scores.max() + 1
    selected = scores.argsort(descending=True, stable=True)[:65536].sort().values.contiguous()
    examples, known = [], []
    dev = torch.load(paths["development"], mmap=True, weights_only=True, map_location="cpu")
    for row in dev:
        _, _, anchors, valid, previous, _, history = cases(row)
        if not anchors.numel():
            continue
        idx = torch.where(valid.all(-1))[0]
        if not idx.numel():
            continue
        hidden = parallel(model, history, anchors[idx[-1:]], previous[idx[-1:], 0])
        examples.append(hidden)
        known.append(previous[idx[-1:], 0])
        if len(examples) == 16:
            break
    if len(examples) != 16:
        raise ValueError("Insufficient independent normalized teacher blocks for the B16 fixture")
    return selected, torch.cat(examples), torch.cat(known)


@torch.inference_mode()
def main():
    sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel

    name = "dspark_qwen3_8b_block7"
    exact = digest(ROOT / name / "model.safetensors")
    if exact != PIN[name][1]:
        raise ValueError("Different official DSpark teacher")
    model = Qwen3DSparkModel.from_pretrained(
        ROOT / name, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()
    paths = {name: ROOT / f"target_bank_{name}.pt" for name in ("train", "development")}
    paths["receipt"] = ROOT / "target_bank_receipt.json"
    selected, states, starts = hidden_states(model, paths)
    full = model.lm_head.weight
    if not full.is_contiguous() or full.dtype != torch.bfloat16:
        raise ValueError("The indexed projection needs the resident contiguous BF16 LM head")
    packed = full.index_select(0, selected)
    markov_weights = model.markov_head.markov_w2.weight.index_select(0, selected)
    result = []
    for batch in (1, 4, 16):
        h = states[:batch].flatten(0, 1).contiguous()
        buffer_a = h.new_empty((h.shape[0], selected.numel()))
        buffer_b = torch.empty_like(buffer_a)
        operators = {
            "packed": lambda: F.linear(h, packed),
            "indexed_n32": lambda: apply(h, full, selected, buffer_a, 16, 32, 64, 4),
            "indexed_n64": lambda: apply(h, full, selected, buffer_b, 16, 64, 64, 4),
        }
        examples = {name: graph(run) for name, run in operators.items()}
        for captured, _ in examples.values():
            captured.replay()
        torch.cuda.synchronize()
        expected = examples["packed"][1]
        reference = greedy(expected.reshape(batch, STEPS, -1), starts[:batch], selected,
                           model.markov_head, markov_weights)
        timers = {name: [] for name in operators}
        names = list(operators)
        for round_number in range(6):
            rotate = round_number % len(names)
            for name in names[rotate:] + names[:rotate]:
                timers[name].append(milliseconds(examples[name][0]))
        arms = {}
        for name, (_, logits) in examples.items():
            choose = greedy(logits.reshape(batch, STEPS, -1), starts[:batch], selected,
                            model.markov_head, markov_weights)
            arms[name] = dict(
                ms=median(timers[name]), times_ms=timers[name],
                max_abs_error=float((logits.float() - expected.float()).abs().max()),
                exactly_equal_markov_blocks=int(choose.eq(reference).all(-1).sum()),
                exactly_equal_markov_tokens=int(choose.eq(reference).sum()),
            )
        result.append(dict(batch=batch, rows=h.shape[0], arms=arms))
        print(batch, {name: (round(arm["ms"], 4), arm["exactly_equal_markov_blocks"])
                      for name, arm in arms.items()}, flush=True)
    report = dict(
        device=torch.cuda.get_device_name(0), torch_version=torch.__version__, triton_version=triton.__version__,
        frozen_draft_sha256=exact, bank_receipt_sha256=digest(paths["receipt"]), shortlist=selected.numel(),
        packed_weight_bytes=packed.numel() * packed.element_size(),
        results=result,
        scope="Standalone graph-timed BF16 LM head contractions on genuine DSpark hidden blocks. "
              "Both indexed outputs read the original resident rows, with no extra packed LM head. "
              "Markov device work checks the consequences of numerical differences and is outside the timed interval.",
    )
    (ROOT / "indexed_dspark_head_4090.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

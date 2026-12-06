"""Raw-logit witnesses for the pinned native sampler and tree verifier."""

import json
from pathlib import Path

import torch

from phase2.oracle_contract import digest, request_parts


def logits_witness(rows, candidates):
    """Extract global argmax and top competitors, plus both indicated raw scores."""
    top_scores, top_ids = rows.topk(2, dim=-1)
    pair_scores = rows.index_select(1, rows.new_tensor(candidates, dtype=torch.long))
    packed = zip(rows.argmax(-1).tolist(), top_ids.tolist(), top_scores.tolist(),
                 pair_scores.tolist(), strict=True)
    return [dict(dtype=str(rows.dtype), winner=winner, top_ids=ids, top_scores=scores,
                 pair_ids=candidates, pair_scores=pair) for winner, ids, scores, pair in packed]


def register_native(out, candidates):
    """Sample observation uses original native arithmetic and leaves result tensors untouched."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    active = None

    def observe_batch(original, scheduler, batch, *args, **kwargs):
        nonlocal active
        if scheduler.spec_algorithm.is_none() and any(request_parts(r.rid)[0] == "g0-native" for r in batch.reqs):
            active = batch
            try:
                return original(scheduler, batch, *args, **kwargs)
            finally:
                active = None
        return original(scheduler, batch, *args, **kwargs)

    def observe_sample(_runner, output, forward_batch):
        if active is None:
            return
        if len(active.reqs) != output.next_token_logits.shape[0]:
            raise ValueError("Native raw logits do not have one sampling row per request")
        scores = logits_witness(output.next_token_logits, candidates)
        rows = []
        for req, score in zip(active.reqs, scores, strict=True):
            prefix = [*req.origin_input_ids, *req.output_ids]
            rows.append(dict(id=request_parts(req.rid)[1], prefix=prefix, prefix_sha256=digest(prefix),
                             **score))
        with Path(out).open("a") as fh:
            fh.write(json.dumps(dict(mode=forward_batch.forward_mode.name, rows=rows),
                                separators=(",", ":")) + "\n")

    HookRegistry.register("sglang.srt.managers.scheduler.Scheduler.run_batch", observe_batch, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.sample", observe_sample, HookType.BEFORE)

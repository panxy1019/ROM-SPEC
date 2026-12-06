"""Collect exact from-prefix BF16 states for the frozen development cohort."""
import argparse
import json
import os
from pathlib import Path

import torch

from benchmarks import paired_rom as p

PANEL = Path("results/raw/E3-Q8-development-split-001/development_cohort.json")
MODEL = Path("models/Qwen3-8B")
DEPTHS, BATCH = 7, 4


@torch.inference_mode()
def main(anchor_offset):
    out = Path(os.environ["ROM_NEXT_RUN"])
    manifest = json.loads(PANEL.read_text())
    chosen = manifest["selected"]
    assert len(chosen) == 64 and len({row["id"] for row in chosen}) == 64
    assert p.sha256(json.dumps(chosen, sort_keys=True).encode()) == manifest["selection_sha256"]
    for path, digest in manifest["source_sha256"].items():
        assert p.file_digest(path) == digest

    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    model, tokenizer = p.load_model(str(MODEL), "bfloat16", device, "sdpa")
    pad = p.pad_id_for(tokenizer, p.stop_ids(model, tokenizer))
    bank = {key: [] for key in ("seq","final","token","greedy")}
    for start in range(0, len(chosen), BATCH):
        group = chosen[start:start+BATCH]
        encoded = [tokenizer.encode(r["prompt"], add_special_tokens=True) for r in group]
        for row in group:
            h = p.sha256(json.dumps(tokenizer.encode(row["prompt"],add_special_tokens=False),
                                   separators=(",",":")).encode())
            if h != row["raw_token_sequence_sha256"]:
                raise ValueError(f"Development tokenization changed for {row['id']}")
        inputs, mask = [x.to(device) for x in p.padded(encoded, pad)]
        final, consumed, labels = [], [], []
        for step in range(anchor_offset+DEPTHS):
            positions = (mask.long().cumsum(1)-1).clamp_min(0)
            h = model.model(input_ids=inputs, attention_mask=mask, position_ids=positions,
                            use_cache=False).last_hidden_state[:, -1]
            winner = model.lm_head(h).argmax(-1)
            if step >= anchor_offset:
                final.append(h.cpu())
                consumed.append(inputs[:, -1].cpu())
                labels.append(winner.cpu())
            inputs = torch.cat((inputs, winner[:, None]), dim=-1)
            mask = torch.cat((mask, torch.ones_like(winner[:, None],dtype=mask.dtype)), dim=1)
        state = torch.stack(final, dim=1).flatten(end_dim=1)
        tokens = torch.stack(consumed, dim=1).flatten()
        greedy = torch.stack(labels, dim=1).flatten()
        bank["final"].append(state)
        bank["token"].append(tokens)
        bank["greedy"].append(greedy)
        bank["seq"].append(torch.arange(start,start+len(group)).repeat_interleave(DEPTHS))
        if start%16==12:
            print(f"Collected {start+len(group)}/{len(chosen)} development prompts", flush=True)
    bank = {key:torch.cat(vals) for key,vals in bank.items()}
    assert torch.equal(bank["token"].view(-1,DEPTHS)[:,1:], bank["greedy"].view(-1,DEPTHS)[:,:-1])
    path = out/"states.pt"
    torch.save(bank,path)
    p.save_json(out/"receipt.json",dict(
        cohort_sha256=manifest["selection_sha256"], manifest_file_sha256=p.file_digest(PANEL),
        states_sha256=p.file_digest(path), protocol="same-batch full consumed prefix recomputation, SDPA BF16, no EOS stopping",
        batch=BATCH, anchor_offset=anchor_offset, depths=DEPTHS, torch=torch.__version__, source_sha256=p.file_digest(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-offset",type=int,default=0)
    args = parser.parse_args()
    if args.anchor_offset < 0:
        parser.error("Anchor offset must be nonnegative.")
    main(args.anchor_offset)

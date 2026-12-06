"""Read the official DeepSpec EAGLE-3 step semantics on the same frozen target prefixes."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, DynamicCache

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture, save_output
from phase4.corpus import TARGET
from phase4.teacher_bank import bucket
from phase5.eagle_rollout import packed_rollout
from phase5.teacher_capture import (DEEPSPEC, LAYERS, ROOT, SOURCES, STEP, accepted, load_sources,
                                    pca, sparse_support, target_replay, target_replay_resource_report)


TEACHER=Path("checkpoints/eagle3_qwen3_8b_ttt7")
REVISION="f6485ba8d21e11942958617dbe7e71b467f38f38"
WEIGHTS="3f74680b5dffaa2f954a06e43c92139305f5ccaa71934707ca5a87c172625615"
CAPTURE=ROOT/"P5-R1-dspark-teacher-head-001"


def official_eagle():
    if file_digest(TEACHER/"model.safetensors") != WEIGHTS:
        raise ValueError("The DeepSpec EAGLE-3 payload differs from the pinned publisher hash")
    sys.path.insert(0,str(DEEPSPEC.resolve(strict=True)))
    from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model

    model=Qwen3Eagle3Model.from_pretrained(TEACHER,local_files_only=True,dtype=torch.bfloat16,
                                          attn_implementation="sdpa").to("cuda").eval()
    config=model.config
    if (config.hidden_size!=4096 or config.vocab_size!=151936 or config.num_hidden_layers!=1
        or tuple(model.target_layer_ids)!=LAYERS or model.ttt_length!=STEP):
        raise ValueError("Unexpected official target-fusion or EAGLE-3 position contract")
    return model


def capture_packed(model, latent, cache, anchors, truth, top):
    count = len(anchors)
    tables, states, words = [], [], []
    for normalized, logits in packed_rollout(model, latent, cache, anchors, truth):
        tables.append(sparse_support(logits, top))
        states.append(normalized[:count].cpu())
        words.append(logits[count:].argmax(-1).int().cpu())
    table = {key: torch.stack([step[key] for step in tables], dim=1) for key in tables[0]}
    return dict(
        eagle_forced={key: value[:count] for key, value in table.items()},
        eagle_free={key: value[count:] for key, value in table.items()},
        eagle_proposal=torch.stack(words, dim=1),
    ), torch.stack(states, dim=1)


def capture_prefix(model, source, fixed, layers, top, *, packed=False):
    raw=torch.cat(layers,dim=-1)[None]
    seq=torch.tensor(source["input_ids"]+source["output_ids"],device=raw.device)
    n=raw.shape[1]
    if n+1!=len(seq) or not torch.equal(seq[:-1].cpu().int(),fixed["tokens"]):
        raise ValueError("Expected the identical frozen target consumed path")
    anchors = fixed["anchors"]
    if not len(anchors) or anchors.min() < 1 or anchors.max() >= n:
        raise ValueError("Archive claims a different EAGLE-3 pending anchor")
    metadata = dict(id=source["id"], anchors=anchors, truth=fixed["truth"], valid=fixed["valid"],
                    offsets=fixed["offsets"])
    verified=DynamicCache()
    pos=torch.arange(n,device=raw.device)[None]
    latent=model(hidden_states=raw,input_ids=seq[1:][None],position_ids=pos,past_key_values=verified,
                 use_cache=True,attention_mask=torch.ones_like(pos))
    if packed:
        values, states = capture_packed(model, latent, verified, anchors, fixed["truth"], top)
        return metadata | values, states

    cases=[]
    teacher_states=[]
    for a, truth in zip(anchors.tolist(), fixed["truth"], strict=True):
        truth=truth.long().cuda()
        start=latent[:,a-1:a]
        result={}
        for mode in ("forced","free"):
            tmp=deepcopy(verified)
            tmp.crop(-(tmp.get_seq_length() - a))
            hidden=start
            scores=[]
            states=[]
            for k in range(STEP):
                normalized=model.norm(hidden)
                logits=model.lm_head(normalized)[0,0]
                scores.append(logits)
                states.append(normalized[0,0])
                if k+1<STEP:
                    fed=truth[k] if mode=="forced" else logits.argmax()
                    hidden=model(hidden_states=hidden,input_ids=fed.reshape(1,1),
                                  position_ids=seq.new_full((1,1),a+k),past_key_values=tmp,use_cache=True)
            table=torch.stack(scores)
            result[mode]=sparse_support(table,top)
            if mode=="forced":
                teacher_states.append(torch.stack(states).cpu())
            else:
                result["proposal"]=table.argmax(-1).int().cpu()
        cases.append(result)
    data={mode:{field:torch.stack([case[mode][field] for case in cases])
                for field in ("ids","logits","normalizer")} for mode in ("forced","free")}
    data["proposal"]=torch.stack([case["proposal"] for case in cases])
    return metadata | dict(eagle_forced=data["forced"],eagle_free=data["free"],
                           eagle_proposal=data["proposal"]), torch.stack(teacher_states)


def compare_packed(model, capture, row, fixed, top, pad):
    source, _, layers = next(iter(target_replay(capture, [row], pad)))
    timings = {}
    outputs = {}
    for packed in (False, True):
        torch.cuda.synchronize()
        start = perf_counter()
        outputs[packed] = capture_prefix(model, source, fixed, layers, top, packed=packed)
        torch.cuda.synchronize()
        timings[packed] = perf_counter() - start
    old, reference = outputs[False]
    new, observed = outputs[True]
    agreement = F.cosine_similarity(reference.float(), observed.float(), dim=-1).min().item()
    valid = fixed["valid"]
    first = old["eagle_proposal"][:, 0] == new["eagle_proposal"][:, 0]
    before = accepted(old["eagle_proposal"], fixed["truth"], valid)
    after = accepted(new["eagle_proposal"], fixed["truth"], valid)
    # Allow BF16 reduction near ties while detecting incorrect cache or RoPE geometry.
    return dict(
        id=source["id"], anchors=len(first), consumed=len(source["consumed"]),
        enabled=bool(agreement >= .999), minimum_state_cosine=agreement,
        first_agreement=first.float().mean().item(), scalar_accepted=before.tolist(),
        packed_accepted=after.tolist(), scalar_seconds=timings[False], packed_seconds=timings[True],
    )


def oracle(model, train_draft, states, records, ranks):
    W=model.lm_head.weight
    m=train_draft["mean"].cuda()
    basis=train_draft["basis"].cuda()
    hidden=torch.cat(states).cuda()
    truth=torch.cat([r["truth"] for r in records]).long().cuda()
    valid=torch.cat([r["valid"] for r in records]).cuda()
    offset=torch.cat([r["offsets"] for r in records]).cuda()
    genuine=torch.cat([r["eagle_proposal"] for r in records]).long().cuda()
    bias=F.linear(m[None],W.float()).squeeze(0).to(W)
    data={}
    for rank in ranks:
        D=basis[:,:rank].contiguous()
        encoder=D.bfloat16()
        projected=(W.float()@D).bfloat16()
        answers=[]
        for items in hidden.split(12):
            z=(items-m.to(items))@encoder
            answers.append(F.linear(z,projected,bias).argmax(-1))
        proposal=torch.cat(answers)
        native_a=accepted(genuine,truth,valid)
        compressed_a=accepted(proposal,truth,valid)
        groups={}
        for label,mask in (("all",offset>=0),("late_128",offset>=128)):
            control=float(native_a[mask].float().mean())
            value=float(compressed_a[mask].float().mean())
            groups[label]=dict(anchors=int(mask.sum()),teacher_A=control,projected_A=value,
                               kept_A=value/control if control else None,
                               first_agreement=float((proposal[mask,0]==genuine[mask,0]).float().mean()),
                               projected_survival=[float((compressed_a[mask]>=k).float().mean())
                                                   for k in range(1,STEP+1)])
        timing=[]
        for width in (1,4,16):
            x=hidden[:width,0].contiguous()
            funcs={"official":lambda:F.linear(x,W),
                   "projected":lambda:F.linear((x-m.to(x))@encoder,projected,bias)}
            times={name:[] for name in funcs}
            for i in range(10):
                names=tuple(funcs)
                for name in names if i%2==0 else reversed(names):
                    fn=funcs[name]
                    fn()
                    begin=torch.cuda.Event(enable_timing=True)
                    end=torch.cuda.Event(enable_timing=True)
                    begin.record()
                    for _ in range(16):
                        fn()
                    end.record()
                    end.synchronize()
                    times[name].append(begin.elapsed_time(end)/16)
            timing.append(dict(batch=width,median_ms={n:median(v) for n,v in times.items()},samples_ms=times))
        data[rank]=dict(groups=groups,timing=timing)
        print("EAGLE-3 projected output",rank,groups["all"],flush=True)
    return data


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("generated",type=Path,nargs="*",default=SOURCES)
    cli.add_argument("--shared",type=Path,default=CAPTURE)
    cli.add_argument("--top",type=int,default=64)
    cli.add_argument("--ranks",type=int,nargs="+",default=[256,512,1024,2048])
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--token-budget",type=int,default=8192)
    cli.add_argument("--capture-only",action="store_true")
    cli.add_argument("--scalar-anchors",action="store_true",
                     help="Use the original independent cache rollout even for training-only archives")
    args=cli.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(58802)
    start=perf_counter()
    out=Path(os.environ["ROM_NEXT_RUN"])
    measured=json.loads((args.shared/"teacher_capture.json").read_text())
    raw,receipts=load_sources(args.generated)
    rows={row["id"]:row for row in raw}
    target=AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,dtype=torch.bfloat16,
                                                attn_implementation="sdpa").eval().to("cuda")
    model=official_eagle()
    capture=Capture(target,None,LAYERS)
    stored={}
    profiles={}
    replay_timings = []
    if not args.capture_only and "confirm" in measured["reports"]:
        raise ValueError("Never calibrate an EAGLE projection on confirmation data")
    for split in measured["reports"]:
        source=args.shared/f"{split}-draft-teacher.pt"
        if measured["reports"][split]["sha256"]!=file_digest(source):
            raise ValueError("Shared target/draft cohort changed")
        cohort={r["id"]:r for r in torch.load(source,map_location="cpu",mmap=True,weights_only=True)}
        records,latents=[],[]
        selected = [rows[name] for name in cohort]
        pad = int(target.generation_config.pad_token_id or 151643)
        packed = bool(selected) and args.capture_only and split == "train" and not args.scalar_anchors
        comparison = None
        if packed:
            largest = max(selected, key=lambda row: len(row["consumed"]) * len(cohort[row["id"]]["anchors"]))
            comparison = compare_packed(model, capture, largest, cohort[largest["id"]], args.top, pad)
            packed = comparison["enabled"]
            print("Official EAGLE-3 A40 rollout comparison", comparison, flush=True)
        for group in bucket(selected,args.token_budget,args.batch):
            for row,_,layers in target_replay(capture,group,pad,timings=replay_timings):
                record,states=capture_prefix(model,row,cohort[row["id"]],layers,args.top,packed=packed)
                records.append(record)
                if not args.capture_only:
                    latents.append(states)
                if len(records)%32==0:
                    print(split,len(records),"official EAGLE-3 trajectories",flush=True)
        path=out/f"{split}-eagle-teacher.pt"
        save_output(path,records)
        stored[split]=(records,latents)
        profiles[split]=dict(trajectories=len(records),anchors=sum(len(r["anchors"]) for r in records),
                             sha256=file_digest(path), rollout_layout="packed" if packed else "scalar",
                             packed_comparison=comparison)
    capture.close()
    del target
    measured,basis_hash={},None
    if not args.capture_only:
        train=torch.cat(stored["train"][1]).flatten(end_dim=1)
        base={k:v.cpu() for k,v in pca(train.cuda(),max(args.ranks)).items()}
        path=out/"eagle_drafter_basis.pt"
        save_output(path,dict(normalized_draft=base,train_ids=[row["id"] for row in stored["train"][0]],
                              head_weight_shape=list(model.lm_head.weight.shape)))
        measured=oracle(model,base,stored["dev"][1],stored["dev"][0],args.ranks)
        basis_hash=file_digest(path)
    save_json(out/"eagle_capture.json",dict(input_receipts=receipts,coverage=profiles,oracle=measured,
                shared_manifest_sha256=file_digest(args.shared/"teacher_capture.json"),teacher_revision=REVISION,
                teacher_weight_sha256=WEIGHTS,draft_basis_sha256=basis_hash,
                target_replay_resources=target_replay_resource_report(replay_timings),
                actual_seconds=perf_counter()-start,
                scope="DeepSpec official shifted contexts, actual conditional recurrences and same archived Native targets. "
                      "Aligned-path projected prefix ends at the first differing token. Head timings are per draft step."))


if __name__ == "__main__":
    main()

"""Pair the official and projected DSpark heads inside the pinned DeepSpec verifier on RTX 4090."""
from pathlib import Path
from statistics import median
import sys
import json
from time import perf_counter
from types import SimpleNamespace

import torch
from transformers import DynamicCache

from aux_target_bank import ROOT,TARGET,digest
from aux_teacher_oracle import cases,parallel
from live_head_oracle_4090 import prompts
from stage_public_teachers import PIN

sys.path.insert(0,str((ROOT/"DeepSpec-pinned").resolve(strict=True)))
from deepspec.eval.dspark import Qwen3DSparkEvaluator


class Reference(Qwen3DSparkEvaluator):
    def __init__(self,name):
        self.device=torch.device("cuda",0)
        self.args=SimpleNamespace(target_name_or_path=str(TARGET),draft_name_or_path=str(ROOT/name),
                                  max_new_tokens=128,temperature=0.,confidence_threshold=0.)
        self.target_model,self.draft_model,self.tokenizer=self.build_models()
        self.physical=[]

    def _post_verify(self,proposal,verification):
        self.physical.append(proposal.verify_input_ids.shape[1])


def autoregression(model,inputs,limit):
    cache=DynamicCache()
    next_input=inputs
    full=[]
    for j in range(limit):
        span=inputs.shape[1] if j==0 else 1
        start=0 if j==0 else inputs.shape[1]+j-1
        pos=torch.arange(start,start+span,device=inputs.device)[None]
        result=model(input_ids=next_input,position_ids=pos,past_key_values=cache,use_cache=True,logits_to_keep=1)
        next_input=result.logits.argmax(-1)
        full.append(next_input.item())
    return full


@torch.inference_mode()
def main():
    torch.manual_seed(241988)
    torch.set_float32_matmul_precision("high")
    name="dspark_qwen3_8b_block7"
    exact=digest(ROOT/name/"model.safetensors")
    if exact!=PIN[name][1]:
        raise ValueError("Different official draft")
    evaluator=Reference(name)
    draft=evaluator.draft_model
    rows=torch.load(ROOT/"target_bank_train.pt",map_location="cpu",mmap=True,weights_only=True)
    basis_data=[]
    for row in rows:
        _,_,anchors,valid,previous,_,history=cases(row)
        if len(anchors):
            states=parallel(draft,history,anchors,previous[:,0])
            basis_data.append(states[valid].cpu())
    reference=torch.cat(basis_data).float().cuda()
    center=reference.mean(0)
    _,_,tmp=torch.pca_lowrank(reference-center,q=2064,niter=2,center=False)
    D=tmp[:,:2048].contiguous()
    center_bf,D_bf=center.bfloat16(),D.bfloat16()
    del reference,tmp
    W=draft.lm_head.weight
    Wp=torch.empty((W.shape[0],D.shape[-1]),device=W.device,dtype=W.dtype)
    bias=torch.empty(W.shape[0],device=W.device,dtype=W.dtype)
    for start in range(0,len(W),8192):
        end=min(start+8192,len(W))
        weights=W[start:end].float()
        Wp[start:end].copy_(weights@D)
        bias[start:end].copy_(weights@center)
    del D
    original=draft.compute_logits

    def projected(h):
        return ((h-center_bf)@D_bf)@Wp.T+bias

    names=("autoregressive","official","pod2048")
    values=[]
    selections=prompts(4096,12)
    train_ids={row["id"] for row in rows}
    if any(key in train_ids for key,_ in selections):
        raise ValueError("Calibration and timed prompts must be disjoint")
    del rows
    def run(mode,token,limit):
        if mode=="autoregressive":
            return dict(tokens=autoregression(evaluator.target_model,token,limit))
        draft.compute_logits=original if mode=="official" else projected
        evaluator.args.max_new_tokens=limit
        evaluator.physical.clear()
        result=evaluator.generate_one_sample(input_ids=token,stop_token_ids=None)
        decoded=result.output_ids[0,token.shape[1]:].tolist()
        if len(decoded)!=limit or len(evaluator.physical)!=len(result.acceptance_lengths):
            raise ValueError("Reference output or verifier round contract changed")
        return dict(tokens=decoded,raw_accepted=result.accepted_draft_lengths,
                    real_rounds=len(evaluator.physical),physical_queries=list(evaluator.physical),
                    realized_u=(len(decoded)-1)/len(evaluator.physical))
    inputs=[]
    for key,text in selections:
        packed=evaluator.tokenizer.apply_chat_template([dict(role="user",content=text)],tokenize=True,
                     add_generation_prompt=True,enable_thinking=False,return_dict=False)
        inputs.append((key,torch.tensor([packed],device="cuda")))
    for mode in names:
        run(mode,inputs[0][1],12)
    for i,(key,tokens) in enumerate(inputs):
        measured={}
        order=names[i%len(names):]+names[:i%len(names)]
        for mode in order:
            torch.cuda.synchronize()
            start=perf_counter()
            point=run(mode,tokens,128)
            torch.cuda.synchronize()
            point["seconds"]=perf_counter()-start
            point["throughput"]=len(point["tokens"])/point["seconds"]
            measured[mode]=point
        for mode in ("official","pod2048"):
            measured[mode]["same_tokens_as_target_ar"]=measured[mode]["tokens"]==measured["autoregressive"]["tokens"]
        values.append(dict(prompt=key,arms=measured,order=order))
        print(key,{mode:round(row["throughput"],2) for mode,row in measured.items()},flush=True)
    summary={mode:dict(Tok_s=median(t["arms"][mode]["throughput"] for t in values),
              exact_target_sequences=sum(t["arms"][mode].get("same_tokens_as_target_ar",True) for t in values))
              for mode in names}
    speed=median(t["arms"]["pod2048"]["throughput"]/t["arms"]["official"]["throughput"] for t in values)
    report=dict(hardware=torch.cuda.get_device_name(0),dtype="bfloat16",source_revision="005e03b81cec38b7da6399833d609ee89a2587f2",
                paired_prompt_count=len(values),projected_div_official_median_ratio=speed,modes=summary,cases=values,
                highest_allocated_mib=torch.cuda.max_memory_allocated()>>20,teacher_weights_sha256=exact,
                scope="Sequential B1, 128 output tokens including prefill, paired balanced order after warmup. "
                      "DeepSpec reference BF16 target verification on the RTX 4090.")
    path=ROOT/"dspark_projected_reference_4090.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(summary,speed,flush=True)

if __name__=="__main__":
    main()

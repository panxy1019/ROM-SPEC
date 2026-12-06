"""Measure the genuine projected-target-head oracle on data generated on the RTX 4090."""
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parent
TARGET=ROOT/"Qwen3-8B"
RANKS=(128,256,512,1024,2048)

def prompts(start,count):
    result=[]
    for case in range(start,start+count):
        rng=random.Random(924_109+case)
        values=rng.sample(range(13,181),4)
        a,b,c,d=values
        style=case%4
        if style==0:
            text=f"Find the least common multiple of {a} and {b} and the greatest common divisor of {c} and {d}. Explain each calculation."
        elif style==1:
            text=f"Give a Python function taking four integers that filters values greater than {a}, returns them sorted, and handles duplicates. Include two simple examples."
        elif style==2:
            text=f"A miniature catalog assigns {a} to maple, {b} to walnut, {c} to birch and {d} to ash. Restate these in ascending order and explain your sort."
        else:
            text=f"Explain why computing ({a} + {b}) * ({c} - {d}) before rounding is useful. Show the two intermediate integer computations."
        result.append((case,text))
    return result

@torch.inference_mode()
def collect(model,tok,cohort,device):
    out=[]
    for start in range(0,len(cohort),8):
        group=cohort[start:start+8]
        chat=tok.apply_chat_template([[dict(role="user",content=x[1])] for x in group],
                                    tokenize=False,enable_thinking=False,add_generation_prompt=True)
        prompt=tok(chat,padding=True,return_tensors="pt",add_special_tokens=False).to(device)
        raw=model.generate(**prompt,do_sample=False,max_new_tokens=128)
        longer=raw[:,prompt.input_ids.shape[1]:]
        for i,(index,_) in enumerate(group):
            prefix=prompt.input_ids[i,prompt.attention_mask[i].bool()].tolist()
            gen=longer[i].tolist()
            stop=next((j+1 for j,t in enumerate(gen) if t==tok.eos_token_id),len(gen))
            gen=gen[:stop]
            x=torch.tensor([prefix+gen[:-1]],device=device)
            states=model.model(x,use_cache=False).last_hidden_state[0,len(prefix)-1:]
            out.append((index,states.cpu(),torch.tensor(gen,dtype=torch.int32)))
        if (start//8)%2==0:
            print(f"{min(start+8,len(cohort))}/{len(cohort)} stand-alone real target texts",flush=True)
    return out

@torch.inference_mode()
def main():
    torch.manual_seed(320831)
    torch.set_float32_matmul_precision("high")
    device=torch.device("cuda",0)
    t0=perf_counter()
    tok=AutoTokenizer.from_pretrained(TARGET,local_files_only=True)
    tok.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,dtype=torch.bfloat16,
                                               use_safetensors=True,attn_implementation="sdpa").eval().to(device)
    train=collect(model,tok,prompts(0,112),device)
    dev=collect(model,tok,prompts(1024,48),device)
    w=model.get_output_embeddings().weight.detach()
    del model
    torch.cuda.empty_cache()
    fit=torch.cat([x[1] for x in train]).float().to(device)
    ref=torch.cat([x[1] for x in dev]).to(device)
    if len(fit)<max(RANKS)+16:
        raise ValueError("Not enough observed hidden states for the stated rank sweep")
    mean=fit.mean(0)
    _,_,vectors=torch.pca_lowrank(fit-mean,q=max(RANKS)+16,niter=2,center=False)
    del fit
    target=torch.cat([(x@w.T).argmax(-1) for x in ref.split(128)])
    greedy=torch.cat([x[2] for x in dev]).to(target)
    span=(target==greedy)
    bias=w.float()@mean
    entries=[]
    for rank in RANKS:
        D=vectors[:,:rank].contiguous()
        wd=(w.float()@D).bfloat16()
        reduced=torch.cat([(((x-mean.bfloat16())@D.bfloat16())@wd.T+bias.bfloat16()).argmax(-1)
                           for x in ref.split(128)])
        valid=[]
        at=0
        for _,states,_ in dev:
            end=at+len(states)
            root=(reduced[at:end]==target[at:end])&span[at:end]
            valid.append(dict(positions=len(states),head_agreement=float(root.float().mean()),
                              live_replay_disagreements=int((~span[at:end]).sum())))
            at=end
        entries.append(dict(rank=rank,parent_rows=valid,aligned_top1_agreement=
                           float((reduced[span]==target[span]).float().mean())))
        print(rank,entries[-1]["aligned_top1_agreement"],flush=True)
    out=dict(device=torch.cuda.get_device_name(0),train_trajectories=len(train),confirm_trajectories=len(dev),
             train_rows=sum(len(x[2]) for x in train),confirmed_rows=len(ref),aligned_target_rows=int(span.sum()),
             seconds=perf_counter()-t0,ranks=entries,scope=
             "Same checkpoint and true prompts generated and replayed on one auxiliary RTX 4090. "
             "Train-fitted final-state POD uses disjoint locally constructed prompt groups. "
             "This is a projected target-head oracle with exact observed states.")
    (ROOT/"live_head_oracle_4090.json").write_text(json.dumps(out,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

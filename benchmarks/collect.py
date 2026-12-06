"""Collect frozen-target activations on training-source prompts, split by problem."""
import argparse
import json
import random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def corpus():
    math=[json.loads(s) for s in Path("data/prior/raw/gsm8k_train.jsonl").read_text().splitlines()]
    code=[x for x in map(json.loads,Path("data/mbpp.jsonl").read_text().splitlines()) if 601<=x["task_id"]<=974]
    rng=random.Random(7921)
    rng.shuffle(math)
    rng.shuffle(code)
    rows=[]
    for i in range(240):
        split=0 if i<192 else (1 if i<216 else 2)
        q=math[i]
        rows.append((f"gsm8k-train-{i}",q["question"],q["answer"],split,"math"))
        q=code[i]
        rows.append((f"mbpp-{q['task_id']}",q["text"],q["code"],split,"code"))
    return rows

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--gen",type=int,default=96)
    a=p.parse_args()
    torch.manual_seed(732)
    t=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    t.padding_side="left"
    if t.pad_token_id is None: t.pad_token=t.eos_token
    m=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,local_files_only=True).to("cuda").eval()
    rows=corpus()
    bank={s:[] for s in ("final","middle","seq","token","split","greedy")}
    records=[]
    eos=m.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    for off in range(0,len(rows),8):
        sample=rows[off:off+8]
        prompts=[]
        for key,prompt,answer,split,domain in sample:
            prompt=prompt+("\nGive a short solution and finish with the numerical answer." if domain=="math" else "\nReturn only Python code.")
            text=t.apply_chat_template([dict(role="user",content=prompt)],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
            prompts.append(t.encode(text,add_special_tokens=False))
        use_generated=off>=256
        if use_generated:
            batch=t.pad({"input_ids":prompts},return_tensors="pt").to("cuda")
            generated=m.generate(**batch,do_sample=False,max_new_tokens=a.gen,
                                 pad_token_id=t.pad_token_id)
            responses=generated[:,batch.input_ids.shape[1]:].tolist()
            for j,answer in enumerate(responses):
                end=next((k+1 for k,x in enumerate(answer) if x in eos),len(answer))
                responses[j]=answer[:end]
        else:
            responses=[t.encode(x[2],add_special_tokens=False)[:196] for x in sample]
        seqs=[q+r for q,r in zip(prompts,responses)]
        data=t.pad({"input_ids":seqs},return_tensors="pt").to("cuda")
        out=m.model(**data,position_ids=(data.attention_mask.cumsum(1)-1).clamp_min(0),
                    use_cache=False,output_hidden_states=True)
        for j,(key,prompt,answer,split,domain) in enumerate(sample):
            n=len(responses[j])+1
            final=out.last_hidden_state[j,-n:]
            greedy=torch.cat([m.lm_head(chunk).argmax(-1) for chunk in final.split(32)])
            bank["final"].append(final.cpu())
            bank["middle"].append(out.hidden_states[m.config.num_hidden_layers//2][j,-n:].cpu())
            bank["seq"].append(torch.full((n,),off+j,dtype=torch.long))
            bank["token"].append(data.input_ids[j,-n:].cpu())
            bank["split"].append(torch.full((n,),split,dtype=torch.uint8))
            bank["greedy"].append(greedy.cpu())
            records.append(dict(seq=off+j,key=key,domain=domain,split=split,generated=use_generated,n=n))
        if off%64==0: print(off,flush=True)
    dst=Path("artifacts")/(a.tag+"-states.pt")
    torch.save({key:torch.cat(vals) for key,vals in bank.items()},str(dst)+".part")
    Path(str(dst)+".part").replace(dst)
    dst.with_suffix(".json").write_text(json.dumps(records,indent=2))
    print("saved",dst,sum(x["n"] for x in records),flush=True)
if __name__=="__main__":
    main()

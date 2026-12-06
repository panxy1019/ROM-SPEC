"""Larger training-only latent bank on GSM8K train and CPython standard-library text."""
import argparse,json,random,sysconfig
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from src.rom import ROMSpec

def make_examples():
    r=random.Random(75821)
    raw=[json.loads(x) for x in Path("data/prior/raw/gsm8k_train.jsonl").read_text().splitlines()]
    # Previous corpus shuffles math first, then code. Its split IDs never enter this bank.
    prev=random.Random(7921);prev.shuffle(raw)
    math=[("gsm-train",x["question"],x["answer"]) for x in raw[240:2640]]
    folder=Path(sysconfig.get_path("stdlib"))
    files=[p for p in folder.rglob("*.py") if not any(s in {"test","tests","site-packages","dist-packages","ensurepip"} for s in p.parts)]
    files=sorted(files)
    code=[]
    for f in files:
        try: lines=f.read_text(encoding="utf-8").splitlines(keepends=True)
        except (UnicodeError,OSError): continue
        for i in range(10,len(lines)-12,31):
            q="".join(lines[max(0,i-10):i])
            a="".join(lines[i:i+16])
            if a.strip() and len(a)>80:code.append((str(f.relative_to(folder)),q,a))
    r.shuffle(code);code=code[:2400]
    seqs=[v for pair in zip(math,code) for v in pair]
    r.shuffle(seqs)
    return seqs

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True);p.add_argument("--rom",required=True)
    p.add_argument("--out",required=True);p.add_argument("--chunk",type=int,required=True)
    a=p.parse_args()
    tok=AutoTokenizer.from_pretrained(a.model);tok.padding_side="left"
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16).cuda().eval()
    rom=ROMSpec.load(a.rom,device="cuda")
    rows=make_examples()[1200*a.chunk:1200*(a.chunk+1)]
    assert len(rows)==1200
    zs=[];tokens=[];labels=[];seqs=[]
    for start in range(0,len(rows),16):
        group=rows[start:start+16]
        prompts=[];answers=[]
        for j,(source,q,a_text) in enumerate(group):
            if source=="gsm-train":
                if j%3==0:
                    q=tok.apply_chat_template([dict(role="user",content=q)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                else:q=q+"\n"
            prompts.append(tok.encode(q,add_special_tokens=True)[-192:])
            answers.append(tok.encode(a_text,add_special_tokens=False)[:144])
        if start%64==0:
            encoded=tok.pad({"input_ids":prompts},return_tensors="pt").to("cuda")
            result=model.generate(**encoded,do_sample=False,max_new_tokens=80,pad_token_id=tok.pad_token_id)
            ids=result[:,encoded.input_ids.shape[1]:].tolist()
            ends=model.generation_config.eos_token_id
            ends=set(ends if isinstance(ends,list) else [ends])
            answers=[seq[:next((k+1 for k,t in enumerate(seq) if t in ends),len(seq))] for seq in ids]
        inputs=tok.pad({"input_ids":[q+t for q,t in zip(prompts,answers)]},return_tensors="pt").to("cuda")
        h=model.model(**inputs,position_ids=(inputs.attention_mask.cumsum(1)-1).clamp_min(0),use_cache=False).last_hidden_state
        # Contiguous rows from this one forward are used only as training targets.
        for j,answer in enumerate(answers):
            n=len(answer)+1
            z=h[j,-n:]
            zs.append(rom.encode(z).half().cpu());tokens.append(inputs.input_ids[j,-n:].cpu())
            labels.append(torch.cat([model.lm_head(x).argmax(-1) for x in z.split(32)]).cpu())
            seqs.append(torch.full((n,),a.chunk*1200+start+j,dtype=torch.long))
        if start%160==0:print(start,flush=True)
    dst=Path(a.out)
    torch.save(dict(z=torch.cat(zs),token=torch.cat(tokens),greedy=torch.cat(labels),seq=torch.cat(seqs)),str(dst)+".part")
    Path(str(dst)+".part").replace(dst)
    print("examples",len(rows),"rows",sum(map(len,zs)),flush=True)
if __name__=="__main__":main()

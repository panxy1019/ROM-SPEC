"""Build verified full-prefix auxiliary trajectories from the frozen public target."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from live_head_oracle_4090 import prompts

ROOT=Path(__file__).resolve().parent
TARGET=ROOT/"Qwen3-8B"
LAYERS=(1,9,17,25,33)

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda:handle.read(8*1024*1024),b""):
            h.update(part)
    return h.hexdigest()

@torch.inference_mode()
def main():
    start=perf_counter()
    target=AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,dtype=torch.bfloat16,
                use_safetensors=True,attn_implementation="sdpa").cuda().eval()
    tok=AutoTokenizer.from_pretrained(TARGET,local_files_only=True)
    tok.padding_side="left"
    eos=target.generation_config.eos_token_id
    marked=set(eos if isinstance(eos,list) else [eos])
    outputs={}
    for split,cohort in (("train",prompts(0,112)),("development",prompts(1024,48))):
        rows=[]
        for i in range(0,len(cohort),8):
            current=cohort[i:i+8]
            rendered=tok.apply_chat_template([[dict(role="user",content=text)] for _,text in current],
                                              tokenize=False,enable_thinking=False,add_generation_prompt=True)
            prompts_batch=tok(rendered,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
            result=target.generate(**prompts_batch,do_sample=False,max_new_tokens=128)
            for j,(key,_) in enumerate(current):
                input_ids=prompts_batch.input_ids[j,prompts_batch.attention_mask[j].bool()]
                chosen=result[j,prompts_batch.input_ids.shape[1]:]
                values=chosen.tolist()
                stop=next((at+1 for at,x in enumerate(values) if x in marked),len(values))
                chosen=chosen[:stop]
                consumed=torch.cat((input_ids,chosen[:-1]))[None]
                position=torch.arange(consumed.shape[1],device="cuda")[None]
                replay=target.model(consumed,position_ids=position,use_cache=False,output_hidden_states=True)
                ground=target.lm_head(replay.last_hidden_state[0,len(input_ids)-1:]).argmax(-1)
                # In Qwen's hidden-state list entry 0 is the embedding; layer output i is entry i+1.
                history=torch.stack([replay.hidden_states[n+1][0] for n in LAYERS],dim=1).contiguous().cpu()
                rows.append(dict(id=key,prompt=len(input_ids),initial=input_ids.int().cpu(),
                                 generated=chosen.int().cpu(),target_replay=ground.int().cpu(),
                                 history=history))
            if (i//8)%2==0:
                print(split,len(rows),"generated and replayed",flush=True)
        path=ROOT/f"target_bank_{split}.pt"
        partial=path.with_suffix(".partial.pt")
        torch.save(rows,partial)
        partial.replace(path)
        outputs[split]=dict(sha256=digest(path),prompts=len(rows),target_positions=sum(len(r["generated"]) for r in rows),
                            aligned_positions=sum(int((r["generated"]==r["target_replay"]).sum()) for r in rows))
    result=dict(scope="RTX 4090 auxiliary generation and exact target-feature collection for verified prefixes.",
                layers=LAYERS,files=outputs,elapsed_seconds=perf_counter()-start,
                checkpoint_sha256=digest(ROOT/"qwen_public_receipt.json"))
    (ROOT/"target_bank_receipt.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result,flush=True)

if __name__=="__main__":
    main()

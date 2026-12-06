"""Run a small locally constructed Qwen3-8B BF16 inference qualification on the 4090."""
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root=Path(__file__).resolve().parent
location=root/"Qwen3-8B"
receipt=json.loads((root/"qwen_public_receipt.json").read_text(encoding="utf-8"))
torch.manual_seed(84201)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
device=torch.device("cuda",0)
tokenizer=AutoTokenizer.from_pretrained(location,local_files_only=True)
setup=perf_counter()
model=AutoModelForCausalLM.from_pretrained(location,local_files_only=True,dtype=torch.bfloat16,
                                           use_safetensors=True,attn_implementation="sdpa").eval().to(device)
torch.cuda.synchronize()
loaded=perf_counter()-setup
prompts=[
    "Explain whether 11, 17, and 25 are prime. End with three true or false answers.",
    "Write a short Python function that returns the greatest common divisor of two integers.",
    "Explain the meaning of a matrix's transpose in a short paragraph.",
    "What would you check if a timing script reported negative elapsed time?",
    "Sort 19, 23, 11, 5 and 31 in ascending order and compute the median.",
    "Write two Python examples of passing a keyword argument.",
    "Give a brief explanation of why floating point sums can depend on the order of evaluation.",
    "In two sentences explain the difference between median latency and throughput.",
]
tokenizer.padding_side="left"
rendered=tokenizer.apply_chat_template([[dict(role="user",content=x)] for x in prompts],tokenize=False,
                                      enable_thinking=False,add_generation_prompt=True)
results=[]
with torch.inference_mode():
    for count in (1,4,8):
        batch=tokenizer(rendered[:count],return_tensors="pt",padding=True,add_special_tokens=False).to(device)
        feed=model.generate(**batch,do_sample=False,max_new_tokens=8)
        assert (feed[:,batch.input_ids.shape[1]:] >= 0).all()
        torch.cuda.synchronize()
        start=perf_counter()
        out=model.generate(**batch,do_sample=False,max_new_tokens=64)
        torch.cuda.synchronize()
        after=perf_counter()-start
        generated=out[:,batch.input_ids.shape[1]:].cpu()
        text=tokenizer.batch_decode(generated,skip_special_tokens=True)
        if len(text)!=count or any(not x.strip() for x in text):
            raise ValueError(f"An actual BF16 sequence at B{count} was empty")
        results.append(dict(batch=count,seconds=after,generated_ids=generated.tolist(),
                            text=text,allocated_peak_mib=torch.cuda.max_memory_allocated()>>20,
                            reserved_peak_mib=torch.cuda.max_memory_reserved()>>20))
x=dict(device=torch.cuda.get_device_name(0),dtype="bfloat16",torch=torch.__version__,cuda=torch.version.cuda,
       target=receipt,model_ready_seconds=loaded,rows=results,
       scope="Auxiliary 4090 standalone BF16 Hugging Face inference. Prompts are local fixtures.")
(root/"qwen4090_smoke.json").write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"B": [row["batch"] for row in results],"allocated_peak_mib":results[-1]["allocated_peak_mib"],
                  "reserved_peak_mib":results[-1]["reserved_peak_mib"]}),flush=True)

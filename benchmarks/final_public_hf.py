"""Three public HF generate controls and a paired production ROM on frozen prompts."""
import argparse
import functools
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from transformers.cache_utils import StaticCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from benchmarks import paired_rom as p
from benchmarks.run_refined_quality import timing_options
from src.target_graph import TargetGraphArena

OUT = Path("results/final-public-hf")
REFERENCES = {
    "q8":"results/paired-qwen-refined-original-b1.json",
    "l8":"results/transfer-study/llama8b/tree-llama-budgeted-wide-b1.json",
    "q14":"results/transfer-study/qwen14b/tree-q14-budgeted-wide-b1.json",
}

class HFGraphDecode:
    """Replay exactly the HF-provided positions and validity mask for width one."""
    def __init__(self, model, arena):
        self.core = model.model
        self.forward = self.core.forward
        self.arena = arena
        self.calls = Counter()
        self.dtype = model.dtype

    def __enter__(self):
        @functools.wraps(self.forward)
        def replay(*args, **kw):
            ids = kw["input_ids"]
            assert kw["past_key_values"] is self.arena.cache
            if ids.shape[1] != 1:
                self.calls["prefill"] += 1
                return self.forward(*args, **kw)
            mask = kw.get("attention_mask")
            if isinstance(mask, dict):
                mask = mask["full_attention"]
            if mask is None:
                raise RuntimeError("A static-cache graph requires an explicit valid-key mask")
            if mask.ndim == 2:
                valid = torch.nn.functional.pad(mask.bool(),(0,self.arena.capacity-mask.shape[-1]))
                mask = valid[:,None,None,:]
            assert mask.shape[-2:] == (1,self.arena.capacity)
            mask = mask.expand(ids.shape[0], 1, 1, self.arena.capacity)
            if mask.dtype == torch.bool:
                mask = torch.zeros_like(mask, dtype=self.dtype).masked_fill_(~mask,torch.finfo(self.dtype).min)
            hidden = self.arena.verify(ids,kw["position_ids"].expand_as(ids),mask)
            self.calls["decode"] += 1
            return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=self.arena.cache)
        self.core.forward = replay
        return self
    def __exit__(self,*exc):
        self.core.forward = self.forward

def generate(model,batch,pad,budget,cache=None):
    kwargs = {} if cache is None else {"past_key_values":cache}
    ids,mask=batch
    out=model.generate(input_ids=ids,attention_mask=mask.long(),max_new_tokens=budget,
                       do_sample=False,eos_token_id=None,pad_token_id=pad,use_cache=True,
                       disable_compile=True,**kwargs)
    assert out.shape == (len(ids),ids.shape[1]+budget)
    return out[:,ids.shape[1]:]

@torch.inference_mode()
def run(key,count,budget):
    OUT.mkdir(exist_ok=True)
    base=json.loads(Path(REFERENCES[key]).read_text())
    cert=base["rom_settings"]["tree_certificate"]
    policy=json.loads(Path("artifacts/qwen-adaptive-budget-cap16.json").read_text())
    if key!="q8":
        policy.update(rom_sha256=base["rom_settings"]["sha256"],certificate_sha256=cert["sha256"],
                      protected_depth=cert["protected_depth"],prune_ratio=cert["prune_ratio"],
                      selection_report="Qwen 16/28 selector with previously fitted target-specific certificate")
    policy_path=OUT/f"{key}-policy.json"
    policy_path.write_text(json.dumps(policy,indent=2))
    flags=timing_options(base)
    dest=OUT/f"{key}.json"
    sys.argv=[sys.argv[0],*flags,"--output",str(dest),"--adaptive-tree-budget",str(policy_path)]
    a=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    dev=torch.device("cuda:0")
    decode,verhash=p.verifier_decoder(a)
    model_path=a.model
    if key=="q14" and (OUT/"q14-local-dir.txt").is_file() and (OUT/"q14-staged-receipt.json").is_file():
        staged=Path((OUT/"q14-local-dir.txt").read_text().strip())
        receipt=(OUT/"q14-staged-receipt.json").read_text()
        if staged.is_dir() and (staged/"origin.sha256.json").is_file():
            src=json.loads(receipt)
            assert src==json.loads((staged/"origin.sha256.json").read_text())
            assert all((staged/k).stat().st_size==(Path(a.model)/k).stat().st_size for k in src)
            model_path=str(staged)
    model,tok=p.load_model(model_path,a.dtype,dev,a.attn_implementation)
    rom,meta=p.load_rom(a,dev)
    cert=p.configure_tree(rom,meta,a,dev)
    measure_suite(key,count,budget,dest,dev,decode,verhash,model,tok,rom,meta,cert,a)

@torch.inference_mode()
def run_preloaded(key,model,tok,decode,rom,dev,args,report):
    """Use the same measured ROM and cached model as the shared-verifier sweep."""
    OUT.mkdir(exist_ok=True)
    return measure_suite(key,8,32,OUT/f"{key}.json",dev,decode,report["verifier_sha256"],model,tok,
                         rom,report["rom_settings"],args.loaded_tree_certificate,args,args.graph_arenas)

@torch.inference_mode()
def measure_suite(key,count,budget,dest,dev,decode,verhash,model,tok,rom,meta,cert,a,arenas=None):
    suites,source=p.load_suites(["gsm8k","humaneval"],count,[1,4],48)
    rows=next(iter(suites.values()))
    pad=p.pad_id_for(tok,p.stop_ids(model,tok))
    controls=["hf_eager","hf_static_eager","hf_graph","rom_graph"]
    out=dict(complete=False,model=a.model,rom=meta,verifier=verhash,inputs=source,budget=budget,
             capacity=512,torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),
             harness=p.file_digest(Path(__file__)),static_eager_graph_checks={},pairs=[])
    for b in (4,1):
        graph=arenas["target",b] if arenas is not None else TargetGraphArena(model,b,512,[1])
        romarena=arenas["rom",b] if arenas is not None else TargetGraphArena(model,b,512,[4,8,16,25,28,33,49])
        orders=[(0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)]
        for index in range(-1,len(rows)//b):
            start=max(index,0)*b
            group=rows[start:start+b]
            batch=tuple(t.to(dev) for t in p.group_prompts(tok,group,pad))
            order=orders[index%4]
            obs={}
            for i in order:
                arm=controls[i]
                counts={}
                if arm=="rom_graph":
                    tokens,s=p.measure(model,decode,rom,batch,dev,budget,a.k,True,
                       tree_certificate=cert,tree_prune_ratio=a.tree_prune_ratio,fixed_shortlist=a.fixed_shortlist,
                       tree_protected_depth=a.tree_protected_depth,tree_rank_routing=a.tree_rank_routing,target_graph=romarena)
                    t=s["wall_seconds"];counts={k:s[k] for k in ("matched_draft","verify_calls","committed_by_verification")}
                else:
                    graph.reset()
                    torch.cuda.synchronize()
                    begin=perf_counter()
                    if arm=="hf_graph":
                        with HFGraphDecode(model,graph) as replay:
                            tokens=generate(model,batch,pad,budget,graph.cache)
                        assert replay.calls=={"prefill":1,"decode":budget-1}, replay.calls
                        counts=dict(replay.calls)
                    else:
                        tokens=generate(model,batch,pad,budget,graph.cache if arm=="hf_static_eager" else None)
                    torch.cuda.synchronize()
                    t=perf_counter()-begin
                obs[arm]=dict(seconds=t,tokens=tokens.tolist(),**counts)
            graph_tokens=obs["hf_graph"]["tokens"]
            eager_tokens=obs["hf_static_eager"]["tokens"]
            first_ok=all(g[0]==e[0] for g,e in zip(graph_tokens,eager_tokens))
            assert first_ok,"Shared prefill produced different first tokens"
            if index<0:
                out["static_eager_graph_checks"][b]=dict(sequences=b,token_matches=sum(x==y for g,e in zip(graph_tokens,eager_tokens) for x,y in zip(g,e)),total=b*budget)
                print("warmup",b,out["static_eager_graph_checks"][b],flush=True)
            else:
                out["pairs"].append(dict(batch=b,group=index,ids=[v["id"] for v in group],
                                        order=[controls[i] for i in order],arms=obs))
                p.save_json(dest,out)
        del graph,romarena
    out["complete"]=True
    p.save_json(dest,out)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=REFERENCES)
    cli.add_argument("--count",type=int,default=8,help="Unique inputs per task")
    cli.add_argument("--budget",type=int,default=32)
    opt=cli.parse_args()
    if opt.model=="q14" and (OUT/"q14-preloaded.enabled").exists():
        print("Qwen14 public comparison assigned to the CPU-preloaded worker",flush=True)
    elif opt.model=="l8" and (OUT/"l8-preloaded.enabled").exists():
        print("Llama public generate comparison assigned to the expanded matrix process",flush=True)
    else:
        run(opt.model,opt.count,opt.budget)

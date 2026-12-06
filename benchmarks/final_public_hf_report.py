"""Rebuild comparisons using the literal GenerationMixin.generate interface."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/"results/paper_artifacts"
raw=ROOT/"results/final-public-hf"
labels={"hf_eager":"HF eager, default cache","hf_static_eager":"HF eager, static cache","hf_graph":"HF graph, static cache"}
names={"q8":"Qwen3-8B","l8":"Llama-3.1-8B","q14":"Qwen3-14B"}
rows=[]
checks=[]
heading = """## Direct comparisons through Hugging Face `model.generate()`

All three target-only controls use the public Transformers generation loop, the frozen target, greedy decoding, SDPA, and a 32-token fixed output. HF eager uses the model’s default dynamic cache. The static eager control and graph control share one preallocated 512-position cache. The graph adapter replays the same target backbone for width-one decode using generation’s position IDs and attention mask. The output head, token choice and loop run through Transformers in all three. ROM uses the compiled dynamic 16/28 policy and its own tree verifier. Prefill, token selection and Python control flow are timed; model loading, compilation, graph capture and the warm-up group are excluded. Baseline comparison through the shared verifier is reported separately.

There are eight GSM8K and eight HumanEval inputs per model at offsets 48–55 per task. Each group receives all four arms in a balanced rotating order. Each B=1 cell has 16 groups; each B=4 cell has four. All four arms of a group have equal generated token counts. The ROM measurement is shared across the three paired comparisons within a group. The column labeled IQR is between-group variation. Intervals in the CSV use a prompt-group bootstrap stratified by task (20,000 draws) and are especially coarse at B=4. Each nonprefill graph replay is counted; the script verifies 31 replays per 32-token completion.

| Model | B | HF control | HF tok/s | ROM tok/s | Paired speedup [IQR] |
|---|---:|---|---:|---:|---:|"""
lines=[heading]
for key,name in names.items():
    path=raw/f"{key}.json"
    data=json.loads(path.read_text())
    assert data["complete"] and data["budget"]==32
    meta=data["rom"]
    policy=meta["adaptive_tree_budget"]
    policy_bytes=Path(policy["path"]).read_bytes()
    assert hashlib.sha256(policy_bytes).hexdigest()==policy["sha256"]
    assert meta["tree_query_budget"]==28 and json.loads(policy_bytes)["compact_cap"]==16
    assert hashlib.sha256(Path(meta["path"]).read_bytes()).hexdigest()==meta["sha256"]
    cert=meta["tree_certificate"]
    assert hashlib.sha256(Path(cert["path"]).read_bytes()).hexdigest()==cert["sha256"]
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    code=raw/f"{key}_harness.py"
    assert hashlib.sha256(code.read_bytes()).hexdigest()==data["harness"]
    for b in (1,4):
        pairs=[x for x in data["pairs"] if x["batch"]==b]
        n=len(pairs)
        assert n*b==16 and len({i for x in pairs for i in x["ids"]})==16
        for x in pairs:
            assert x["arms"]["hf_graph"]["decode"]==31
            for arm in x["arms"].values():
                assert len(arm["tokens"])==b and all(len(s)==32 for s in arm["tokens"])
        both=[(g,e) for x in pairs for g,e in zip(x["arms"]["hf_graph"]["tokens"],x["arms"]["hf_static_eager"]["tokens"])]
        exact_same=sum(g==e for g,e in both)
        position_matches=sum(a==b for g,e in both for a,b in zip(g,e))
        checks.append(f"| {name} | {b} | {exact_same}/{len(both)} | {position_matches}/{len(both)*32} |")
        rom=np.array([x["arms"]["rom_graph"]["seconds"] for x in pairs])
        for arm,label in labels.items():
            native=np.array([x["arms"][arm]["seconds"] for x in pairs])
            ratios=native/rom
            q=np.quantile(ratios,[.25,.5,.75])
            rng=np.random.default_rng(191151)
            indices=[np.array([i for i,x in enumerate(pairs) if x["ids"][0].lower().startswith(tag)]) for tag in ["gsm8k","humaneval"]]
            assert sum(map(len,indices))==n
            ix=np.concatenate([rng.choice(g,(20000,len(g)),replace=True) for g in indices],axis=1)
            ci=np.quantile(np.median(ratios[ix],axis=1),[.025,.975])
            tps,rtps=np.median(b*32/native),np.median(b*32/rom)
            m=sum(x["arms"]["rom_graph"]["matched_draft"] for x in pairs)
            v=sum(x["arms"]["rom_graph"]["verify_calls"] for x in pairs)
            u=sum(x["arms"]["rom_graph"]["committed_by_verification"] for x in pairs)
            exact=sum(sum(g==h for g,h in zip(x["arms"][arm]["tokens"],x["arms"]["rom_graph"]["tokens"])) for x in pairs)
            rows.append(dict(model=name,batch=b,control=arm,unique_prompts=16,groups=n,
                             native_tok_s=tps,rom_tok_s=rtps,speedup=q[1],q1=q[0],q3=q[2],
                             lower_ci=ci[0],upper_ci=ci[1],matches=m,passes=v,accepted_per_seq=m/(b*v),
                             tau=1+m/(b*v),actual_commits_per_seq_pass=u/(b*v),exact_sequences_vs_rom=exact,
                             raw=str(path.relative_to(ROOT)),sha256=sha))
            lines.append(f"| {name} | {b} | {label} | {tps:.2f} | {rtps:.2f} | {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}] |")
    # Verify counterbalanced order for each four-group block.
    for b in (1,4):
        orders=[r["order"] for r in data["pairs"] if r["batch"]==b]
        assert all(len(set(col))==4 for k in range(0,len(orders),4) for col in zip(*orders[k:k+4]))
    lines.append("")
with (PAPER/"final_public_hf.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
lines+=["", "### Static eager and CUDA graph agreement under public generation", "", "Both arms use the same HF generation loop, weights, static cache capacity and prompt. The counts below compare emitted IDs at 32 output positions per prompt.", "",
        "| Target | B | Identical completions | Identical token positions |","|---|---:|---:|---:|",*checks,""]
lines+=["[Machine-readable table](final_public_hf.csv) · [Vector figure](final_public_hf.svg) · [Benchmark implementation](../../benchmarks/final_public_hf.py)",""]
(PAPER/"final_public_hf.md").write_text("\n".join(lines).replace("|\n\n|","|\n|"))
fig,axes=plt.subplots(1,2,figsize=(8.6,3.7),sharey=True,layout="constrained")
for axis,b in zip(axes,(1,4)):
    for j,(arm,lab) in enumerate(labels.items()):
        rr=[x for x in rows if x["control"]==arm and x["batch"]==b]
        x=np.arange(3)+(j-1)*.16
        v=np.array([z["speedup"] for z in rr])
        axis.errorbar(x,v,yerr=np.stack([v-[z["q1"] for z in rr],[z["q3"] for z in rr]-v]),
                      capsize=2,fmt=["o","s","^"][j],label=lab,color=["#326c8c","#a65537","#366c52"][j])
    axis.axhline(1,color=".55",ls="--",lw=.8)
    axis.set_xticks(range(3),["Qwen 8B","Llama 8B","Qwen 14B"])
    axis.set_title(f"B={b}, {16//b} distinct prompt groups")
    axis.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("ROM speedup relative to control (median, IQR)")
fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=3,fontsize=8)
for ext in ("png","svg"):
    fig.savefig(PAPER/f"final_public_hf.{ext}",dpi=250)

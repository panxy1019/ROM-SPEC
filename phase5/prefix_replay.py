"""Attribute live decode yield using the exact saved target prefixes and candidate geometry."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from benchmarks.paired_rom import file_digest, save_json
from phase3.context_collect import Capture
from phase4.corpus import TARGET
from phase4.draft import accepted, beam, trees
from phase4.fit import base_and_basis
from phase4.latent_kv import KV
from phase4.qualify import new_model
from phase4.teacher_bank import project_hidden, to_basis_device
from phase5.teacher_capture import PHASE4


def read(run,device):
    packet=json.loads((run/"prefix_live.json").read_text())
    responses={}
    for group in packet["runs"]:
        for request,row in zip(group["input_and_length"],group["rows"],strict=True):
            responses[request["id"]]=(request["input_ids"],row["output_ids"])
    for name,digest in packet["captures"].items():
        path=run/"witness"/name
        if file_digest(path)!=digest:
            raise ValueError("The live witness file changed")
        witness=torch.load(path,map_location="cpu",weights_only=True)
        id_=witness["id"]
        if id_ not in responses:
            raise ValueError("No target response for an instrumented request")
        device_keys=("seed","key","value","position","packed")
        for key in device_keys:
            witness[key]=witness[key].to(device)
        yield witness,responses[id_]


def numerical_head(target,states,idx,word):
    logits=target.lm_head(states[idx])
    winner=int(logits.argmax())
    selected=float(logits[word])
    maximum=float(logits[winner])
    return winner,maximum-selected


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recorded",type=Path)
    cli.add_argument("--checkpoint",type=Path,required=True)
    cli.add_argument("--basis",type=Path,default=PHASE4/"basis.pt")
    args=cli.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    torch.set_float32_matmul_precision("high")
    base,basis=base_and_basis(args.basis)
    model,config=new_model(args.checkpoint,args.basis,base,basis)
    frequency=model.frequency
    model.to(dtype=torch.bfloat16)
    model.frequency=frequency
    features=to_basis_device(basis,"cuda")
    p=features["middle"]
    target=AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda().eval()
    capture=Capture(target,None,p["layer_indices"])
    measurements=[]
    known=set()
    prior_name=None
    for entry,request in sorted(read(args.recorded,"cuda"),key=lambda x:(x[0]["id"],x[0]["offset"])):
        prompt,generated=request
        name=entry["id"]
        offset=entry["offset"]
        consumed=prompt+generated[:-1]
        if consumed[:len(entry["prefix"])]!=entry["prefix"] or generated[offset]!=entry["anchor"]:
            raise ValueError("Recorded BF16 committed history differs from the delivered path")
        if name!=prior_name:
            ids=torch.tensor(consumed,device="cuda")[None]
            pos=torch.arange(len(consumed),device=ids.device)[None]
            final,_=capture.forward(ids,torch.ones_like(ids),pos,cached=False)
            final=final[0]
            z=project_hidden(features,final).bfloat16()
            m=torch.stack([(x[0].float()-a)@b for x,a,b in
                           zip(capture.features,p["mean"],p["encoder"],strict=True)],dim=1).bfloat16()
            prior_name=name
        t=entry["known_pos"]
        position=entry["position"][None]
        idx=position.clamp_min(0)
        training_known=model.encode_history(z[idx],m[idx],ids[0,idx],position)
        live_known=KV(entry["key"][None],entry["value"][None],position)
        anchor=ids.new_tensor([entry["anchor"]])
        pos=ids.new_tensor([t])
        budget=ids.new_tensor([entry["draft_width"]])
        depth,lanes,cap=entry["shape"]
        rendered={}
        for label,seed,history in (("cached",entry["seed"][None],live_known),("reconstructed",z[t:t+1],training_known)):
            order=beam(model,seed,anchor,pos,history,budget,depth=depth,lanes=lanes)
            plan=trees(order,anchor,depth=depth,lanes=lanes,cap=cap)[0]
            rendered[label]=plan
        truth=generated[offset+1:offset+1+8]
        live=entry["realized_u"]-1
        selected=entry["verified_selected"]
        expected=[entry["same_pass_verifier_winners"][j].item() for j in selected]
        if expected!=generated[offset+1:offset+1+len(expected)]:
            raise ValueError("The committed target winner trace must reproduce each emitted token")
        accepted_rebuilt=accepted(rendered["reconstructed"],truth,[True]*len(truth),set())
        root_winner,score_gap=numerical_head(target,final,min(t+1,len(final)-1),entry["same_pass_verifier_winners"][0])
        hits=[]
        for k,y in enumerate(truth):
            row=t+k
            if row+1>=len(consumed):
                break
            current=ids[0,row+1:row+2]
            history_positions=torch.arange(row+1-model.arch.history,row+1,device=ids.device).clamp_min(-1)[None]
            source=history_positions.clamp_min(0)
            state=model.encode_history(z[source],m[source],ids[0,source],history_positions)
            pred,_=model.step(z[row:row+1,None],current[:,None],(pos+k+1)[:,None],state)
            guess=model.shortlist[model.logits(pred).argmax(-1)].item()
            hits.append(guess==y)
        known.add(name)
        measurements.append(dict(id=name,offset=offset,marker=entry["marker"],active_batch=entry["active_batch"],
           delivered=entry["realized_u"],live_accepted=live,reconstructed_accepted=accepted_rebuilt,
           cached_exact_tree=entry["tokens"]==rendered["cached"].tokens and entry["parents"]==rendered["cached"].parents,
           rebuilt_exact_tree=entry["tokens"]==rendered["reconstructed"].tokens and entry["parents"]==rendered["reconstructed"].parents,
           primary_agreement=rendered["cached"].tokens[:2]==rendered["reconstructed"].tokens[:2],
           frozen_hf_root_matches_live=root_winner==int(entry["same_pass_verifier_winners"][0]),
           frozen_hf_root_gap=score_gap,verified_position=t,teacher_reanchored_hits=hits))
    capture.close()
    stats={}
    for mark in sorted({r["marker"] for r in measurements}):
        cohort=[r for r in measurements if r["marker"]==mark]
        stats[mark]={k:sum(v[k] for v in cohort)/len(cohort) for k in (
            "live_accepted","reconstructed_accepted","cached_exact_tree","rebuilt_exact_tree",
            "primary_agreement","frozen_hf_root_matches_live")}
        stats[mark]["anchors"]=len(cohort)
    save_json(out/"prefix_attribution.json",dict(records=measurements,stats=stats,independent_prompts=len(known),
              checkpoint_sha256=file_digest(args.checkpoint),scope="Paired same logical prefix after real SGLang consumption. "
              "Cached repeat and reconstructed HF replay comparisons use the same width and identical pending anchor. "
              "Teacher-reanchored hits use actual complete-prefix target states." ))
    print(stats,flush=True)


if __name__=="__main__":
    main()

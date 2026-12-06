"""Compose the learned small DSpark model into the existing native verifier format."""

import argparse
import json
import os
from pathlib import Path

from safetensors.torch import save_file
import torch

from benchmarks.paired_rom import file_digest, save_json
from phase5.teacher_capture import DSPARK


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint",type=Path)
    cli.add_argument("--context-basis",required=True,type=Path)
    args=cli.parse_args()
    source=torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=True)
    arch=source["config"]
    if arch["family"]!="dspark" or arch["steps"]!=7 or arch["markov_rank"]!=256:
        raise ValueError("The existing native verifier requires the trained block7 and Markov256 student")
    if source["context_basis_sha256"]!=file_digest(args.context_basis):
        raise ValueError("The deployment needs the identical target feature coordinate maps")
    projections=torch.load(args.context_basis,map_location="cpu",mmap=True,weights_only=True)
    params=source["state"]
    D=projections["context_maps"]
    groups=params["context.weight"].split([m["basis"].shape[1] for m in D],dim=1)
    full=torch.cat([W.float()@fit["basis"].mT for W,fit in zip(groups,D,strict=True)],dim=1)
    bias=params["context.bias"].float()-sum(
        W.float()@fit["mean"] for W,fit in zip(full.split(4096,dim=1),D,strict=True))
    out=Path(os.environ["ROM_NEXT_RUN"])/"model"
    out.mkdir()
    cfg=json.loads((DSPARK/"config.json").read_text())
    rank=arch["rank"]
    settings=dict(hidden_size=rank,intermediate_size=arch["ffn"] or rank*3,
                  num_hidden_layers=arch["layers"],num_attention_heads=arch["heads"],
                  num_key_value_heads=arch["kv_heads"],head_dim=rank//arch["heads"],
                  layer_types=["full_attention"]*arch["layers"],p5_compact_student=True,
                  p5_student_shortlist=len(params["ids"]),p5_target_hidden_size=4096)
    cfg.update(settings)
    if cfg["target_layer_ids"]!=projections["layers"]:
        raise ValueError("The foreground SGLang capture layers differ from the student encoder")
    state={"fc.weight":full,"fc.bias":bias,"hidden_norm.weight":params["context_norm.weight"],
           "norm.weight":params["final_norm.weight"],"student_input.weight":params["input.weight"],
           "student_mask":params["mask"],"student_head.weight":params["head.weight"][:-1],
           "student_head.bias":params["head.bias"][:-1],"student_ids":params["ids"].long(),
           "markov_head.markov_w1.weight":params["markov_embeddings"],
           "markov_head.markov_w2.weight":params["markov.weight"][:-1]}
    for i in range(arch["layers"]):
        prefix=f"blocks.{i}."
        names={"self_attn.q_proj":"q","self_attn.k_proj":"k","self_attn.v_proj":"v","self_attn.o_proj":"o",
               "self_attn.q_norm":"q_norm","self_attn.k_norm":"k_norm","input_layernorm":"input_norm",
               "post_attention_layernorm":"ffn_norm","mlp.gate_proj":"gate","mlp.up_proj":"up","mlp.down_proj":"down"}
        for dst,old in names.items():
            state[f"layers.{i}.{dst}.weight"]=params[f"{prefix}{old}.weight"]
    # Check the exact algebra while the inputs and projections are still FP32.
    probe=torch.randn(5,20480)
    original=torch.cat([(x-fit["mean"])@fit["basis"] for x,fit in zip(probe.split(4096,dim=1),D,strict=True)],dim=1)
    target=torch.nn.functional.linear(original,params["context.weight"].float(),params["context.bias"].float())
    actual=torch.nn.functional.linear(probe,full,bias)
    torch.testing.assert_close(actual,target,rtol=.003,atol=.002)
    saved={k:v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous() for k,v in state.items()}
    save_file(saved,out/"model.safetensors")
    save_json(out/"config.json",cfg)
    save_json(out/"p5_export.json",dict(checkpoint_sha256=file_digest(args.checkpoint),
              context_basis_sha256=file_digest(args.context_basis),architecture=settings,
              weight_sha256=file_digest(out/"model.safetensors"),config_sha256=file_digest(out/"config.json"),
              dtype="bfloat16",
              scope="Native causal target verification; low-dimensional block and KV, shared target embedding, "
                    "self-conditioned Markov head. The training other bucket is outside inference proposals."))
    print(f"Exported native-feedable rank {rank} with {len(saved)} mapped tensors",flush=True)


if __name__=="__main__":
    main()

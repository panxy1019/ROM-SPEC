"""Adapt the pinned official full-width Qwen3 TTT7 weights to SGLang's native EAGLE worker."""

import argparse
import json
import os
from pathlib import Path
from types import MethodType

from benchmarks.paired_rom import file_digest, save_json
from phase3.serving_deployment import set_option
from phase5.eagle_capture import REVISION, TEACHER, WEIGHTS
from phase5.teacher_capture import LAYERS


def add_flags(parser):
    parser.add_argument("--phase5-eagle-official",type=Path)
    parser.add_argument("--phase5-official-eagle-tree",type=int,nargs=3,metavar=("DEPTH","LANES","Q"),default=(3,1,4))
    parser.add_argument("--phase5-official-eagle-head-rank",type=int,default=0)
    parser.add_argument("--phase5-official-eagle-head-basis",type=Path)


def configure(family,argv,env,receipt,args):
    for key in ("ROM_P5_OFFICIAL_EAGLE", "ROM_P5_OFFICIAL_EAGLE_HEAD"):
        env.pop(key,None)
    rank=args.phase5_official_eagle_head_rank
    basis=args.phase5_official_eagle_head_basis
    if bool(rank)!=bool(basis) or (rank and args.phase5_eagle_official is None):
        raise ValueError("The optional native projection needs a calibrated rank and teacher")
    path=args.phase5_eagle_official
    if path is None:
        return
    if family!="eagle3":
        raise ValueError("The official Qwen3 teacher uses SGLang's native EAGLE-3 worker")
    path=path.resolve(strict=True)
    record=json.loads(path.with_name("official_eagle.json").read_text(encoding="utf-8"))
    if (record["revision"]!=REVISION or record["weights_sha256"]!=WEIGHTS
        or record["config_sha256"]!=file_digest(path/"config.json") or
        (path/"model.safetensors").resolve()!= (TEACHER/"model.safetensors").resolve(strict=True)):
        raise ValueError("The native model must be the frozen official teacher")
    depth,lanes,cap=args.phase5_official_eagle_tree
    if not 1<=depth<=7 or lanes not in (1,2) or not 2<=cap<=1+depth*lanes:
        raise ValueError("Unsupported native EAGLE-3 verifier geometry")
    set_option(argv,"--speculative-draft-model-path",path)
    set_option(argv,"--speculative-num-steps",depth)
    set_option(argv,"--speculative-eagle-topk",lanes)
    set_option(argv,"--speculative-num-draft-tokens",cap)
    env["ROM_P5_OFFICIAL_EAGLE"]="1"
    current=env.get("ROM_PHASE2_PLUGINS")
    env["ROM_PHASE2_PLUGINS"]=",".join(filter(None,(current,"rom_p5_eagle_official")))
    receipt["phase5_eagle_official"]=dict(weights_sha256=WEIGHTS,revision=REVISION,tree=[depth,lanes,cap],
                                        shared_embed_and_head=record["identical_target_tensors"])
    if rank:
        path=basis.resolve(strict=True)
        receipt["phase5_eagle_official"]["projected_head"]={"rank":rank,"basis_sha256":file_digest(path)}
        env["ROM_P5_OFFICIAL_EAGLE_HEAD"]=json.dumps(dict(rank=rank,path=str(path)))


def register():
    """Add the two trained Q/K norms omitted by the portable Llama architecture."""
    import logging
    import torch
    import torch.nn.functional as F
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models import llama_eagle3, qwen3

    cls=llama_eagle3.LlamaDecoderLayer
    original=cls.__init__

    def init(self,config,*args,**kwargs):
        original(self,config,*args,**kwargs)
        if getattr(config,"rom_p5_qwen_attention",False):
            attention=self.self_attn
            attention.q_norm=RMSNorm(attention.head_dim,eps=config.rms_norm_eps)
            attention.k_norm=RMSNorm(attention.head_dim,eps=config.rms_norm_eps)
            attention.alt_stream=None
            attention.forward_prepare_native=MethodType(qwen3.Qwen3Attention.forward_prepare_native,attention)
            logging.getLogger(__name__).info("ROM-Spec v4 official Qwen3 EAGLE TTT7 Q/K norms active")
    cls.__init__=init

    from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
    original_width=EagleDraftExtendInput.hidden_size_for

    @classmethod
    def width_for_extend(_cls,worker):
        draft=getattr(worker,"draft_runner",None) or getattr(worker,"model_runner",None)
        config=draft.model_config.hf_config
        if not getattr(config,"rom_p5_qwen_attention",False):
            return original_width(worker)
        # This engine release asks the target config for the extend buffer width.
        # The official five-layer contract is specified by the draft, which also configures actual target hooks.
        target=worker.target_worker.model_runner
        layers=tuple(config.eagle_config["eagle_aux_hidden_state_layer_ids"])
        actual=tuple(target.eagle_aux_hidden_state_layer_ids or ())
        if not worker.eagle_use_aux_hidden_state or actual!=layers or actual!=LAYERS:
            raise ValueError("Native official EAGLE extend buffer differs from the configured target capture")
        return target.model_config.hidden_size*len(layers)

    EagleDraftExtendInput.hidden_size_for=width_for_extend

    settings=os.environ.get("ROM_P5_OFFICIAL_EAGLE_HEAD")
    if settings:
        model=llama_eagle3.LlamaForCausalLMEagle3
        original_set=model.set_embed_and_head

        @torch.no_grad()
        def set_embed_and_head(self,embed,head):
            original_set(self,embed,head)
            if not getattr(self.config,"rom_p5_qwen_attention",False):
                return
            spec=json.loads(settings)
            basis=torch.load(spec["path"],map_location="cpu",mmap=True,weights_only=True)["normalized_draft"]
            rank=spec["rank"]
            if not 1<=rank<=basis["basis"].shape[-1]:
                raise ValueError("Projection rank is absent from the trained official subspace")
            decoder=basis["basis"][:,:rank].float().to(head.device)
            mean=basis["mean"].float().to(head.device)
            full=head[:self.config.vocab_size].float()
            weight=(full@decoder).to(head)
            bias=(full@mean).to(head)
            mean,encoder=mean.to(head),decoder.to(head)

            def project(_processor,hidden,_head,_bias=None):
                return F.linear((hidden.to(encoder)-mean)@encoder,weight,bias)
            self.logits_processor._compute_lm_head=MethodType(project,self.logits_processor)
            logging.getLogger(__name__).info("ROM-Spec v4 official EAGLE POD head active, rank=%d",rank)

        model.set_embed_and_head=set_embed_and_head


def main():
    from safetensors import safe_open
    from phase4.corpus import TARGET

    argparse.ArgumentParser(description=__doc__).parse_args()
    weights=TEACHER/"model.safetensors"
    if file_digest(weights)!=WEIGHTS:
        raise ValueError("Pinned DeepSpec weight hash failed")
    index=json.loads((TARGET/"model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    same=[]
    with safe_open(weights,framework="pt",device="cpu") as source:
        for tensor in ("embed_tokens.weight","lm_head.weight"):
            name="model."+tensor if tensor.startswith("embed_tokens") else tensor
            with safe_open(TARGET/index[name],framework="pt",device="cpu") as target:
                a,b=source.get_slice(tensor),target.get_slice(name)
                if a.get_shape()!=b.get_shape() or not all((a[i:i+1024]==b[i:i+1024]).all().item()
                                                           for i in range(0,a.get_shape()[0],1024)):
                    raise ValueError(f"The official tensor cannot be aliased to target weights: {tensor}")
                same.append(tensor)
    data=json.loads((TEACHER/"config.json").read_text(encoding="utf-8"))
    if data["target_layer_ids"]!=list(LAYERS) or data["draft_num_hidden_layers"]!=1:
        raise ValueError("Unexpected official TTT7 target layer recipe")
    # Keep the native engine KV, scheduler, paging, fused residuals and graph.
    data.update(architectures=["LlamaForCausalLMEagle3"],draft_vocab_size=None,
                eagle_config=dict(use_aux_hidden_state=True,eagle_aux_hidden_state_layer_ids=list(LAYERS)),
                num_aux_hidden_states=len(LAYERS),rom_p5_qwen_attention=True)
    out=Path(os.environ["ROM_NEXT_RUN"])
    model=out/"model"
    model.mkdir()
    (model/"model.safetensors").symlink_to(weights.resolve())
    save_json(model/"config.json",data)
    save_json(out/"official_eagle.json",dict(weights_sha256=WEIGHTS,revision=REVISION,
              config_sha256=file_digest(model/"config.json"),identical_target_tensors=same,
              scope="Native SGLang Qwen3-8B verifier/memory and official full-width EAGLE weights. "
                    "Full target vocabulary and exact shared embedding / LM head."))
    print(f"Verified official native draft packaging with {len(LAYERS)} auxiliary layers",flush=True)


if __name__=="__main__":
    main()

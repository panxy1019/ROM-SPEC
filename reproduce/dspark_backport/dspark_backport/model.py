"""Qwen3 DSpark draft from upstream SGLang v0.5.16, adapted to the v0.5.12 graph output."""

from collections.abc import Iterable
import logging
import os

import torch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.dflash import DFlashDraftModel
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)

DRAFT_TOKENS_KEY = "dspark_draft_tokens"
INDEXED_LOGITS_KEY = "dspark_indexed_logits"


class VanillaMarkov(nn.Module):
    """Exact full-vocabulary BF16 previous-token logit correction."""

    def __init__(self, vocab_size, rank, proposal_size=None, ids=None):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank,proposal_size or vocab_size,bias=False)
        self.register_buffer("ids",ids,persistent=False)

    def forward(self, base_logits, anchor, *, ids=None, weights=None):
        candidates = []
        previous = anchor
        if ids is None:
            ids = self.ids
        for position in range(base_logits.shape[1]):
            embedding = self.markov_w1(previous)
            correction = self.markov_w2(embedding) if weights is None else F.linear(embedding,weights)
            previous=(base_logits[:,position,:]+correction).argmax(dim=-1)
            if ids is not None:
                previous=ids[previous]
            candidates.append(previous)
        return torch.stack(candidates, dim=1)


class Qwen3DSparkModel(DFlashDraftModel):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        if quant_config is not None:
            raise ValueError("Static DSpark requires the original BF16 weights.")
        self.compact=bool(getattr(config,"p5_compact_student",False))
        proposal_size=int(config.p5_student_shortlist) if self.compact else None
        if self.compact:
            target_dim=int(config.p5_target_hidden_size)
            self.fc=nn.Linear(self.num_context_features*target_dim,config.hidden_size,bias=True)
            self.student_input=nn.Linear(target_dim,config.hidden_size,bias=False)
            self.student_mask=nn.Parameter(torch.zeros(config.hidden_size))
            self.student_head=nn.Linear(config.hidden_size,proposal_size,bias=True)
        self.markov_head=VanillaMarkov(config.vocab_size,config.markov_rank,proposal_size,
                                       torch.zeros(proposal_size,dtype=torch.long) if self.compact else None)
        self.lm_head=None
        self.student_ready=False
        self.register_buffer("draft_basis",None,persistent=False)
        self.register_buffer("draft_mean",None,persistent=False)
        self.register_buffer("draft_output",None,persistent=False)
        self.register_buffer("draft_bias",None,persistent=False)
        self.register_buffer("fused_context_basis",None,persistent=False)
        self.register_buffer("fused_context_mean",None,persistent=False)
        self.register_buffer("indexed_ids",None,persistent=False)
        self.shortlist_host = None
        self.retain_indexed_logits = False
        self.register_buffer("indexed_markov_weights",None,persistent=False)

    def attach_shared_lm_head(self, lm_head):
        if lm_head.weight.dtype != torch.bfloat16:
            raise ValueError("DSpark requires the original BF16 target LM head.")
        if lm_head.weight.shape[0] < self.config.vocab_size:
            raise ValueError("The target LM head must span the full DSpark draft vocabulary.")
        if self.compact:
            self.student_ready=True
            logger.info("ROM-Spec v4 compact DSpark active, rank=%s layers=%s shortlist=%s",
                        self.config.hidden_size,self.config.num_hidden_layers,self.config.p5_student_shortlist)
            return
        self.lm_head=lm_head
        path=os.environ.get("ROM_P5_DSPARK_BASIS")
        vocab=os.environ.get("ROM_P5_DSPARK_SHORTLIST")
        if path or vocab:
            self.attach_pod(path,vocab)

    @torch.no_grad()
    def attach_pod(self,path,vocab):
        maps=torch.load(path,map_location="cpu",mmap=True,weights_only=True) if path else {}
        w=self.lm_head.weight[:self.config.vocab_size]
        r=int(os.environ.get("ROM_P5_DSPARK_HEAD_RANK","0"))
        c=int(os.environ.get("ROM_P5_DSPARK_CONTEXT_RANK","0"))
        if vocab:
            archived=torch.load(vocab,map_location="cpu",mmap=True,weights_only=True)
            selected = archived["order"][:archived["chosen"]]
            token_ids = selected.to(device=w.device, dtype=torch.long)
            if not 1<=len(token_ids)<=len(w) or token_ids.unique().numel()!=len(token_ids):
                raise ValueError("Bad official DSpark shortlist")
            correction=self.markov_head.markov_w2
            if os.environ.get("ROM_P5_DSPARK_INDEXED_SHORTLIST")=="1":
                from .indexed_projection import indexed_projection

                if r or c or not w.is_contiguous():
                    raise ValueError("The indexed shortlist needs the shared contiguous full-width head")
                self.indexed_ids=token_ids
                self.retain_indexed_logits = os.environ.get("ROM_P5_DSPARK_RECENT_VOCAB") == "1"
                if self.retain_indexed_logits:
                    self.shortlist_host = frozenset(selected.tolist())
                    logger.info("DSpark recent verified vocabulary enabled")
                if os.environ.get("ROM_P5_DSPARK_OOV_FALLBACK") == "1":
                    self.shortlist_host = frozenset(selected.tolist())
                    logger.info("DSpark verified-token full-head fallback enabled")
                self.indexed_markov_weights=correction.weight.index_select(0,token_ids)
                self.indexed_projection=indexed_projection
                for batch in (1,2,3,4):
                    probe=w.new_zeros((batch*self.block_size,w.shape[1]))
                    indexed_projection(probe,w,token_ids)
                logger.info("ROM-Spec v4 indexed DSpark shortlist active, ids=%d padded batch<=4",len(token_ids))
            else:
                w=w.index_select(0,token_ids)
                correction.weight=nn.Parameter(correction.weight.index_select(0,token_ids),requires_grad=False)
                correction.out_features=len(token_ids)
                self.markov_head.ids=token_ids
                self.draft_output=w
                logger.info("ROM-Spec v4 official DSpark shortlist active, ids=%d",len(token_ids))
        if r:
            pair=maps["normalized_draft"]
            D=pair["basis"][:,:r].to(device=w.device)
            mean=pair["mean"].to(device=w.device)
            if D.shape!=(w.shape[1],r) or mean.shape!=(w.shape[1],):
                raise ValueError("The draft basis does not span the actual normalized DSpark states")
            self.draft_output=torch.cat([(part.float()@D).to(w) for part in w.split(8192)])
            self.draft_bias=torch.cat([F.linear(mean[None],part.float()).to(w).flatten() for part in w.split(8192)])
            self.draft_mean=mean.to(w)
            self.draft_basis=D.to(w)
        if c:
            pair=maps["fused_target_context"]
            self.fused_context_mean=pair["mean"].to(w)
            self.fused_context_basis=pair["basis"][:,:c].to(w)
            if self.fused_context_basis.shape!=(w.shape[1],c):
                raise ValueError("The context map must fit the fused target observations")
        logger.info("ROM-Spec v4 DSpark POD loaded: head=%s, fused context=%s",r,c)

    def project_target_hidden(self,target_hidden):
        fused=super().project_target_hidden(target_hidden)
        if self.fused_context_basis is None:
            return fused
        centered=fused-self.fused_context_mean
        return ((centered@self.fused_context_basis)@self.fused_context_basis.T)+self.fused_context_mean

    def base_logits(self,hidden):
        if self.compact:
            return self.student_head(hidden)
        if self.draft_basis is None:
            head=self.lm_head.weight[:self.config.vocab_size] if self.draft_output is None else self.draft_output
            return hidden@head.T
        return F.linear((hidden-self.draft_mean)@self.draft_basis,self.draft_output,self.draft_bias)

    def default_proposal(self, hidden, anchors):
        size = len(self.markov_head.ids) if self.markov_head.ids is not None else self.config.vocab_size
        base_logits = self.base_logits(hidden).view(-1, self.block_size, size)
        return self.markov_head(base_logits, anchors)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        loaded_markov=set()
        loaded_student=set()
        params=dict(self.named_parameters())

        def backbone_weights():
            for name, weight in weights:
                if self.compact and name=="student_ids":
                    if weight.shape!=self.markov_head.ids.shape or weight.unique().numel()!=weight.numel():
                        raise ValueError("Invalid compact DSpark vocabulary")
                    self.markov_head.ids.copy_(weight)
                    loaded_student.add(name)
                elif self.compact and name.startswith("student_"):
                    if name not in params or weight.shape!=params[name].shape:
                        raise ValueError(f"Unknown compact DSpark tensor {name}")
                    default_weight_loader(params[name],weight)
                    loaded_student.add(name)
                elif name.startswith("markov_head."):
                    if name not in params or weight.shape != params[name].shape:
                        raise ValueError(f"Unexpected official DSpark Markov tensor {name}.")
                    default_weight_loader(params[name], weight)
                    loaded_markov.add(name)
                elif not name.startswith(
                    ("confidence_head.", "embed_tokens.", "lm_head.", "rotary_emb.")
                ):
                    yield name, weight

        super().load_weights(backbone_weights())
        required = {name for name in params if name.startswith("markov_head.")}
        if loaded_markov!=required:
            raise ValueError(f"Missing DSpark Markov tensors {sorted(required-loaded_markov)}.")
        if self.compact and loaded_student!={name for name in params if name.startswith("student_")}|{"student_ids"}:
            raise ValueError("The compact model is missing trained input, vocabulary or output tensors")

    def project_student_input(self,ids,embedding):
        if not self.compact or embedding.shape[-1]==self.config.hidden_size:
            return embedding
        x=self.student_input(embedding)
        mask=torch.arange(len(ids),device=ids.device).remainder(self.block_size).ne(0)
        return torch.where(mask[:,None],self.student_mask.to(x),x)

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        if self.compact and input_embeds is not None:
            input_embeds=self.project_student_input(input_ids,input_embeds)
        output=super().forward(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        # Draft warmup before attaching the head only needs the backbone; decode graph
        # capture happens after the shared head is attached by the worker.
        if self.lm_head is None and not self.student_ready:
            return output
        hidden=output.hidden_states
        anchors = input_ids.view(-1, self.block_size)[:, 0]
        indexed = self.indexed_ids is not None and len(anchors) <= 4
        if indexed:
            logits=self.indexed_projection(hidden,self.lm_head.weight,self.indexed_ids)
            base_logits=logits.view(-1,self.block_size,len(self.indexed_ids))
            proposal=self.markov_head(base_logits,anchors,ids=self.indexed_ids,weights=self.indexed_markov_weights)
        else:
            proposal = self.default_proposal(hidden, anchors)
        output.customized_info = {DRAFT_TOKENS_KEY: [proposal]}
        if indexed and self.retain_indexed_logits:
            output.customized_info[INDEXED_LOGITS_KEY] = [base_logits]
        return output


EntryClass = Qwen3DSparkModel

"""Expose the verified-state Phase III checkpoint to the same offline free-rollout scorer."""
from types import SimpleNamespace
import torch.nn as nn
import torch.nn.functional as F

from phase3.context_model import load_context_rom


class Legacy(nn.Module):
    def __init__(self, original, path, device="cuda"):
        super().__init__()
        self.old=load_context_rom(original,path,device=device)
        b=self.old.base
        self.register_buffer("embed",b.embedding_lookup,persistent=False)
        w,c,s=b.prepare_head(b.shortlist_ids(size=8192))
        self.register_buffer("head_weight",w,persistent=False)
        self.register_buffer("head_bias",c,persistent=False)
        self.register_buffer("shortlist",s,persistent=False)
        self.arch=SimpleNamespace(rank=b.rank,history=max(self.old.history,1))
        self.use_cache=self.old.conditioned
        self.predicted_cache=False

    def logits(self,z):
        return F.linear(z,self.head_weight,self.head_bias)

    def encode_history(self,z,middle,token,position):
        return self.old.encode_context(z,middle,token,position>=0)

    def step(self,z,token,position,committed=None,branch=None):
        b,n,r=z.shape
        state=z.flatten(0,1)
        c=committed[:,None].expand(b,n,-1).flatten(0,1) if self.use_cache else state
        out,_=self.old._advance(state,c,token.flatten())
        return out.reshape(b,n,r),None

    def advance(self,z,token,position,committed=None,branch=None):
        x,_=self.step(z[:,None],token[:,None],position[:,None],committed)
        return x[:,0],None

"""Attention-weighted response of recent local POD transitions."""
import torch
from torch import nn
from torch.nn import functional as F

class AttentiveMap(nn.Module):
    def __init__(self,r,e):
        super().__init__()
        self.r=r
        self.key=nn.Linear(r+e,96,bias=False)
        self.query=nn.Linear(r+e,96,bias=False)
        self.same=nn.Parameter(torch.tensor([2.,3.,4.]))
        self.up=nn.Linear(4*r+e,768)
        self.down=nn.Linear(384,r)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def encode_keys(self,unit_z,emb):
        return self.key(torch.cat((unit_z*self.r**.5,emb),-1)).unflatten(-1,(3,32))

    def forward(self,z,e,token,keys,ids,values):
        q=self.query(torch.cat((z,e),-1)).unflatten(-1,(3,32))
        similarity=torch.einsum("bhd,bshd->bhs",q,keys)*(32**-.5)
        similarity=similarity+(ids[:,None,:]==token[:,None,None])*self.same[None,:,None]
        weights=similarity.masked_fill(ids[:,None,:]<0,-1e4).softmax(-1)
        ctx=torch.bmm(weights,values).flatten(1)
        gate,v=self.up(torch.cat((z,e,ctx),-1)).chunk(2,-1)
        return self.down(F.silu(gate)*v)

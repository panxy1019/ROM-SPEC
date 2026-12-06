"""Distill block-parallel and recursive low-dimensional drafters on the same target observations."""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from phase4.attention_rom import rope


@dataclass(frozen=True)
class Student:
    family: str
    rank: int
    layers: int
    heads: int
    kv_heads: int
    context_dim: int = 1280
    steps: int = 7
    markov_rank: int = 256
    ffn: int = 0
    eagle_shifted: bool = False

    def __post_init__(self):
        if (self.family not in {"dspark","eagle"} or self.rank%self.heads
            or self.heads%self.kv_heads or (self.rank//self.heads)%2 or self.steps < 1
            or (self.eagle_shifted and (self.family!="eagle" or self.layers!=1))):
            raise ValueError("Incompatible proposal structure or grouped-query geometry")


class Block(nn.Module):
    def __init__(self,config):
        super().__init__()
        rank=config.rank
        self.heads=config.heads
        self.kv_heads=config.kv_heads
        self.dim=rank//config.heads
        incoming=2*rank if config.eagle_shifted else rank
        self.q=nn.Linear(incoming,rank,bias=False)
        self.k=nn.Linear(incoming,self.kv_heads*self.dim,bias=False)
        self.v=nn.Linear(incoming,self.kv_heads*self.dim,bias=False)
        self.o=nn.Linear(rank,rank,bias=False)
        self.q_norm=nn.RMSNorm(self.dim,eps=1e-6)
        self.k_norm=nn.RMSNorm(self.dim,eps=1e-6)
        self.input_norm=nn.RMSNorm(rank,eps=1e-6)
        self.ffn_norm=nn.RMSNorm(rank,eps=1e-6)
        self.token_norm=nn.RMSNorm(rank,eps=1e-6) if config.eagle_shifted else None
        size=config.ffn or 3*rank
        self.gate=nn.Linear(rank,size,bias=False)
        self.up=nn.Linear(rank,size,bias=False)
        self.down=nn.Linear(size,rank,bias=False)

    def keys(self,context,positions,frequency):
        b,n,_=context.shape
        k=self.k_norm(self.k(context).view(b,n,self.kv_heads,self.dim))
        k=rope(k,positions,frequency)
        v=self.v(context).view(b,n,self.kv_heads,self.dim)
        return k.transpose(1,2),v.transpose(1,2)

    def inputs(self,state,token):
        state=self.input_norm(state)
        if self.token_norm is None:
            return state
        return torch.cat((self.token_norm(token),state),dim=-1)

    def forward(self,state,positions,context,visible,frequency,previous=None,previous_mask=None,*,embedding=None):
        x=self.inputs(state,embedding)
        batch,steps,width=state.shape
        q=self.q_norm(self.q(x).view(batch,steps,self.heads,self.dim))
        q=rope(q,positions,frequency).transpose(1,2)
        k,v=self.keys(x,positions,frequency)
        past_k,past_v=(None,None) if previous is None else previous
        if previous is not None:
            k=torch.cat((past_k,k),dim=-2)
            v=torch.cat((past_v,v),dim=-2)
        draft=(k,v)
        all_k=torch.cat((context[0],k),dim=-2)
        all_v=torch.cat((context[1],v),dim=-2)
        # All simultaneous block entries only see the known anchor embedding or masks.
        # In a recursive step the draft columns are its already computed ancestors and itself.
        if previous_mask is None:
            tail=torch.ones((batch,1,steps,k.shape[-2]),device=q.device,dtype=torch.bool)
        else:
            tail=F.pad(previous_mask,(0,steps),value=True)[:,None,None,:].expand(-1,1,steps,-1)
        mask=torch.cat((visible[:,None,None,:].expand(-1,1,steps,-1),tail),dim=-1)
        value=F.scaled_dot_product_attention(q,all_k,all_v,attn_mask=mask,enable_gqa=True)
        pre=state+self.o(value.transpose(1,2).reshape(batch,steps,width))
        normalized=self.ffn_norm(pre)
        return pre+self.down(F.silu(self.gate(normalized))*self.up(normalized)),draft


class Compact(nn.Module):
    def __init__(self, config, vocabulary, token_source, markov_embeddings=None):
        super().__init__()
        self.config=config
        vocab=len(vocabulary)
        self.register_buffer("token_source",token_source,persistent=False)
        self.register_buffer("ids",vocabulary,persistent=True)
        self.input=nn.Linear(token_source.shape[-1],config.rank,bias=False)
        self.context=nn.Linear(config.context_dim,config.rank,bias=True)
        self.context_norm=nn.Identity() if config.eagle_shifted else nn.RMSNorm(config.rank,eps=1e-6)
        self.head=nn.Linear(config.rank,vocab+1,bias=True)
        self.final_norm=nn.RMSNorm(config.rank,eps=1e-6)
        self.blocks=nn.ModuleList(Block(config) for _ in range(config.layers))
        freq=1e6**(-torch.arange(0,config.rank//config.heads,2,dtype=torch.float32)/(config.rank//config.heads))
        self.register_buffer("frequency",freq,persistent=False)
        if config.family=="dspark":
            if markov_embeddings is None or markov_embeddings.shape[1]!=config.markov_rank:
                raise ValueError("Block rollout needs the pinned previous-token Markov feature space")
            self.register_buffer("markov_embeddings",markov_embeddings,persistent=True)
            self.markov=nn.Linear(config.markov_rank,vocab+1,bias=False)
            self.confidence=nn.Linear(config.rank+config.markov_rank,1)
            self.mask=nn.Parameter(torch.zeros(config.rank))
        else:
            self.root=nn.Linear(config.rank,config.rank,bias=False)

    def embed(self,tokens):
        return self.input(F.embedding(tokens,self.token_source).to(self.input.weight))

    def fuse(self,known):
        return self.context_norm(self.context(known.to(self.context.weight)))

    def known(self,known,positions,history_tokens=None):
        features=self.fuse(known)
        if self.config.eagle_shifted:
            if history_tokens is None:
                raise ValueError("Shifted EAGLE cache creation needs the next actually seen token")
            token=self.embed(history_tokens)
            caches=[block.keys(block.inputs(features,token),positions,self.frequency) for block in self.blocks]
        else:
            caches=[block.keys(features,positions,self.frequency) for block in self.blocks]
        return features,caches

    def parallel(self,initial,positions,cache,visible):
        state=self.embed(initial)[:,None,:]
        masked=self.mask.to(state).view(1,1,-1).expand(len(initial),self.config.steps-1,-1)
        state=torch.cat((state,masked),dim=1)
        for block,known in zip(self.blocks,cache,strict=True):
            state,_=block(state,positions,known,visible,self.frequency)
        return self.final_norm(state)

    def step(self,latent,token,positions,cache,visible,prior):
        embed=self.embed(token)
        state=latent if self.config.eagle_shifted else latent+embed
        updated=[]
        for layer, known, previous in zip(self.blocks,cache,prior,strict=True):
            state,records=layer(state[:,None],positions[:,None],known,visible,self.frequency,previous,
                                embedding=embed[:,None])
            updated.append(records)
            state=state[:,0]
        return state,updated

    def forced(self,known,positions,anchor,previous,history_tokens=None,*,include_latent=False):
        features,cache=self.known(known,positions,history_tokens)
        visible=(positions>=0)&(positions<(anchor[:,None]-int(self.config.eagle_shifted)))
        if self.config.family=="dspark":
            block_pos=anchor[:,None]+torch.arange(self.config.steps,device=anchor.device)
            states=self.parallel(previous[:,0],block_pos,cache,visible)
            markov=F.embedding(previous,self.markov_embeddings).to(states)
            logits=self.head(states)+self.markov(markov)
            confidence=self.confidence(torch.cat((states,markov),dim=-1)).squeeze(-1)
            if include_latent:
                return logits,confidence,states
            return logits,confidence
        state=self.root(features[:,-1])
        ancestry=[None]*len(self.blocks)
        future=[]
        for i in range(self.config.steps):
            state,ancestry=self.step(state,previous[:,i],anchor+i-1,cache,visible,ancestry)
            future.append(state)
        state=self.final_norm(torch.stack(future,1))
        result=self.head(state),None
        return (*result,state) if include_latent else result

    def propose(self,known,positions,anchor,first,history_tokens=None):
        features,cache=self.known(known,positions,history_tokens)
        visible=(positions>=0)&(positions<(anchor[:,None]-int(self.config.eagle_shifted)))
        previous=first
        results=[]
        if self.config.family=="dspark":
            block_pos=anchor[:,None]+torch.arange(self.config.steps,device=anchor.device)
            base=self.head(self.parallel(first,block_pos,cache,visible))
            for i in range(self.config.steps):
                correction=self.markov(F.embedding(previous,self.markov_embeddings).to(base))
                previous=self.ids[(base[:,i,:-1]+correction[:,:-1]).argmax(-1)]
                results.append(previous)
        else:
            state=self.root(features[:,-1])
            ancestry=[None]*len(self.blocks)
            for i in range(self.config.steps):
                state,ancestry=self.step(state,previous,anchor+i-1,cache,visible,ancestry)
                previous=self.ids[self.head(self.final_norm(state))[:,:-1].argmax(-1)]
                results.append(previous)
        return torch.stack(results,1)

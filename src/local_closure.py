"""Online local residual closure in POD space using only consumed target states."""
import torch
from torch.nn import functional as F

class LocalClosure:
    def __init__(self, rom, ids, mask, hidden, middle, capacity=320):
        self.rom=rom
        self.base=rom._advance
        self.kernel=getattr(rom,"_context_kernel",None)
        self.capacity=48 if self.kernel is not None else capacity
        capacity=self.capacity
        z=rom.encode(hidden,middle)
        b,_,r=z.shape
        self.keys=z.new_zeros(b,capacity,r)
        self.values=z.new_zeros(b,capacity,r)
        self.bank_keys=z.new_zeros(b,capacity,3,32) if self.kernel is not None else None
        self.tokens=ids.new_full((b,capacity),-1)
        self.pointer=[0]*b
        self.last=z[:, -1].clone()
        for i in range(b):
            active=mask[i].nonzero(as_tuple=True)[0]
            seq=z[i,active]
            self.last[i]=seq[-1]
            self.add(i,seq[:-1],ids[i,active][1:],seq[1:])

    def add(self,row,prev,tokens,values):
        if not len(tokens): return
        used=min(len(tokens),self.capacity)
        ix=(torch.arange(used,device=tokens.device)+self.pointer[row])%self.capacity
        self.tokens[row,ix]=tokens[-used:]
        self.keys[row,ix]=F.normalize(prev[-used:].float(),dim=-1).to(self.keys)
        self.values[row,ix]=values[-used:]
        if self.kernel is not None:
            self.bank_keys[row,ix]=self.kernel.encode_keys(self.keys[row,ix],self.rom.embedding_lookup[tokens[-used:]])
        self.pointer[row]=(self.pointer[row]+used)%self.capacity

    def advance(self,z,ema,token):
        forecast,avg=self.base(z,ema,token)
        if self.kernel is not None:
            delta=self.kernel(z,self.rom.embedding_lookup[token],token,self.bank_keys,self.tokens,self.values)
            return forecast+delta,forecast+delta
        sim=torch.bmm(self.keys,F.normalize(z.float(),dim=-1).to(z).unsqueeze(-1)).squeeze(-1)
        sim=sim.masked_fill(self.tokens!=token[:,None],-2.)
        score,index=sim.max(-1)
        near=self.values.gather(1,index[:,None,None].expand(-1,1,z.shape[-1])).squeeze(1)
        weight=((score.float()-0.25)/0.45).clamp(0,1).to(z)[:,None]
        forecast=torch.lerp(forecast,near,weight)
        if self.rom.config["dynamics"]!="ema":
            avg=forecast
        return forecast,avg

    def update(self,tokens,hidden,middle,paths):
        for row,path in enumerate(paths):
            if not path: continue
            ix=tokens.new_tensor(path)
            new=self.rom.encode(hidden[row,ix],middle[row,ix] if middle is not None else None)
            prev=torch.cat((self.last[row,None],new[:-1]),0)
            self.add(row,prev,tokens[row,ix],new)
            self.last[row]=new[-1]

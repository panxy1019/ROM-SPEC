"""Initialize a small parallel drafter by projecting the frozen teacher operators."""

from math import sqrt

import torch


@torch.no_grad()
def initialize(model, file, calibration):
    """Use complete GQA groups so the official pairwise rotary geometry is preserved."""
    arch=model.config
    if (arch.family=="eagle" and not arch.eagle_shifted) or arch.rank//arch.heads!=128 or arch.heads//arch.kv_heads!=4:
        raise ValueError("Operator projection requires the official 128-channel GQA groups")
    device=model.input.weight.device
    decoder=calibration["basis"][:,:arch.rank].float().to(device)
    scale=sqrt(arch.rank/decoder.shape[0])

    def weight(name):
        return file.get_tensor(name+".weight").to(device=device,dtype=torch.float32)

    def copy(layer,value):
        layer.weight.copy_(value)

    copy(model.input,scale*decoder.T)
    model.head.weight[:-1].div_(scale)
    if arch.family=="dspark":
        model.mask.copy_(model.input(file.get_tensor("embed_tokens.weight")[151669:151670].to(model.input.weight))[0])
    else:
        model.root.weight.copy_(torch.eye(arch.rank,device=device))
    # Map the 5 already centered per-layer feature blocks into the teacher's output coordinates.
    # This is a linear initializer, followed by a learned low-dimensional RMS normalization.
    fit=calibration["context_maps"]
    full=weight("fc")
    transformed=[]
    offset=full.new_zeros(decoder.shape[0])
    for matrix,entry in zip(full.split(decoder.shape[0],dim=1),fit,strict=True):
        if "response" in entry:
            response = entry["response"][arch.family].to(device).T
            transformed.append(scale * decoder.T @ response)
        else:
            transformed.append(scale*decoder.T@matrix@entry["basis"].to(device))
        offset+=matrix@entry["mean"].to(device)
    copy(model.context,torch.cat(transformed,dim=1))
    model.context.bias.copy_(scale*(decoder.T@offset))
    del full

    for i,block in enumerate(model.blocks):
        name=f"layers.{i}."
        attn=name+"self_attn."
        wq=weight(attn+"q_proj")
        wk=weight(attn+"k_proj")
        wv=weight(attn+"v_proj")
        wo=weight(attn+"o_proj")
        def reduce_input(original):
            blocks=original.split(decoder.shape[0],dim=1)
            return torch.cat([block@decoder for block in blocks],dim=1)

        projected_q=reduce_input(wq)
        projected_o=decoder.T@wo
        total_groups=wk.shape[0]//128
        priorities=projected_q.square().view(total_groups,-1).mean(1)*projected_o.T.square().reshape(total_groups,-1).mean(1)
        groups=priorities.topk(arch.kv_heads).indices.sort().values
        survivor_q=(groups[:,None]*512+torch.arange(512,device=device)).flatten()
        survivor_k=(groups[:,None]*128+torch.arange(128,device=device)).flatten()
        copy(block.q,projected_q.index_select(0,survivor_q)/scale)
        copy(block.k,reduce_input(wk.index_select(0,survivor_k))/scale)
        copy(block.v,reduce_input(wv.index_select(0,survivor_k))/scale)
        copy(block.o,projected_o.index_select(1,survivor_q)*scale)
        copy(block.q_norm,weight(attn+"q_norm"))
        copy(block.k_norm,weight(attn+"k_norm"))

        gate=weight(name+"mlp.gate_proj")@decoder
        up=weight(name+"mlp.up_proj")@decoder
        down=decoder.T@weight(name+"mlp.down_proj")
        energy=gate.square().mean(1)*up.square().mean(1)*down.square().mean(0)
        kept=energy.topk(block.gate.out_features).indices.sort().values
        copy(block.gate,gate.index_select(0,kept)/scale)
        copy(block.up,up.index_select(0,kept)/scale)
        copy(block.down,down.index_select(1,kept)*scale)

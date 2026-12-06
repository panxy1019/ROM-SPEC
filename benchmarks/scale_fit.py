"""Supervise a compressed state propagator on mixed raw-completion and chat inputs."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from src.rom import ROMSpec
from benchmarks.paired_rom import file_digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=5200)
    p.add_argument("--tag", choices=("qwen", "llama", "q14"), default="qwen")
    p.add_argument("--out")
    p.add_argument("--initial-rom")
    p.add_argument("--bank-prefix")
    p.add_argument("--chunks", type=int, default=4)
    p.add_argument("--parent-rom", help="Compatible base ROM for shards without enriched coordinates")
    p.add_argument("--parent-prefix", help="Shard prefix for the parent ROM")
    p.add_argument("--total-chunks", type=int, default=4)
    p.add_argument("--teacher-bank", action="append", type=Path, default=[],
                   help="Add a train-only greedy teacher bank in the same latent coordinates")
    p.add_argument("--train-precision", choices=("highest","high"), default="highest")
    p.add_argument("--residual-width", type=int, help="Add a zero-initialized SwiGLU closure to a ridge archive.")
    p.add_argument("--experts", type=int, help="Initialize this many independently gated experts from a SwiGLU ROM")


    p.add_argument("--objective", choices=("latent-ce", "top2-prefix"), default="latent-ce")
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--on-policy-fraction", type=float, default=0.0)
    p.add_argument("--new-bank-fraction", type=float, default=0.0,
                   help="Reserve this part of the batch for aligned windows in the additional teacher bank")
    p.add_argument("--closure-lr", type=float)
    p.add_argument("--embedding-lr", type=float, default=0.012)
    p.add_argument("--projected-kl", type=float, default=0.0,
                   help="Match the frozen projected-head distribution from exact retained states")

    a=p.parse_args()
    if a.horizon < 1 or not 0 <= a.on_policy_fraction <= 1:
        p.error("Training horizon and on-policy fraction are outside the supported range.")
    if not 0 <= a.new_bank_fraction <= a.on_policy_fraction or (a.new_bank_fraction and not a.teacher_bank):
        p.error("A new-bank allocation needs a matching teacher bank and must fit within the on-policy allocation.")
    if (a.on_policy_fraction or a.teacher_bank) and a.parent_rom:
        p.error("Run on-policy and partial-coordinate pilots as separate comparisons.")
    if a.projected_kl < 0 or (a.projected_kl and a.parent_rom):
        p.error("Projected-head distillation needs exact retained coordinates.")
    if bool(a.parent_rom) != bool(a.parent_prefix):
        p.error("A mixed-rank fit needs both the parent ROM and shard prefix.")
    if a.parent_rom and not 0 < a.chunks < a.total_chunks:
        p.error("The mixed-rank fit needs disjoint exact and parent-only shards.")
    torch.set_float32_matmul_precision(a.train_precision)
    output = a.out or f"artifacts/{a.tag}-scaled.pt"
    torch.manual_seed(4511)
    source = a.initial_rom or f"artifacts/{a.tag}-distill.pt"
    prefix = a.bank_prefix or f"artifacts/{a.tag}-extra"
    rom = ROMSpec.load(source, device="cuda", dtype=torch.float32)
    if a.residual_width is not None:
        if rom.residual is not None or a.residual_width <= 0:
            raise ValueError("Residual width can initialize only a ridge archive")
        config = {**rom.config, "dynamics": "swiglu", "network_hidden": a.residual_width}
        torch.manual_seed(4511)
        rom = ROMSpec(config, {name: getattr(rom, name) for name in rom._buffers_for_archive}).cuda()
    if a.experts is not None:
        if a.experts < 2 or rom.config["dynamics"] != "swiglu" or a.residual_width is not None:
            raise ValueError("Mixture fine-tuning needs at least two experts and an existing SwiGLU ROM")
        config = {**rom.config, "dynamics": "moe", "expert_count": a.experts}
        mixture = ROMSpec(config, {name: getattr(rom, name) for name in rom._buffers_for_archive}).cuda()
        for expert in mixture.residual.experts:
            expert.load_state_dict(rom.residual.state_dict())
        rom = mixture
    if rom.residual is None:
        raise ValueError("Fine-tuning needs a trainable residual closure")
    previous = torch.load(f"artifacts/{a.tag}-states.pt", map_location="cpu", weights_only=True)
    fit = previous["split"].eq(0)
    positions = fit.nonzero(as_tuple=True)[0]
    zs = [torch.cat([
        rom.encode(previous["final"][index].cuda(),
                   previous["middle"][index].cuda() if rom.requires_middle else None).half()
        for index in positions.split(256)
    ])]
    ts=[previous["token"][fit].cuda()];ls=[previous["greedy"][fit].cuda()];ss=[previous["seq"][fit].cuda()]
    for path in (Path(f"{prefix}-{chunk}.pt") for chunk in range(a.chunks)):
        bank=torch.load(path,map_location="cpu",weights_only=True)
        if bank["z"].shape[1] != rom.rank:
            raise ValueError(f"{path} stores the wrong latent rank")
        zs.append(bank["z"].cuda());ts.append(bank["token"].cuda());ls.append(bank["greedy"].cuda())
        ss.append(bank["seq"].cuda()+10000)
    added_banks = []
    teacher_start = sum(len(rows) for rows in zs)
    if a.teacher_bank:
        source_digest = file_digest(source)
        next_id = max(int(ids.max()) for ids in ss) + 1
        for path in a.teacher_bank:
            manifest = json.loads(path.with_suffix(".json").read_text())
            if manifest["rom_sha256"] != source_digest or manifest["bank_sha256"] != file_digest(path):
                raise ValueError(f"Teacher bank {path} does not match the frozen initial ROM or its own digest")
            bank = torch.load(path, map_location="cpu", weights_only=True)
            if bank["z"].shape[1] != rom.rank or len(bank["z"]) != manifest["rows"]:
                raise ValueError(f"Teacher bank {path} has different dimensions from its manifest")
            zs.append(bank["z"].cuda())
            ts.append(bank["token"].cuda())
            ls.append(bank["greedy"].cuda())
            ss.append(bank["seq"].cuda() + next_id)
            next_id += 1 + int(bank["seq"].max())
            added_banks.append({"path": str(path), "sha256": manifest["bank_sha256"], "rows": len(bank["z"])})
    exact_rows = sum(len(rows) for rows in zs)
    parent_rank = None
    if a.parent_rom:
        parent = ROMSpec.load(a.parent_rom, device="cuda", dtype=torch.float32)
        parent_rank = parent.rank
        if (
            rom.config.get("target_model") != parent.config.get("target_model")
            or not 0 < parent_rank < rom.rank
            or not torch.equal(rom.basis[:, :parent_rank], parent.basis)
            or not torch.equal(rom.center, parent.center)
            or not torch.equal(rom.feature_scale, parent.feature_scale)
            or not torch.equal(rom.latent_scale[:parent_rank], parent.latent_scale)
        ):
            raise ValueError("The parent shards use incompatible latent coordinates")
        del parent
        for chunk in range(a.chunks, a.total_chunks):
            path = Path(f"{a.parent_prefix}-{chunk}.pt")
            bank = torch.load(path, map_location="cpu", weights_only=True)
            if bank["z"].shape[-1] != parent_rank:
                raise ValueError(f"{path} must contain {parent_rank}-dimensional states")
            zs.append(F.pad(bank["z"].cuda(), (0, rom.rank - parent_rank)))
            ts.append(bank["token"].cuda())
            ls.append(bank["greedy"].cuda())
            ss.append(bank["seq"].cuda() + 10000)
    z=torch.cat(zs);token=torch.cat(ts);label=torch.cat(ls);seq=torch.cat(ss)
    del zs,ts,ls,ss,previous
    freq=2*label.bincount(minlength=len(rom.head_bias))+token.bincount(minlength=len(rom.head_bias))
    short=freq.argsort(descending=True,stable=True)[:8192]
    inv=torch.full((len(freq),),-100,device="cuda",dtype=torch.long)
    inv[short]=torch.arange(len(short),device="cuda")
    weight=rom.head_weight[short];bias=rom.head_bias[short]
    rom.config["shortlist_ids"]=short.cpu().tolist()
    rom.config["shortlist_source"]="Mixed training-bank target and input marginal counts"
    emb=nn.Embedding.from_pretrained(rom.embedding_lookup,freeze=False,sparse=True)
    opt_emb = torch.optim.SparseAdam(emb.parameters(), lr=a.embedding_lr)
    learning_rate = a.closure_lr or (.0005 if a.objective == "top2-prefix" else .0008)
    opt = torch.optim.AdamW(rom.residual.parameters(), lr=learning_rate)
    valid = (seq[:-a.horizon] == seq[a.horizon:]).nonzero().flatten()
    enriched = valid[valid + a.horizon < exact_rows] if parent_rank is not None else None
    if a.on_policy_fraction:
        aligned = token[1:].eq(label[:-1]).unfold(0, a.horizon, 1).all(1)
        on_policy = valid[aligned[valid]]
        favored, count = on_policy, round(224 * a.on_policy_fraction)
    elif enriched is not None:
        favored, count = enriched, 112
    else:
        favored, count = None, 0
    clean = round(224 * a.new_bank_fraction)
    clean_anchors = on_policy[on_policy >= teacher_start] if clean else None
    if clean and not len(clean_anchors):
        raise ValueError("The additional teacher bank contains no aligned training windows")
    if not len(valid) or (count and not len(favored)):
        raise ValueError("The training bank has no windows for the chosen rollout protocol")
    for n in range(a.steps):
        idx = valid[torch.randint(len(valid), (224 - count,), device="cuda")]
        if count > clean:
            idx = torch.cat((idx, favored[torch.randint(len(favored), (count - clean,), device="cuda")]))
        if clean:
            idx = torch.cat((idx, clean_anchors[torch.randint(len(clean_anchors), (clean,), device="cuda")]))
        h=z[idx].float()
        loss=0.
        survival=None
        for j in range(1, a.horizon + 1):
            h=rom.predict(h,emb(token[idx+j]),h)
            y=inv[label[idx+j]]
            logits=F.linear(h,weight,bias)
            ce=F.cross_entropy(logits,y,ignore_index=-100,reduction="sum")/(y!=-100).sum().clamp_min(1)
            reference = z[idx+j].float()
            if parent_rank is None:
                latent_error = F.mse_loss(h, reference)
            else:
                squared_error = (h - reference).square()
                observed = (idx + j < exact_rows).unsqueeze(1)
                low = squared_error[:, :parent_rank].sum(1)
                high = (squared_error[:, parent_rank:] * observed).sum(1)
                dimensions = parent_rank + observed.flatten() * (rom.rank - parent_rank)
                latent_error = ((low + high) / dimensions).mean()
            step_loss = ce + .15 * latent_error
            if a.projected_kl:
                temperature = 2.0
                with torch.no_grad():
                    teacher = F.linear(reference, weight, bias).div(temperature).softmax(dim=-1)
                student = logits.div(temperature).log_softmax(dim=-1)
                projected_kl = F.kl_div(student, teacher, reduction="batchmean") * temperature ** 2
                step_loss = step_loss + a.projected_kl * projected_kl
            loss += step_loss / j ** .5
            if a.objective == "top2-prefix":
                known = y.ne(-100)
                reference_id = y.clamp_min(0)[:, None]
                positive = logits.gather(1, reference_id).flatten()
                other = logits.scatter(1, reference_id, -torch.inf).topk(2, dim=1).values
                p1 = torch.sigmoid((positive - other[:, 0]) / 1.25)
                p2 = torch.sigmoid((positive - other[:, 1]) / 1.25)
                eligibility = (0.35 * p1 + 0.65 * p2) * known
                survival = eligibility if survival is None else survival * eligibility
                loss -= 0.9 * survival.mean()
        opt.zero_grad(set_to_none=True);opt_emb.zero_grad(set_to_none=True)
        loss.backward();torch.nn.utils.clip_grad_norm_(rom.residual.parameters(),2)
        opt.step();opt_emb.step()
        if n==int(.7*a.steps):
            for o in (opt,opt_emb):
                for group in o.param_groups:group["lr"]*=.35
        if n%400==0:print(n,float(loss.detach()),flush=True)
    rom.embedding_lookup.copy_(emb.weight.detach())
    rom.config.update(closure_fit_transitions=len(valid), closure_steps=a.steps, closure_fit_horizon=a.horizon,
                      scaled_rows=len(z),closure_objective=(
                          f"{a.horizon}-step CE and latent MSE plus smooth first/second-rank prefix survival"
                          if a.objective == "top2-prefix" else
                          f"{a.horizon}-step CE plus latent MSE with learned reduced input embeddings"))
    if a.on_policy_fraction:
        rom.config.update(on_policy_fraction=a.on_policy_fraction, on_policy_anchors=len(on_policy))
    if a.projected_kl:
        rom.config.update(projected_kl_weight=a.projected_kl, projected_kl_temperature=2.0)
    if added_banks:
        rom.config.update(additional_teacher_banks=added_banks, new_bank_fraction=a.new_bank_fraction)
    if parent_rank is not None:
        rom.config.update(
            parent_rom=a.parent_rom, parent_rank=parent_rank, exact_enriched_rows=exact_rows,
            parent_only_rows=len(z)-exact_rows, train_precision=a.train_precision,
        )
    rom.save(output)
    print("saved",output,len(valid),flush=True)
if __name__=="__main__":main()

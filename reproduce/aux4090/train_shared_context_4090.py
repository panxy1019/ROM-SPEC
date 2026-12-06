"""Match calibration budgets for POD and response-initialized shared context encoders."""

import argparse
import json
import sys
from time import perf_counter

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F

from aux_target_bank import LAYERS, ROOT, digest
from context_fusion_4090 import Projection, evaluate, prefix_report
from context_subspace import fit_shared_context
from long_context_4090 import BANK as DEV_LONG, RECEIPT as DEV_RECEIPT
from stage_public_teachers import PIN


FAMILIES = ("dspark", "eagle")
TEACHERS = {"dspark": "dspark_qwen3_8b_block7", "eagle": "eagle3_qwen3_8b_ttt7"}
WIDTH = 4096
RANK = 512
OUTPUT = ROOT / "shared_context_fit_4090"


def verify_bank(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed exact target observations in {path}")
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def read_sources():
    short = json.loads((ROOT / "target_bank_receipt.json").read_text())
    long = json.loads(DEV_RECEIPT.read_text())
    paths = {
        "train_short": (ROOT/"target_bank_train.pt", short["files"]["train"]["sha256"]),
        "dev_short": (ROOT/"target_bank_development.pt", short["files"]["development"]["sha256"]),
        "dev_long": (DEV_LONG, long["bank_sha256"]),
    }
    target_manifest = digest(ROOT/"qwen_public_receipt.json")
    for split in ("train", "confirm"):
        stem = "context_" + split + "_long"
        receipt = json.loads((ROOT / f"{stem}_receipt.json").read_text())
        if (tuple(receipt.get("layers", LAYERS)) != LAYERS or
                receipt["target_manifest_sha256"] != target_manifest):
            raise ValueError("The target manifest or feature geometry changed")
        paths[stem.removeprefix("context_")] = (ROOT/f"{stem}.pt", receipt["bank_sha256"])
    archives = {key: verify_bank(*files) for key, files in paths.items()}
    for cohort, rows in archives.items():
        column = "history" if cohort.endswith("short") else "hidden"
        for row in rows:
            expected = len(row["initial"]) + len(row["generated"]) - 1
            if row[column].shape != (expected, len(LAYERS), WIDTH):
                raise ValueError(f"Unexpected verified target feature geometry in {row['id']}")
    ids = [row["id"] for rows in archives.values() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Auxiliary calibration and held-out sources must remain independent")
    return archives, paths


def samples(archives, split, short_budget=48, late_budget=80):
    features, tail = [], []
    for suffix, key in (("short", "history"), ("long", "hidden")):
        for source in archives[f"{split}_{suffix}"]:
            history = source[key]
            frontier = len(source["initial"]) + 128
            first = torch.linspace(0, min(frontier,len(history))-1, min(short_budget,len(history))).long().unique()
            late_count = len(history) - frontier
            if suffix == "long" and late_count > 0:
                last = torch.linspace(frontier, len(history)-1, min(late_budget,late_count)).long().unique()
                positions = torch.cat((first,last))
            else:
                positions = first
            features.append(history[positions])
            tail.append(positions >= frontier)
    return torch.cat(features).cuda(), torch.cat(tail).cuda()


def official_weights():
    weights, bias, fingerprints = {}, {}, {}
    for family, model in TEACHERS.items():
        path = ROOT / model / "model.safetensors"
        fingerprints[family] = digest(path)
        if fingerprints[family] != PIN[model][1]:
            raise ValueError(f"Changed the immutable {family} teacher")
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            weights[family] = tensors.get_tensor("fc.weight").cuda()
            bias[family] = (tensors.get_tensor("fc.bias").cuda()
                            if "fc.bias" in tensors.keys() else None)
    return weights, bias, fingerprints


class SharedFusion(nn.Module):
    def __init__(self, maps, weights, biases):
        super().__init__()
        device = weights[FAMILIES[0]].device
        self.register_buffer("center", torch.stack([p["mean"] for p in maps]).to(device))
        self.encoder = nn.Parameter(torch.stack([p["basis"] for p in maps]).to(device).float())
        decoders = []
        for family in FAMILIES:
            rotation = []
            for p, w in zip(maps, weights[family].split(WIDTH,dim=1), strict=True):
                response = p.get("response")
                if response is not None:
                    rotation.append(response[family].to(device))
                else:
                    rotation.append(p["basis"].to(device).T @ w.float().T)
            decoders.append(torch.stack(rotation))
        self.decoder = nn.Parameter(torch.cat(decoders,dim=-1).float())
        origin = [F.linear(self.center.flatten(), weights[family].float(),
                           biases[family].float() if biases[family] is not None else None)
                  for family in FAMILIES]
        self.register_buffer("origin", torch.cat(origin))

    def forward(self, x):
        centered = (x.float()-self.center).transpose(0,1)
        compressed = torch.bmm(centered,self.encoder)
        contribution = torch.bmm(compressed,self.decoder)
        return contribution.float().sum(dim=0) + self.origin

    def deployment(self, teacher):
        at = FAMILIES.index(teacher)
        column = slice(at*WIDTH,(at+1)*WIDTH)
        axes = [(self.center[i], self.encoder[i].detach().contiguous(),
                 self.decoder[i,:,column].detach().contiguous().bfloat16())
                for i in range(len(LAYERS))]
        return Projection(axes,self.origin[column])


@torch.inference_mode()
def labels(x, weights, biases):
    return torch.cat([
        torch.cat([F.linear(b,weights[name],biases[name]) for name in FAMILIES],dim=-1)
        for b in x.flatten(1).split(256)
    ])


def criterion(actual, expected):
    native = expected.reshape(-1, len(FAMILIES), WIDTH).float()
    error = (actual.reshape_as(native).float() - native).square().mean(-1)
    scale = native.square().mean(-1).clamp_min(1e-4)
    return (error/scale).mean()


@torch.inference_mode()
def valid(model, x, y):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        loss = [(float(criterion(model(features),target)), len(target))
                for features,target in zip(x.split(256),y.split(256),strict=True)]
    return sum(value*n for value,n in loss)/len(x)


def fit(model, train, expected, late, dev, dev_expected, args, name):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,fused=True)
    strata = [torch.where(~late)[0],torch.where(late)[0]]
    if any(not len(x) for x in strata):
        raise ValueError("Need sampled true late and early source states")
    best_loss = valid(model,dev,dev_expected)
    best = {key: value.detach().cpu().clone() for key,value in model.state_dict().items()}
    curve = [dict(step=0,dev_relative_mse=best_loss)]
    best_step = 0
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1,args.steps+1):
        sizes = (args.batch-round(args.batch*.55),round(args.batch*.55))
        selected = torch.cat([pool[torch.randint(len(pool),(n,),device="cuda",generator=generator)]
                              for pool,n in zip(strata,sizes,strict=True)])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            objective = criterion(model(train[selected]),expected[selected])
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        if not step % 150 or step == args.steps:
            loss = valid(model,dev,dev_expected)
            curve.append(dict(step=step,dev_relative_mse=loss,elapsed_seconds=perf_counter()-start))
            if loss < best_loss:
                best_loss,best_step = loss,step
                best = {key: value.detach().cpu().clone() for key,value in model.state_dict().items()}
            print(name,step,loss,flush=True)
    model.load_state_dict(best)
    return dict(optimization_steps=args.steps,selected_step=best_step,curve=curve,
                parameters=sum(x.numel() for x in model.parameters()),elapsed_seconds=perf_counter()-start,
                peak_gpu_bytes=torch.cuda.max_memory_allocated())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps",type=int,default=1200)
    cli.add_argument("--batch",type=int,default=128)
    cli.add_argument("--lr",type=float,default=0.00015)
    cli.add_argument("--seed",type=int,default=201863)
    cli.add_argument("--output-stem",default=OUTPUT.name)
    args=cli.parse_args()
    if (args.steps < 1 or args.batch < 2 or args.lr <= 0
            or not args.output_stem.replace("_", "").isalnum()):
        cli.error("Use a fresh output stem, positive training budget and two nonempty sampling strata")
    output=ROOT/args.output_stem
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    data,paths = read_sources()
    output.mkdir(exist_ok=False)
    x,late = samples(data,"train")
    dev,_ = samples(data,"dev",short_budget=24,late_budget=32)
    weights,biases,fingerprints = official_weights()
    expected = labels(x,weights,biases)
    dev_expected = labels(dev,weights,biases)
    frozen = fit_shared_context(weights,x.unbind(1),(RANK,))
    models, curves = {}, {}
    for variant in ("pod512","joint512"):
        model = SharedFusion(frozen[variant],weights,biases).cuda()
        models[variant] = SharedFusion(frozen[variant],weights,biases).eval().requires_grad_(False)
        curves[variant] = fit(model,x,expected,late,dev,dev_expected,args,variant)
        path = output/f"{variant}.pt"
        torch.save(dict(weights=model.state_dict(),rank=RANK,layers=LAYERS,
                        selected_step=curves[variant]["selected_step"]),path)
        curves[variant]["checkpoint_sha256"] = digest(path)
        models[f"trained_{variant}"] = model.eval().requires_grad_(False)
    data_counts={name:len(rows) for name,rows in data.items()}
    exposure=dict(rows=len(x),late_rows=int(late.sum()),equal_batch=args.batch,seed=args.seed,
                  train_sources=data_counts)
    del x,dev,expected,dev_expected,weights,biases
    torch.cuda.empty_cache()
    with torch.inference_mode():
        sys.path.insert(0,str((ROOT/"DeepSpec-pinned").resolve(strict=True)))
        from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel
        from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model

        for family, cls in zip(FAMILIES,(Qwen3DSparkModel,Qwen3Eagle3Model),strict=True):
            teacher=cls.from_pretrained(ROOT/TEACHERS[family],local_files_only=True,
                dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
            alternatives={name:m.deployment(family) for name,m in models.items()}
            rows, errors=evaluate(teacher,family,alternatives,{"confirm_long": paths["confirm_long"][0]})
            names=("native",*alternatives)
            metrics=prefix_report(rows,names)
            proof=dict(
                family=family,hardware=torch.cuda.get_device_name(0), checkpoint_sha256=fingerprints[family],
                exact_source_archives={name:sha for name,(_,sha) in paths.items()},exposure=exposure,
                training=curves,metrics=metrics,raw=rows,reconstruction=errors,
                scope="Site-local matched calibration of shared context maps. Both full official draft "
                      "backbones and their verification-directed proposal heads remain unchanged. "
                      "Acceptance is measured on distinct native target prefixes generated on this GPU.",
            )
            (output/f"{family}.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")
            for key in ("confirm_long","late_128","late_512"):
                value=metrics.get(key)
                if value: print(family,key,{a:round(m["A"],4) for a,m in value["arms"].items()},flush=True)
            del teacher,alternatives
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

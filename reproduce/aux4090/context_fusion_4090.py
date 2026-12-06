"""Isolate context projection loss without changing either official draft backbone."""

import argparse
from collections import defaultdict
import json
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aux_target_bank import LAYERS, ROOT, digest
from aux_teacher_oracle import STEPS, cond_accept, markov, parallel, recursive
from long_context_4090 import BANK, RECEIPT
from stage_public_teachers import PIN


RANKS = (256, 512)
OFFSETS = (0, 32, 128, 512, 1024)
ARMS = ("native", "pca256", "pca512", "weighted256", "weighted512")


class Projection(nn.Module):
    def __init__(self, factors, origin):
        super().__init__()
        self.factors = factors
        self.origin = origin

    def forward(self, raw):
        reduced = self.origin
        for x, (mean, encoder, decoder) in zip(raw.split(4096, dim=-1), self.factors, strict=True):
            z = ((x.float() - mean) @ encoder).to(raw.dtype)
            reduced = reduced + (z @ decoder).float()
        return reduced.to(raw.dtype)


def training_rows(path):
    tensors = []
    for row in torch.load(path, map_location="cpu", mmap=True, weights_only=True):
        h = row["history"]
        chosen = torch.linspace(0, len(h)-1, min(48, len(h))).long()
        tensors.append(h[chosen])
    return torch.cat(tensors).cuda()


def directions(x):
    _, _, d = torch.pca_lowrank(x, q=RANKS[-1] + 24, niter=3, center=False)
    return d


def fit(fc, samples, include_shared):
    basis = {arm: [] for arm in ARMS if arm != "native"}
    means = []
    for i, weight in enumerate(fc.weight.float().split(4096, dim=1)):
        x = samples[:, i].float()
        mean = x.mean(0)
        means.append(mean)
        x = x - mean
        output = x @ weight.T
        shared = directions(x) if include_shared is None else include_shared[i]
        weighted = directions(output)
        for rank in RANKS:
            d = shared[:, :rank].contiguous()
            e = weighted[:, :rank].contiguous()
            basis[f"pca{rank}"].append((mean, d, (d.T @ weight.T).bfloat16()))
            basis[f"weighted{rank}"].append((mean, weight.T @ e, e.T.contiguous().bfloat16()))
    origin = F.linear(torch.cat(means), fc.weight.float(), fc.bias.float() if fc.bias is not None else None)
    shared = [entry[1] for entry in basis["pca512"]]
    return {arm: Projection(parts, origin) for arm, parts in basis.items()}, shared


def verified_rows(record, source_length):
    source = torch.cat((record["initial"], record["generated"])).long().cuda()
    output_length = len(record["generated"])
    rel = [i for i in OFFSETS if i+1 < output_length]
    anchors = torch.tensor([source_length+i for i in rel], device="cuda")
    after = anchors[:, None] + torch.arange(STEPS, device="cuda")
    valid = after+1 < len(source)
    previous = source[after.clamp_max(len(source)-1)]
    labels = source[(after+1).clamp_max(len(source)-1)]
    return source, rel, anchors, previous[:, 0], labels, valid


def prefix_report(rows, arms):
    groups = defaultdict(list)
    for row in rows:
        groups[row["bank"]].append(row)
        if row["offset"] >= 128:
            groups["late_128"].append(row)
        if row["offset"] >= 512:
            groups["late_512"].append(row)
        groups[f"{row['bank']}_offset_{row['offset']}"].append(row)
    summaries = {}
    for j, (name, group) in enumerate(groups.items()):
        per_doc = defaultdict(list)
        for r in group:
            per_doc[r["id"]].append(r)
        bootstrap = np.random.default_rng(58403 + j).integers(
            0, len(per_doc), (6000, len(per_doc)))
        controls = {}
        for arm in arms:
            num = np.asarray([sum(r["acceptance"][arm]-r["acceptance"]["native"] for r in p)
                              for p in per_doc.values()])
            den = np.asarray([len(p) for p in per_doc.values()])
            delta = num[bootstrap].sum(-1) / den[bootstrap].sum(-1)
            controls[arm] = dict(
                A=sum(r["acceptance"][arm] for r in group) / len(group),
                difference_vs_native=float(num.sum()/den.sum()),
                difference_ci95=np.quantile(delta, [.025, .975]).tolist() if len(per_doc) > 1 else None,
                proposal_agreement=sum(r["matching_proposal"][arm] for r in group) / len(group),
            )
        summaries[name] = dict(parents=len(per_doc), anchors=len(group), arms=controls)
    return summaries


def evaluate(model, family, projections, banks):
    rows, errors = [], []
    original_fc = model.fc
    arms = ("native", *projections)
    try:
        for bank, path in banks.items():
            records = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            column = "history" if bank == "short" else "hidden"
            for i, record in enumerate(records):
                source, offsets, anchors, previous, target, valid = verified_rows(record, len(record["initial"]))
                if not offsets:
                    continue
                hidden = record[column].flatten(1).cuda()[None]
                raw = original_fc(hidden)
                norm = raw.float().square().sum()
                proposals = {}
                projected_error = {}
                kinds = arms[i % len(arms):] + arms[:i % len(arms)]
                for arm in kinds:
                    if arm == "native":
                        model.fc = original_fc
                    else:
                        model.fc = projections[arm]
                    if family == "eagle":
                        _, guess = recursive(model, source, hidden, anchors, target, False)
                    else:
                        result = parallel(model, hidden, anchors, previous)
                        guess = markov(model, model.compute_logits(result), previous)
                    proposals[arm] = guess
                    if arm != "native":
                        projected_error[arm] = float((raw.float()-model.fc(hidden).float()).square().sum()/norm)
                accepted = {arm: cond_accept(value, target, valid).tolist()
                            for arm, value in proposals.items()}
                matches = {arm: value.eq(proposals["native"]).all(-1).tolist()
                           for arm, value in proposals.items()}
                for j, off in enumerate(offsets):
                    rows.append(dict(id=f"{bank}/{record['id']}", bank=bank, offset=off,
                        acceptance={arm: value[j] for arm, value in accepted.items()},
                        matching_proposal={arm: value[j] for arm, value in matches.items()}))
                errors.append(dict(id=f"{bank}/{record['id']}", bank=bank, relative_mse=projected_error))
                if (i+1) % 8 == 0:
                    print(family, bank, i+1, "paired target histories", flush=True)
    finally:
        model.fc = original_fc
    return rows, errors


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=("dspark", "eagle", "both"))
    cli.add_argument("--joint", action="store_true")
    args = cli.parse_args()
    sys.path.insert(0, str((ROOT / "DeepSpec-pinned").resolve(strict=True)))
    from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel
    from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model

    receipt = json.loads((ROOT / "target_bank_receipt.json").read_text())
    long = json.loads(RECEIPT.read_text())
    if tuple(receipt["layers"]) != LAYERS:
        raise ValueError("Official projection requires the same five target layers")
    calibration = ROOT / "target_bank_train.pt"
    banks = {"short": ROOT / "target_bank_development.pt", "long": BANK}
    fingerprints = {name: digest(path) for name, path in banks.items()}
    if (digest(calibration) != receipt["files"]["train"]["sha256"]
            or fingerprints != {"short": receipt["files"]["development"]["sha256"], "long": long["bank_sha256"]}):
        raise ValueError("Calibration or independent target sequences changed")
    torch.manual_seed(230132)
    torch.set_float32_matmul_precision("high")
    samples = training_rows(calibration)
    recipes = (("eagle", "eagle3_qwen3_8b_ttt7", Qwen3Eagle3Model),
               ("dspark", "dspark_qwen3_8b_block7", Qwen3DSparkModel))
    joint_maps = {}
    if args.joint:
        from context_subspace import FactorizedFusion, fit_shared_context
        from safetensors import safe_open

        weights = {}
        for family, tag, _ in recipes:
            with safe_open(str(ROOT/tag/"model.safetensors"), framework="pt", device="cpu") as handle:
                weights[family] = handle.get_tensor("fc.weight").cuda()
        joint_maps = {name: maps for name, maps in
                      fit_shared_context(weights, samples.unbind(1), RANKS).items() if name.startswith("joint")}
        del weights

    shared = None
    for family, tag, cls in recipes:
        if args.family not in ("both", family):
            continue
        start = perf_counter()
        path = ROOT / tag
        weight = digest(path / "model.safetensors")
        if weight != PIN[tag][1]:
            raise ValueError("Unexpected official checkpoint")
        model = cls.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                   attn_implementation="sdpa").cuda().eval()
        if tuple(model.target_layer_ids) != LAYERS:
            raise ValueError("Unchanged official context layers are required")
        fitted, shared = fit(model.fc, samples, shared)
        for name, maps in joint_maps.items():
            fitted[name] = FactorizedFusion(model.fc, maps, family)
        rows, errors = evaluate(model, family, fitted, banks)
        results = prefix_report(rows, ("native", *fitted))
        filename = f"{family}_context_fusion_4090"
        if args.joint:
            filename += "_joint_response"
        output = ROOT / f"{filename}.json"
        output.write_text(json.dumps(dict(
            hardware=torch.cuda.get_device_name(0), family=family, checkpoint_sha256=weight,
            holdout_sha256=fingerprints, calibration_sha256=receipt["files"]["train"]["sha256"],
            train_rows=len(samples), bootstrap_unit="independent source prompt",
            probes=results, prefix_rows=rows, context_errors=errors, seconds=perf_counter()-start,
            scope="Only the verified five-layer context fusion is changed. Each compressed arm has the same "
                  "candidate rank per layer. Official dense dynamics, Markov or shifted EAGLE, and output "
                  "head stay fixed. Auxiliary site-local continuations; no service timing comparison.",
        ), indent=2), encoding="utf-8")
        for name in ("short", "long", "late_128", "late_512"):
            cell = results[name]
            print(family, name, cell["anchors"], {k: round(v["A"], 4) for k, v in cell["arms"].items()},
                  flush=True)
        del model, fitted
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

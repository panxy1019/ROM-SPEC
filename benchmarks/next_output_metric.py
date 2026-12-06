"""Screen a constant output-sensitive POD metric on both frozen development anchors."""
import csv
import os
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.fit_rom import load_frozen_head, load_states
from benchmarks.next_oracle import ARCHIVE, MODEL, ROM, development_rows
from benchmarks.paired_rom import file_digest, save_json
from src.rom import ROMSpec

PANEL = Path("results/raw/E3-Q8-development-split-001/development_cohort.json")
BANKS = {
    0: Path("results/raw/E3-Q8-dev-collect-001/states.pt"),
    12: Path("results/raw/E3-Q8-dev-offset12-collect-001/states.pt"),
}
RANK = 128
FIT_DIRECTIONS = 4096
LAMBDAS = (0.1, 1.0)
SEED = 28091


def resampling(domains, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for domain in ("math","code"):
        indices = [i for i,name in enumerate(domains) if name==domain]
        samples.append(rng.choice(indices,(10000,len(indices)),replace=True))
    return np.concatenate(samples,axis=1)


@torch.inference_mode()
def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    bank = load_states(ARCHIVE)
    training = bank["final"][bank["split"].eq(0)].to(device=device,dtype=torch.float32)
    center = training.mean(0)
    training -= center
    d = training.shape[-1]
    covariance = training.T @ training / len(training)
    _, modes = torch.linalg.eigh(covariance)
    pod = modes[:,-RANK:].flip(1).contiguous()
    del modes

    _, weight, bias = load_frozen_head(MODEL)
    head = weight.to(device=device,dtype=torch.float32)
    if bias is not None:
        bias = bias.to(device=device,dtype=torch.float32)
    offset = F.linear(center,head,bias)
    # Fit-only winner/runner-up directions. Normalizing each pair makes the
    # trace of G equal to one and lambda comparable across datasets.
    rng = torch.Generator().manual_seed(SEED)
    sample = torch.randperm(len(training),generator=rng)[:FIT_DIRECTIONS].to(device)
    directions = []
    for batch in training[sample].split(64):
        top = F.linear(batch,head,offset).topk(2,dim=-1).indices
        directions.append(F.normalize(head[top[:,0]]-head[top[:,1]],dim=1))
    directions = torch.cat(directions)
    cross = directions.T @ directions / len(directions)
    spectrum, rotation = torch.linalg.eigh(cross)
    scaled_covariance = rotation.T @ covariance @ rotation

    variants = {"POD": (pod, pod)}
    for magnitude in LAMBDAS:
        scale = (1+magnitude*d*spectrum.clamp_min(0)).sqrt()
        _, vectors = torch.linalg.eigh(scale[:,None]*scaled_covariance*scale[None,:])
        basis = vectors[:,-RANK:].flip(1).contiguous()
        encoder, decoder = rotation @ (scale[:,None]*basis), rotation @ (basis/scale[:,None])
        torch.testing.assert_close(encoder.T @ decoder, torch.eye(RANK,device=device), atol=1e-4,rtol=1e-4)
        variants[f"OutputMetric-{magnitude:g}"] = (encoder, decoder)
    rng_matrix = torch.randn(d,RANK,generator=rng).to(device)
    random_basis, _ = torch.linalg.qr(rng_matrix)
    variants["RandomOrthogonal"] = (random_basis, random_basis)

    rom = ROMSpec.load(ROM,device=device,dtype=torch.float32)
    short_ids = rom.shortlist_ids(size=8192)
    short_weight, short_offset = head[short_ids], offset[short_ids]
    tables, details = [], []
    for anchor, archive in BANKS.items():
        bank, path, _, valid, positions = development_rows(archive,PANEL)
        hidden = bank["final"][path[:,1:]][valid].to(device=device,dtype=torch.float32)
        centered = hidden-center
        reference = torch.cat([F.linear(chunk, head, bias).argmax(-1) for chunk in hidden.split(64)])
        domains = [positions[i*6]["domain"] for i in range(len(path))]
        bootstrap = resampling(domains,SEED+anchor)
        indicators = {}
        for name, (encoder,decoder) in variants.items():
            coordinates = centered @ encoder
            short_scores = F.linear(coordinates, short_weight @ decoder,short_offset)
            prediction = short_ids[short_scores.argmax(-1)]
            correct = prediction.eq(reference).cpu().numpy().reshape(len(path),-1)
            indicators[name] = correct
            rem = ((coordinates @ decoder.T)-centered).norm(dim=-1)/centered.norm(dim=-1).clamp_min(1e-9)
            tables.append(dict(anchor=anchor, method=name, rank=RANK, shortlist=len(short_ids),
                               n_correct=int(correct.sum()), total=correct.size, accuracy=float(correct.mean()),
                               math_accuracy=float(correct[np.array(domains)=="math"].mean()),
                               code_accuracy=float(correct[np.array(domains)=="code"].mean()),
                               normalized_reconstruction_error=float(rem.mean())))
            for i, (a,b) in enumerate(zip(reference.tolist(),prediction.tolist())):
                row = positions[i]
                details.append(dict(anchor=anchor, method=name, **row, reference=a, predicted=b, hit=(a==b)))
        for record in [table for table in tables if table["anchor"] == anchor]:
            delta = indicators[record["method"]].astype(int)-indicators["POD"]
            record["delta_vs_pod"] = float(delta.mean())
            record["paired_ci95"] = np.quantile(delta[bootstrap].mean(axis=(1,2)),[.025,.975]).tolist()
    with (out/"positions.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    save_json(out/"summary.json",dict(
        stage="development_oracle_only", fit_rows=len(training), fit_direction_rows=len(sample), seed=SEED,
        fit_direction_rows_sha256=sha256(sample.cpu().numpy().tobytes()).hexdigest(), archive_sha256=file_digest(ARCHIVE),
        development_archive_sha256={str(k):file_digest(v) for k,v in BANKS.items()},
        method="M = I + lambda*d*G, with G the mean normalized fit winner-vs-runner direction outer product",
        device=torch.cuda.get_device_name(device), results=tables))
    for r in tables:
        print(f"anchor={r['anchor']:2d} {r['method']:18} {r['accuracy']:.4f} delta={r['delta_vs_pod']:+.4f}")


if __name__ == "__main__":
    main()

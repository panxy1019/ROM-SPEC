"""Measure how previous states change conditional nearest-neighbor dispersion."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from benchmarks.paired_rom import file_digest, save_json
from .dynamics_data import bank, checkpoint, frozen_fits, known_previous, tensor_sha
from .dynamics_eval import write_parquet

SEED = 72231
NEIGHBORS = 8
HISTORY_COORDINATES = 32
HISTORY_WEIGHT = 0.25
FIT_POOL = 16384
QUERY_POOL = 2048


def choose(ledger, legal):
    seq = ledger["seq"]
    eligible = legal[known_previous(legal, seq)]
    rng = torch.Generator().manual_seed(SEED)
    ids = seq.unique_consecutive()
    held = ids[torch.randperm(len(ids), generator=rng)[:len(ids) // 5]]
    query = torch.isin(seq[eligible], held)
    selected = []
    for rows, size in ((eligible[~query], FIT_POOL), (eligible[query], QUERY_POOL)):
        selected.append(rows[torch.randperm(len(rows), generator=rng)[:size]])
    fit_rows, query_rows = selected
    if len(fit_rows) != FIT_POOL or len(query_rows) != QUERY_POOL:
        raise ValueError("The available disjoint sequence pools are too small")
    if torch.isin(seq[query_rows], seq[fit_rows].unique()).any():
        raise ValueError("The query and candidate sequence groups overlap")
    return fit_rows, query_rows


def by_token(rows, ledger):
    tokens = ledger["token"][rows + 1].tolist()
    groups = defaultdict(list)
    for idx, token in enumerate(tokens):
        groups[token].append(idx)
    return groups


def encoded(states, starts, model):
    offsets = torch.arange(-1, 2)
    tracking = starts[:, None] + offsets
    coords = (states[tracking].float() - model["mean"]) @ model["encoder"]
    return coords.unbind(dim=1)


@torch.inference_mode()
def compare(model, states, ledger, fit_rows, query_rows):
    fit_prior, fit_now, fit_future = encoded(states, fit_rows, model)
    query_prior, query_now, query_future = encoded(states, query_rows, model)
    fit_by_token, query_by_token = by_token(fit_rows, ledger), by_token(query_rows, ledger)
    projected = model["head_weight"]
    logit_metric = projected.T @ projected / len(projected)
    entries = []
    for token, query in sorted(query_by_token.items()):
        pool = fit_by_token.get(token, [])
        if len(pool) < NEIGHBORS:
            continue
        q, r = torch.tensor(query), torch.tensor(pool)
        separation, nearest = torch.cdist(query_now[q], fit_now[r]).topk(NEIGHBORS, largest=False)
        actual = r[nearest]
        current_mse = separation.square() / fit_now.shape[1]
        prior_delta = query_prior[q, None, :HISTORY_COORDINATES] - fit_prior[actual, :HISTORY_COORDINATES]
        prior_mse = prior_delta.square().mean(dim=-1)
        chosen = (current_mse + HISTORY_WEIGHT * prior_mse).argmin(dim=-1)
        future_delta = query_future[q, None] - fit_future[actual]
        future_latent = future_delta.square().mean(dim=-1).sqrt()
        future_logit = ((future_delta @ logit_metric) * future_delta).sum(dim=-1).clamp_min(0).sqrt()
        all_ids = fit_rows[actual]
        for i, response in enumerate(query_rows[q].tolist()):
            selected = int(chosen[i])
            entries.append(dict(
                query_start=response, trajectory=int(ledger["seq"][response]), consumed_token=token,
                reference_pool_size=len(pool), same_greedy_input=bool(ledger["greedy"][response] == token),
                nearest_starts=all_ids[i].tolist(), current_distance_mse=current_mse[i].tolist(),
                previous_distance_mse=prior_mse[i].tolist(), successor_latent_rmse=future_latent[i].tolist(),
                successor_shortlist_logit_rmse=future_logit[i].tolist(), history_selected_rank=selected + 1,
                current_selected_latent_rmse=float(future_latent[i, 0]),
                history_selected_latent_rmse=float(future_latent[i, selected]),
                current_selected_logit_rmse=float(future_logit[i, 0]),
                history_selected_logit_rmse=float(future_logit[i, selected]),
            ))
    return entries


def aggregate(entries):
    if not entries:
        return {"attempted_queries": QUERY_POOL, "matched_queries": 0}
    seq = np.array([r["trajectory"] for r in entries])
    _, inv = np.unique(seq, return_inverse=True)
    rand = np.random.default_rng(SEED + 1)
    counts = np.bincount(inv)
    draws = rand.integers(len(counts), size=(10000, len(counts)))
    denom = counts[draws].sum(axis=1)
    summary = dict(
        attempted_queries=QUERY_POOL, matched_queries=len(entries), query_trajectories=len(counts),
        same_greedy_input_queries=sum(r["same_greedy_input"] for r in entries),
        history_changed_neighbor=sum(r["history_selected_rank"] != 1 for r in entries),
    )
    for space in ("latent", "logit"):
        primary = np.array([r[f"current_selected_{space}_rmse"] for r in entries])
        memory = np.array([r[f"history_selected_{space}_rmse"] for r in entries])
        diff = memory - primary
        groups = np.bincount(inv, weights=diff)
        interval = np.quantile(groups[draws].sum(axis=1) / denom, [0.025, 0.975])
        summary[space] = dict(
            current_rmse=primary.mean(), with_history_rmse=memory.mean(), paired_delta=diff.mean(),
            cluster_by_trajectory_ci95=interval.tolist(),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    raw = Path.cwd().resolve() / "results" / "raw"
    if not out.is_relative_to(raw) or out == raw:
        raise ValueError("Write a fresh diagnostic directory under Phase II results/raw")
    out.mkdir(parents=True)
    status = out / "status"
    status.write_text("running\n")
    fit = frozen_fits()
    states, ledger, legal, proof = bank("cpu", fit)
    fit_rows, query_rows = choose(ledger, legal)
    rows = []
    records = []
    for source in fit["results"]:
        if (source["seed"] != 98171 or source["dynamics"] != "RidgeClosure"
                or source["basis"] not in ("POD", "LearnedLinear")):
            continue
        model = checkpoint(source, "cpu")
        comparison = compare(model, states, ledger, fit_rows, query_rows)
        records.append(dict(basis=source["basis"], checkpoint_sha256=source["sha256"], **aggregate(comparison)))
        rows.extend(dict(basis=source["basis"], **row) for row in comparison)
    parquet = out / "candidate_neighbors.parquet"
    write_parquet(parquet, rows)
    save_json(out / "summary.json", dict(
        bank=proof, source_code_sha256=file_digest(__file__),
        fit_pool_sha256=tensor_sha(fit_rows), query_pool_sha256=tensor_sha(query_rows),
        seed=SEED, nearest=NEIGHBORS, history_width=HISTORY_COORDINATES,
        history_weight=HISTORY_WEIGHT, rows=len(rows), parquet_sha256=file_digest(parquet),
        policy="Same consumed token and disjoint fit/query trajectories. Rerank eight closest current latents by current plus history distance",
        interpretation="Conditional association on the audited training bank and both frozen encoders",
        records=records,
    ))
    status.write_text("passed\n")
    print(records, flush=True)


if __name__ == "__main__":
    main()

"""Account for the exact ROM and released drafter weights used by the serving arms."""
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch

from benchmarks.next_sglang_rom import ARCHIVE, REFERENCE, VOCAB
from benchmarks.next_sglang_smoke import PROJECT
from benchmarks.paired_rom import file_digest, save_json
from src.rom import ROMSpec


MIB = 1024**2


def safetensor_size(path):
    with path.open("rb") as file:
        header_bytes = struct.unpack("<Q", file.read(8))[0]
        if header_bytes > min(path.stat().st_size - 8, 4 * MIB):
            raise ValueError(f"Unexpected safetensors header size for {path.name}")
        header = json.loads(file.read(header_bytes))
    items = sorted(tuple(t["data_offsets"]) for name, t in header.items() if name != "__metadata__")
    upper = 0
    for start, end in items:
        if start != upper or end < start:
            raise ValueError(f"Invalid tensor extent in {path.name}")
        upper = end
    if upper + 8 + header_bytes != path.stat().st_size:
        raise ValueError(f"File extent differs from its tensor metadata in {path.name}")
    return dict(tensors=len(items), payload_bytes=upper, file_bytes=path.stat().st_size)


def tensor_size(tensor):
    return tensor.numel() * tensor.element_size()


@torch.inference_mode()
def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    digest = file_digest(ARCHIVE)
    expected = json.loads(REFERENCE.read_text())["rom_settings"]["sha256"]
    if digest != expected:
        raise ValueError("The analyzed checkpoint does not match the serving implementation")
    rom = ROMSpec.load(ARCHIVE, dtype=torch.float32)
    parts = {name: tensor_size(t) for name, t in rom.state_dict().items()}
    shortlist = rom.shortlist_ids(size=VOCAB)
    prepared = rom.prepare_head(shortlist)
    if prepared[-1] is not shortlist:
        raise ValueError("Count the exact set of independent prepared-head buffers")
    full = sum(parts.values())
    short = sum(tensor_size(t) for t in prepared)
    rank = rom.rank
    compact = full + short - parts["head_weight"] - parts["head_bias"]
    external = {}
    for mode, relative in (("eagle3", "eagle3-safetensors"), ("dflash", "dflash")):
        path = PROJECT / "assets" / "upstream" / relative / "model.safetensors"
        external[mode] = dict(path=str(path), **safetensor_size(path))

    dense = json.loads(Path("assets/legacy/dense_fit.json").read_text())
    fit = json.loads(Path("results/raw/E4-E5-Q8-full-bank-001/summary.json").read_text())
    preparation = {}
    for basis in ("POD", "OutputMetric", "LearnedLinear"):
        matches = [row for row in fit["results"] if row["basis"] == basis and row["dynamics"] == "RidgeClosure"]
        if len(matches) != 3:
            raise ValueError("Expected three full-bank per-basis fits")
        preparation[basis] = dict(
            basis_seconds=[row["basis_info"]["basis_seconds"] for row in matches],
            closure_fit_seconds=[row["fit_seconds"] for row in matches],
            basis_and_closure_median_seconds=float(np.median(
                [row["basis_info"]["basis_seconds"] + row["fit_seconds"] for row in matches])),
        )
    payload = dict(
        rom_archive_sha256=digest, rom_file_bytes=ARCHIVE.stat().st_size,
        rom_module_parts=parts, rom_module_bytes=full, prepared_shortlist_bytes=short,
        rom_module_plus_shortlist_bytes=full+short, hypothetical_shortlist_only_bytes=compact,
        fp32_verified_latent_bytes_per_request=4*rank, external=external,
        full_bank_research_refits=preparation,
        historical_dense_fit=dict(prepare_seconds=dense["fit_preparation_seconds"],
                                  optimizer_seconds=dense["optimizer_seconds"]),
        scope="ROM actual module tensors and shortlist plus public serialized drafter payloads. "
              "This is separate from target weights, caches, graph arenas, runtime dtype conversions, and peak memory. "
              "The shortlist-only counterfactual is not the timed configuration. "
              "Research refits do not give the original production checkpoint training time.",
    )
    save_json(out / "drafter_footprint.json", payload)
    print(f"ROM resident module + shortlist: {(full+short)/MIB:.2f} MiB; "
          f"shortlist-only arithmetic: {compact/MIB:.2f} MiB.", flush=True)
    print("Public weight payloads:", {k:round(v["payload_bytes"]/MIB,2) for k,v in external.items()}, flush=True)
    print("Median research fit preparation + closure seconds:",
          {k:round(r["basis_and_closure_median_seconds"],2) for k,r in preparation.items()}, flush=True)


if __name__ == "__main__":
    main()

"""Count actual released drafter files and retained ROM tensors separately from peak A40 memory."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch

from benchmarks.next_sglang_rom import ARCHIVE, VOCAB
from benchmarks.paired_rom import file_digest, save_json
from src.rom import ROMSpec


def header(path):
    with path.open("rb") as f:
        length=int.from_bytes(f.read(8),"little")
        if not 0<length<32*1024*1024:
            raise ValueError("Unrecognized safetensors metadata length")
        entries=json.loads(f.read(length))
    total=0
    count=0
    typed=Counter()
    for name,item in entries.items():
        if name=="__metadata__":
            continue
        start,end=item["data_offsets"]
        if end<start:
            raise ValueError(f"Invalid tensor byte offsets at {name}")
        typed[item["dtype"]]+=end-start
        total+=end-start
        count+=1
    if path.stat().st_size!=8+length+total:
        raise ValueError("Tensor payload spans differ from file size")
    return dict(serialized_bytes=path.stat().st_size,registered_tensor_payload_bytes=total,
                tensor_count=count,payload_by_dtype=typed)


def storage(tensors):
    by_address={}
    for t in tensors:
        buffer=t.untyped_storage()
        if buffer.nbytes():
            by_address[buffer.data_ptr()]=buffer.nbytes()
    return sum(by_address.values())


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    manifest=json.loads(Path("PHASE2_BASELINE_MANIFEST.json").read_text())
    rom=ROMSpec.load(ARCHIVE,device=torch.device("cpu"),dtype=torch.float32)
    head=rom.prepare_head(rom.shortlist_ids(size=VOCAB))
    parts={name:t for name,t in rom.state_dict().items()}
    digest=file_digest(ARCHIVE)
    if digest!=manifest["draft_checkpoints"]["rom"]["sha256"]:
        raise ValueError("The stored ROM serving archive diverges from R0")
    model=dict(serialized_bytes=ARCHIVE.stat().st_size,source_sha256=digest,
               retained_inference_tensor_bytes=storage([*parts.values(),*head]),
               original_projected_head_bytes=storage([parts["head_weight"],parts["head_bias"]]),
               prepared_shortlist_bytes=storage(head),rank=rom.rank,shortlist_size=VOCAB,
               loaded_tensor_breakdown={name:dict(dtype=str(t.dtype),shape=list(t.shape),
                                                   logical_size_bytes=t.numel()*t.element_size())
                                        for name,t in parts.items()},
               extra_verified_latent_bytes_per_active_request=rom.rank*rom.basis.element_size())
    report=dict(rom=model,native=dict(serialized_bytes=0,inference_scope="No separate draft model"))
    for arm,part in (("dflash","dflash"),("eagle3","eagle3-safetensors")):
        file=Path("assets/upstream")/part/"model.safetensors"
        observed=header(file)
        sealed=manifest["draft_checkpoints"][arm]["loaded_weights"]
        if observed["serialized_bytes"]!=sealed["bytes"]:
            raise ValueError(f"Current drafter byte count changed for {arm}")
        report[arm]=dict(**observed,source_sha256=sealed["sha256"],
                         inference_scope="Released checkpoint tensor payload. Engine may share weights, cast tensors, "
                                         "or allocate method-specific KV and temporary memory.")
    root=Path(os.environ["ROM_NEXT_RUN"])
    save_json(root/"drafter_storage.json",dict(arms=report,units="byte",
              scope="ROM dtype and prepared head follow the Phase II worker. Device-wide peak memory "
                    "and actual max live batch must come from matched serving. Official baseline offline training "
                    "wall time is unavailable under this local trace and was not set to zero."))
    for name,e in report.items():
        print(f"{name:>7} {e['serialized_bytes']/2**20:.3f} MiB released draft file",flush=True)


if __name__=="__main__":
    main()

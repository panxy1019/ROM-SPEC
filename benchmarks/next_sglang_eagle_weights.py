"""Convert the checksum-verified public EAGLE-3 tensor dictionary for local serving."""
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

from benchmarks.paired_rom import file_digest, save_json

BASE = Path("assets/upstream/eagle3")
TARGET = BASE.parent/"eagle3-safetensors"
WEIGHT_SHA = "048b9c4ada5fc26a7fe35086446f6013bb91ab9336c49ea38e519cffed43fe74"


def main():
    source = BASE/"pytorch_model.bin"
    if file_digest(source) != WEIGHT_SHA:
        raise ValueError("EAGLE-3 weights differ from the published artifact")
    config = (BASE/"config.json").read_bytes()
    if json.loads(config)["architectures"] != ["LlamaForCausalLMEagle3"]:
        raise ValueError("The downloaded EAGLE-3 architecture is incompatible")
    weights = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(weights,dict) or not weights or not all(isinstance(x,torch.Tensor) for x in weights.values()):
        raise ValueError("Expected a flat tensor dictionary from the published checkpoint")
    TARGET.mkdir(exist_ok=True)
    dest = TARGET/"model.safetensors"
    temporary = TARGET/"model.safetensors.part"
    if not dest.exists():
        save_file({key: value.contiguous() for key,value in sorted(weights.items())},
                  temporary, metadata={"format":"pt"})
    checked = load_file(dest if dest.exists() else temporary)
    if checked.keys() != weights.keys() or not all(torch.equal(checked[n], w) for n,w in weights.items()):
        raise ValueError("Tensor identity check failed")
    if not dest.exists():
        temporary.rename(dest)
    config_path = TARGET/"config.json"
    if config_path.exists() and config_path.read_bytes() != config:
        raise ValueError("Staged EAGLE-3 config diverged")
    config_path.write_bytes(config)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"receipt.json",
              dict(source_sha256=WEIGHT_SHA,safetensors_sha256=file_digest(dest),
                   config_sha256=file_digest(config_path), tensor_count=len(weights),
                   keys={k: dict(shape=list(w.shape),dtype=str(w.dtype)) for k,w in sorted(weights.items())}))
    print(f"Verified all {len(weights)} tensors before staging {dest}",flush=True)


if __name__ == "__main__":
    main()

"""Create a zero-correction positive control without any training or test data."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest
from phase3.context_collect import save_output
from phase4.attention_rom import Architecture, AttentionROM
from phase4.teacher_bank import ORIGINAL
from src.rom import ROMSpec


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    base = ROMSpec.load(ORIGINAL,device="cpu",dtype=torch.float32)
    a = Architecture(kind="ar1",history=32)
    model = AttentionROM(base,a)
    config = dict(architecture=asdict(a),arm="zero-correction-AR1",seed=None,
                  base_sha256=file_digest(ORIGINAL),basis_sha256=None,basis_path=None,
                  shortlist_count=8192,tree=dict(depth=4,lanes=2,cap=6))
    save_output(Path(os.environ["ROM_NEXT_RUN"])/"zero.pt",dict(config=config,weights=model.state_dict()))


if __name__ == "__main__":
    main()

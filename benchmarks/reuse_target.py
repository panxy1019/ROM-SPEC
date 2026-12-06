"""Reuse a sealed native target arm for a refined decoder on the identical prompt protocol."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmarks.downstream import DATASETS, SOURCES, protocol_digest
from benchmarks.paired_rom import file_digest, project_output, save_json


def prepare(source, destination):
    destination = project_output(destination)
    manifest_path = destination / "manifest.json"
    frozen = json.loads((source / "manifest.json").read_text())
    protocol = frozen["protocol"]
    target = frozen["arms"]["target"]
    if not target["complete"] or protocol_digest(protocol) != frozen["protocol_sha256"]:
        raise ValueError("the original target protocol and predictions must be sealed")
    if any(protocol["sources"][name]["selected"] != SOURCES[name][1] for name in DATASETS):
        raise ValueError("refined evaluation requires the complete original test splits")
    prediction_source = source / "predictions.target.jsonl"
    digest = target["predictions_sha256"]
    if file_digest(prediction_source) != digest:
        raise ValueError("original target predictions differ from the seal")
    destination.mkdir(parents=True, exist_ok=True)
    destination_file = destination / prediction_source.name
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (
            existing["protocol"] != protocol
            or existing["arms"]["target"] != target
            or file_digest(destination_file) != digest
        ):
            raise ValueError("refined evaluation points to a different target arm")
        return
    if (destination / "predictions.rom.jsonl").exists():
        raise ValueError("existing ROM predictions have no protocol seal")
    with NamedTemporaryFile(dir=destination, prefix=".target-", delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        shutil.copyfile(prediction_source, temp)
        if file_digest(temp) != digest:
            raise IOError("copied predictions differ from the sealed source")
        temp.replace(destination_file)
    finally:
        temp.unlink(missing_ok=True)
    save_json(manifest_path, {
        "complete": False,
        "protocol": protocol,
        "protocol_sha256": frozen["protocol_sha256"],
        "arms": {"target": target},
        "sealed_target_source": str(source.resolve()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination)
    print("Verified reusable target predictions and protocol for the new ROM comparison")


if __name__ == "__main__":
    main()

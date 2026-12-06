"""Seal small historical evidence and immutable asset identities for the next-stage branch."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch

from benchmarks.paired_rom import file_digest, save_json

ROOT = Path.cwd()
ORIGINAL = ROOT.parents[1]
UPGRADE = ORIGINAL / "results/icml-upgrade"
LEGACY = ROOT / "assets/legacy"


def read(path):
    return json.loads(path.read_text())


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    provenance = read(UPGRADE/"manuscript_verification.json")
    suite = read(LEGACY/"cohort.json")
    timing = read(LEGACY/"q8.json")
    extra = read(LEGACY/"external-q8.json")
    audited = {}
    for line in (UPGRADE/"timing/SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        found = file_digest(ORIGINAL/name)
        if digest != found:
            raise ValueError(f"Original timing receipt changed: {name}")
        audited[name] = found
    for file, digest in provenance["artifact_sha256"].items():
        assert file_digest(ORIGINAL/"results/paper_artifacts/icml_latex"/file) == digest
        if (LEGACY/file).exists():
            assert file_digest(LEGACY/file) == digest
    corpus = {
        "Qwen fit-state manifest": "artifacts/qwen-states.json",
        "legacy cohort": "results/icml-upgrade/timing/cohort.json",
        "historical downstream scores": "results/refined-quality/qwen8b-dynamic-graph/scores.json",
        "legacy baseline data manifest": "runtime/predeclared/policy.json",
    }
    corpus_hashes = {label: dict(path=location, sha256=file_digest(ORIGINAL/location)) for label,location in corpus.items()}
    for name in ("q8.json","cohort.json"):
        assert file_digest(LEGACY/name) == audited["results/icml-upgrade/timing/"+name]
    assert timing["complete"] and extra["complete"] and timing["cohort"] == extra["cohort"] == suite
    assert timing["verifier_sha256"] == file_digest(ROOT/"src/verify.py")
    assert extra["overlay_verifier_sha256"] == file_digest(LEGACY/"verifier/verify.py")

    rom_path = Path(timing["rom"]["path"])
    cert_path = Path(timing["rom"]["tree_certificate"]["path"])
    artifact_hashes = {str(path): file_digest(path) for path in (rom_path, cert_path, LEGACY/"dense_4096.pt")}
    assert artifact_hashes[str(rom_path)] == timing["rom"]["sha256"]
    assert artifact_hashes[str(cert_path)] == timing["rom"]["tree_certificate"]["sha256"]
    assert artifact_hashes[str(LEGACY/"dense_4096.pt")] == extra["dense_checkpoint_sha256"]
    rom = torch.load(rom_path, mmap=True, map_location="cpu", weights_only=True)
    parts = {}
    for name in ("basis", "center", "feature_scale", "latent_scale", "head_weight", "head_bias", "embedding_lookup"):
        data = rom["state"][name].contiguous()
        parts[name] = dict(shape=list(data.shape), dtype=str(data.dtype),
                           sha256=hashlib.sha256(data.view(torch.uint8).numpy()).hexdigest())
    shortlist = json.dumps(rom["config"]["shortlist_ids"][:8192], separators=(",", ":")).encode()
    frozen_ids = hashlib.sha256(shortlist).hexdigest()
    certificate = torch.load(cert_path, map_location="cpu", weights_only=True)
    assert certificate["metadata"]["shortlist_ids_sha256"] == frozen_ids
    print("Pinned ROM, basis, projected head, 8192 shortlist, and certificate", flush=True)

    env = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
                                   "--format=csv"],text=True).splitlines()
    full_states = []
    for i in range(4):
        receipt = read(UPGRADE/"external"/f"dense_full_state_{i}.json")
        path = ORIGINAL/receipt["path"]
        assert path.exists() and receipt["projection_entries_equal"] == receipt["projection_entries"]
        assert receipt["labels_equal"] == receipt["rows"]
        full_states.append(dict(path=str(path), published_receipt_sha256=receipt["sha256"],
                                bytes=path.stat().st_size, rows=receipt["rows"],
                                projection_verified=receipt["projection_entries_equal"]))
    save_json(out/"v0_manifest.json", dict(
        branch=subprocess.check_output(["git","rev-parse","--abbrev-ref","HEAD"],text=True).strip(),
        v0_commit=subprocess.check_output(["git","rev-parse","ROM-Spec-v0"],text=True).strip(),
        timing_manifest_entries=len(audited), timing_sha256=audited, manuscript_sha256=provenance["artifact_sha256"],
        cohort_sha256=timing["cohort"]["cohort_sha256"], historical_tokenization="raw pinned GSM8K and HumanEval, 128 generated tokens, EOS disabled",
        corpus_receipts=corpus_hashes, artifact_sha256=artifact_hashes, shortlist_8192_sha256=frozen_ids,
        components=parts, gpu=env, torch=torch.__version__, cuda=torch.version.cuda,
        replay_full_state_receipts=full_states,
        replay_receipt_scope="Existing bitwise coordinate and label checks. Linked full-state files pinned to receipt, size inspected.",
        historical_pair_groups=dict(timing=len(timing["pairs"]), external=len(extra["pairs"]))))
    print("Archived 128-token controls and compiled manuscript hashes match", flush=True)


if __name__ == "__main__":
    main()

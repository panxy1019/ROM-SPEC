"""Qualify two public Qwen3-8B drafters and a candidate SGLang revision."""
import argparse
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json

SOURCE = "https://modelscope.cn"
QWEN = "Qwen/Qwen3-8B"
CANDIDATES = {
    "eagle3": ("AngelSlim/Qwen3-8B_eagle3", "pytorch_model.bin", "https://github.com/SafeAILab/EAGLE"),
    "dflash": ("z-lab/Qwen3-8B-DFlash-b16", "model.safetensors", "https://arxiv.org/abs/2602.06036"),
}
SGLANG = "v0.5.12"
COMMIT = "127b9e3283f7c2a43234b852ff5c9f1796d53624"


def api(url):
    return json.loads(get(url))


def get(url):
    return subprocess.check_output(["curl", "--silent", "--show-error", "--fail", "--location",
                                    "--connect-timeout", "8", "--max-time", "16", "--retry", "2", url])


def inventory(repo):
    url = f"{SOURCE}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    result = api(url)
    if result.get("Code") != 200:
        raise RuntimeError(f"Public catalog returned {result.get('Code')} for {repo}")
    return {x["Path"]: x for x in result["Data"]["Files"] if x["Type"] == "blob"}


def fetch(repo, entry, folder, dry):
    name = entry["Path"]
    target = folder/name
    expected = entry["Sha256"].lower()
    saved = dict(path=str(target), revision=entry["Revision"], sha256=expected, bytes=entry["Size"])
    if dry:
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        remote = f"{SOURCE}/models/{repo}/resolve/{entry['Revision']}/{name}"
        partial = target.with_suffix(target.suffix + ".part")
        print(f"Fetching {remote} ({entry['Size']:,} B)", flush=True)
        subprocess.run(["curl", "--silent", "--show-error", "--location", "--fail",
                        "--retry", "2", "--connect-timeout", "12", "--max-time", "360", "--limit-rate", "32M",
                        "--output", str(partial), remote], check=True)
        check(partial, saved)
        partial.rename(target)
    else:
        check(target, saved)
    return dict(saved, verified=True)


def check(file, expected):
    if file.stat().st_size != expected["bytes"] or file_digest(file) != expected["sha256"]:
        raise ValueError(f"Length or public digest mismatch: {file}")


def engine_probe():
    uri = f"https://api.github.com/repos/sgl-project/sglang/commits/{SGLANG}"
    if api(uri)["sha"] != COMMIT:
        raise ValueError("SGLang tag differs from its previously recorded commit")
    base = "https://raw.githubusercontent.com/sgl-project/sglang/" + COMMIT
    probes = ("python/sglang/srt/server_args.py", "python/sglang/srt/speculative/dflash_worker.py",
              "python/sglang/srt/models/dflash.py", "python/pyproject.toml")
    storage = Path("assets/upstream/sglang-" + COMMIT[:8])
    storage.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for name in probes:
        content = get(f"{base}/{name}")
        local = storage/Path(name).name
        if not local.exists():
            local.write_bytes(content)
        if local.read_bytes() != content:
            raise ValueError(f"Pinned upstream content changed: {name}")
        manifests[name] = file_digest(local)
    args = (storage/"server_args.py").read_text()
    worker = (storage/"dflash_worker.py").read_text()
    assert all(key in args for key in ("DFLASH", "EAGLE3"))
    support = next(line.strip() for line in worker.splitlines() if "supported_draft_backends =" in line)
    return dict(tag=SGLANG, commit=COMMIT, source_files=manifests, static_dflash_backend_support=support,
                status="source_verified_gpu_smoke_pending")


def main(fetch_weights):
    out = Path(os.environ["ROM_NEXT_RUN"])
    pinned = json.loads(Path("models/Qwen3-8B/.source-manifest.json").read_text())
    public = inventory(QWEN)
    files = [row for row in pinned["files"] if row["Path"] in {"config.json","generation_config.json",
                  "tokenizer.json","tokenizer_config.json","model.safetensors.index.json"}
             or row["Path"].endswith(".safetensors")]
    for item in files:
        name = item["Path"]
        source = public[name]
        if source["Sha256"] != item["Sha256"] or Path("models/Qwen3-8B", name).stat().st_size != item["Size"]:
            raise ValueError(f"Local target does not match its public source manifest: {name}")
        if not name.endswith(".safetensors") and item["Sha256"] and file_digest(Path("models/Qwen3-8B", name)) != item["Sha256"]:
            raise ValueError(f"Local config/tokenizer bytes changed: {name}")
    target_config = json.loads(Path("models/Qwen3-8B/config.json").read_text())
    report = dict(
        target=QWEN, target_manifest_files=files,
        target_validation="Config/tokenizer actual hashes and all shard sizes match recorded public manifests; prior shard digests retained",
        candidates={})
    try:
        report["installed_sglang"] = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        report["installed_sglang"] = None
    save_json(out/"baseline_manifest.json", report)

    for method, (repo, weight, upstream) in CANDIDATES.items():
        try:
            listing = inventory(repo)
            folder = Path("assets/upstream")/method
            config = fetch(repo, listing["config.json"], folder, dry=False)
            draft_config = json.loads((folder/"config.json").read_text())
            for field in ("hidden_size", "vocab_size", "bos_token_id", "eos_token_id"):
                if draft_config.get(field) != target_config.get(field):
                    raise ValueError(f"{method} mismatch in {field} between target and drafter")
            if method == "dflash":
                payload = draft_config["dflash_config"]
                assert all(0 <= k < target_config["num_hidden_layers"] for k in payload["target_layer_ids"])
                assert payload["mask_token_id"] < target_config["vocab_size"]
            description = "metadata_match_gpu_smoke_pending"
            if fetch_weights:
                description = "weights_verified_gpu_smoke_pending"
            report["candidates"][method] = dict(
                public_model=repo, card=f"https://huggingface.co/{repo}", upstream=upstream,
                config=config, weights=fetch(repo, listing[weight], folder, dry=not fetch_weights),
                architecture=draft_config["architectures"], declared_precision=draft_config.get("dtype", draft_config.get("torch_dtype")),
                target_token_space=target_config["vocab_size"], status=description)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            report["candidates"][method] = dict(public_model=repo, status="blocked", error=str(error))
        save_json(out/"baseline_manifest.json", report)
        print(method, report["candidates"][method]["status"], flush=True)
    try:
        report["candidate_engine"] = engine_probe()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        report["candidate_engine"] = dict(status="metadata_probe_failed", error=str(error))
    save_json(out/"baseline_manifest.json", report)
    if any(x["status"]=="blocked" for x in report["candidates"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-weights", action="store_true")
    main(parser.parse_args().fetch_weights)

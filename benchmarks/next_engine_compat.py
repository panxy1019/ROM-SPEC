"""Verify development engine sources and host wheel compatibility."""
import base64
import json
import os
import platform
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from benchmarks.next_qualify import COMMIT, SGLANG, api
from benchmarks.paired_rom import file_digest, save_json

REPO = "sgl-project/sglang"
FILES = ("python/sglang/srt/server_args.py", "python/sglang/srt/speculative/dflash_worker.py",
         "python/sglang/srt/models/dflash.py", "python/pyproject.toml", "docker/Dockerfile")


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    package = api(f"https://pypi.org/pypi/sglang/{SGLANG[1:]}/json")
    supported = set(sys_tags())
    wheels = []
    for entry in package["urls"]:
        file = entry["filename"]
        if not file.endswith(".whl"):
            continue
        _,_,_,tags = parse_wheel_filename(file)
        wheels.append(dict(file=file, compatible=not tags.isdisjoint(supported), sha256=entry["digests"]["sha256"]))
    host = dict(libc=platform.libc_ver(), kernel=platform.release(), python=platform.python_version())
    report = dict(host=host, wheels=wheels, revision=COMMIT, tag=SGLANG, source={},
                  ordinary_installable=any(row["compatible"] for row in wheels))
    save_json(out/"engine_manifest.json", report)
    for file in FILES:
        url = f"https://api.github.com/repos/{REPO}/contents/{file}?ref={COMMIT}"
        try:
            receipt = api(url)
        except Exception as error:
            report["source"][file] = dict(status="download_failed", error=str(error))
            continue
        data = base64.b64decode(receipt["content"])
        if len(data) != receipt["size"]:
            raise ValueError(f"GitHub blob size differs from returned bytes: {file}")
        parent = out/"source"/Path(file).parent
        parent.mkdir(parents=True, exist_ok=True)
        local = parent/Path(file).name
        local.write_bytes(data)
        report["source"][file] = dict(status="downloaded", git_blob=receipt["sha"], sha256=file_digest(local))
        save_json(out/"engine_manifest.json", report)
    worker = out/"source/python/sglang/srt/speculative/dflash_worker.py"
    if worker.is_file():
        report["dflash_draft_attention_backends"] = next(
            line.strip() for line in worker.read_text().splitlines() if "supported_draft_backends =" in line)
    docker = out/"source/docker/Dockerfile"
    if docker.is_file():
        lines = docker.read_text().splitlines()
        report["official_cuda12_recipe"] = [
            line.strip() for line in lines if "+cu124" in line or "if [ " in line and '"12.6.1"' in line
        ]
    report["cuda_runtime_smoke"] = "pending isolated CUDA 12 userland or an authorized pre-existing runtime"
    save_json(out/"engine_manifest.json", report)
    print("Host",host,"compatible stock wheels:",sum(row["compatible"] for row in wheels),
          "archived source files:",sum(v["status"]=="downloaded" for v in report["source"].values()))


if __name__ == "__main__":
    main()

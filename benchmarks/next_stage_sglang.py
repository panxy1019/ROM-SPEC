"""Stage pinned SGLang Python sources and the matching released CUDA 12 kernel."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import zipfile

from benchmarks.next_qualify import COMMIT
from benchmarks.paired_rom import file_digest, save_json

ROOT = Path("assets/serving/sglang-v0.5.12")
URL = f"https://codeload.github.com/sgl-project/sglang/tar.gz/{COMMIT}"
WHEEL = "sglang_kernel-0.4.2.post2+cu129-cp310-abi3-manylinux2014_x86_64.whl"
WHEEL_HASH = "890149b716079416652d941e872948c5d59c6f5c71e61a5ba758c3f0ecbd0730"
WHEEL_URL = f"https://github.com/sgl-project/whl/releases/download/v0.4.2.post2/{WHEEL}"
PROOF = Path("results/raw/E1-engine-probe-001/engine_manifest.json")


def fetch(url, file, expected=None):
    if not file.exists():
        partial = file.with_suffix(file.suffix+".part")
        subprocess.run(["curl","-fsSL","--connect-timeout","8","--max-time","360","--retry","2",
                        "--limit-rate","40M","-o",str(partial),url],check=True)
        if expected is not None and file_digest(partial) != expected:
            raise ValueError(f"Released wheel hash differs for {file.name}")
        partial.rename(file)
    if expected is not None and file_digest(file) != expected:
        raise ValueError(f"Existing file has wrong hash: {file.name}")


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    ROOT.mkdir(parents=True,exist_ok=True)
    source = ROOT/"source.tar.gz"
    wheel = ROOT/WHEEL
    fetch(URL,source)
    source_prefix = f"sglang-{COMMIT}"
    destination = ROOT/"source"
    expected = json.loads(PROOF.read_text())["source"]
    with tarfile.open(source) as archive:
        for name, meta in expected.items():
            if not meta.get("sha256"):
                continue
            stream = archive.extractfile(f"{source_prefix}/{name}")
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != meta["sha256"]:
                raise ValueError(f"Independent GitHub blob check failed for {name}")
        # Scope the local checkout to the Python runtime and its license.
        accepted = []
        for item in archive.getmembers():
            p = Path(item.name)
            if p.parts[0] != source_prefix or ".." in p.parts:
                raise ValueError("Invalid path in pinned source archive")
            folder = p.parts[1:2]
            allowed = folder == ("python",) or p.name in ("LICENSE","LICENSE.txt")
            if allowed and item.isfile():
                accepted.append(item)
        destination.mkdir(exist_ok=True)
        for item in accepted:
            parent = destination.joinpath(*Path(item.name).parts[1:])
            parent.parent.mkdir(exist_ok=True,parents=True)
            data = archive.extractfile(item).read()
            if not parent.exists():
                parent.write_bytes(data)
            elif parent.read_bytes() != data:
                raise ValueError(f"Local SGLang checkout modified: {parent}")
    if not (destination/"python/sglang/launch_server.py").exists():
        raise ValueError("Cannot find the pinned HTTP server entry point")
    fetch(WHEEL_URL,wheel,WHEEL_HASH)
    site = ROOT/"site"
    site.mkdir(exist_ok=True)
    with zipfile.ZipFile(wheel) as pack:
        if pack.testzip() is not None or any(not (site/name).resolve().is_relative_to(site.resolve())
                                            for name in pack.namelist()):
            raise ValueError("Kernel wheel failed ZIP integrity/path checks")
        pack.extractall(site)
    save_json(out/"source_manifest.json",dict(
        upstream_commit=COMMIT, source_sha256=file_digest(source), wheel=WHEEL, wheel_sha256=WHEEL_HASH,
        checked_source_blobs=expected, scoped_source_files=len(accepted),
        status="published_sources_and_kernel_staged", torch_environment="existing PyTorch 2.11.0+cu126; runtime verification pending"))
    print("Pinned source and released CUDA 12 kernel staged and verified",flush=True)


if __name__ == "__main__":
    main()

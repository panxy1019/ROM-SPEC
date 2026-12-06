"""Install and verify serving dependencies in a project-local Python path."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.paired_rom import save_json

ROOT = Path("assets/serving/sglang-v0.5.12")
PRIMARY = "https://pypi.org/simple"
MIRROR = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
MODULES = (
    "transformers==5.6.0", "orjson==3.11.3", "gguf==0.18.0", "easydict==1.13",
    "interegular==0.3.3", "sentencepiece==0.2.1", "blobfile==3.0.0", "torch-memory-saver==0.0.9.post1",
    "flashinfer-python==0.6.11.post1",
)


def verify_report(report):
    checked = []
    for install in report["install"]:
        name,version = (install["metadata"][key] for key in ("name","version"))
        url = f"https://pypi.org/pypi/{name}/{version}/json"
        manifest = json.loads(subprocess.check_output([
            "curl","-fsSL","--connect-timeout","6","--max-time","14","--retry","2",url]))
        digest = install["download_info"]["archive_info"]["hashes"]["sha256"]
        if digest not in {row["digests"]["sha256"] for row in manifest["urls"]}:
            raise ValueError(f"Mirrored {name} does not match the public PyPI release hash")
        checked.append(dict(name=name,version=version,sha256=digest))
    return checked


def main(mirror):
    out = Path(os.environ["ROM_NEXT_RUN"])
    marker = ROOT / "deps-verified.json"
    index = MIRROR if mirror else PRIMARY
    target = ROOT/("deps-mirror" if mirror else "deps")
    target.mkdir(parents=True,exist_ok=True)
    env = {**os.environ,"PIP_CACHE_DIR":str(ROOT/"pip-cache")}
    completed = subprocess.run(
        [sys.executable,"-m","pip","install","--no-deps","--only-binary=:all:","--target",str(target),
         "--index-url",index,"--timeout","10","--retries","2","--report",str(out/"pip_report.json"),*MODULES],
        env=env,check=False)
    installed = {p.metadata.get("Name"):p.version for p in importlib.metadata.distributions(path=[str(target)])}
    if completed.returncode:
        save_json(out/"dependencies.json",
                  dict(status=completed.returncode,pinned=list(MODULES),installed=installed,index=index))
        raise SystemExit(completed.returncode)
    verified = verify_report(json.loads((out/"pip_report.json").read_text()))
    record = dict(status=0,pinned=list(MODULES),installed=installed,index=index,public_pypi_hashes=verified,
                  artifact_root=str(target.resolve()),parent_dependency_tree="ROM-Spec frozen torch site")
    save_json(out/"dependencies.json",record)
    save_json(marker,record)
    print(f"Verified {len(verified)} PyPI release digests and staged dependencies",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror",action="store_true")
    main(parser.parse_args().mirror)

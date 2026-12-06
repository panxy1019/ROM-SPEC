"""Recover known wheels on fast node-local storage and verify the extra Focal library."""
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import unquote, urlparse

from benchmarks.next_sglang_dependencies import MODULES, ROOT, verify_report
from benchmarks.paired_rom import file_digest, save_json

RETRY = Path("results/raw/E1-sglang-deps-002/pip_report.json")
UBUNTU = "https://archive.ubuntu.com/ubuntu"
LIBNUMA = "pool/main/n/numactl/libnuma1_2.0.12-1_amd64.deb"
PACKAGE_INDEX = "main/binary-amd64/Packages.xz"


def download(url, path):
    if not path.exists():
        incomplete = path.with_suffix(path.suffix+".part")
        subprocess.run(["curl","-fsSL","--connect-timeout","8","--max-time","40","--retry","2",
                        "-o",str(incomplete),url],check=True)
        incomplete.rename(path)


def stage_numa(out, work):
    focal = work/"focal"
    focal.mkdir(exist_ok=True)
    release, index, deb = (focal/x for x in ("InRelease","Packages.xz",Path(LIBNUMA).name))
    download(f"{UBUNTU}/dists/focal/InRelease",release)
    subprocess.run(["gpgv","--keyring","/usr/share/keyrings/ubuntu-archive-keyring.gpg",str(release)],check=True)
    digest_section = release.read_text().split("SHA256:\n",1)[1].splitlines()
    expected_index = next(line.split()[0] for line in digest_section if line.endswith(" "+PACKAGE_INDEX))
    download(f"{UBUNTU}/dists/focal/{PACKAGE_INDEX}",index)
    if file_digest(index)!=expected_index:
        raise ValueError("Signed Ubuntu index metadata hash mismatch")
    with lzma.open(index,"rt") as metadata:
        for paragraph in metadata.read().split("\n\n"):
            if f"Filename: {LIBNUMA}\n" in paragraph:
                expected=next(s.split()[1] for s in paragraph.splitlines() if s.startswith("SHA256: "))
                break
        else:
            raise ValueError("Cannot find focal libnuma1 in the signed archive")
    download(f"{UBUNTU}/{LIBNUMA}",deb)
    if file_digest(deb)!=expected:
        raise ValueError("Private libnuma package differs from Ubuntu archive metadata")
    stage=ROOT/"ubuntu-focal"
    stage.mkdir(exist_ok=True)
    subprocess.run(["dpkg-deb","--extract",str(deb),str(stage)],check=True)
    shutil.copyfile(deb,stage/deb.name)
    save_json(out/"libnuma.json",dict(index_sha256=expected_index,package_sha256=expected,
                                     release_uri=f"{UBUNTU}/dists/focal/InRelease",package=LIBNUMA))


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    work=Path("/tmp/rom-spec-icml-next-sglang")
    work.mkdir(exist_ok=True,mode=0o700)
    if work.stat().st_uid!=os.geteuid() or work.is_symlink():
        raise ValueError("Unexpected owner for the private serving work directory")
    report=json.loads(RETRY.read_text())
    checks=verify_report(report)
    links=work/"wheelhouse"
    links.mkdir(exist_ok=True)
    archived=ROOT/"wheelhouse"
    archived.mkdir(exist_ok=True)
    for install in report["install"]:
        src_url=install["download_info"]["url"]
        name=unquote(Path(urlparse(src_url).path).name)
        verify=install["download_info"]["archive_info"]["hashes"]["sha256"]
        local=links/name
        if not local.exists():
            # Reuse a complete wheel still present from the stalled shared-filesystem install.
            candidates=sorted(Path("assets/tmp").glob(f"pip-unpack-*/{name}"))
            if candidates:
                shutil.copyfile(candidates[0],local)
            else:
                download(src_url,local)
        if file_digest(local)!=verify:
            raise ValueError(f"SHA256 mismatch while recovering {name}")
        if not (archived/name).exists():
            shutil.copyfile(local,archived/name)
    staging=work/"verified-deps"
    staging.mkdir(exist_ok=True)
    local_env={**os.environ,"TMPDIR":str(work),"PIP_CACHE_DIR":str(work/"cache")}
    subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--no-compile",
                    "--find-links",str(links),"--target",str(staging),*MODULES],env=local_env,check=True)
    artifact=dict(artifact_root=str(staging),pinned=list(MODULES),pypi_sha256=checks,
                  wheelhouse=str(archived.resolve()),recovered_from=str(RETRY))
    save_json(out/"dependencies.json",artifact)
    save_json(ROOT/"deps-local.json",artifact)
    stage_numa(out,work)


if __name__=="__main__":
    main()

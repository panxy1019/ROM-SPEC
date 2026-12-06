"""Stage a signed CUDA 12.6 compiler under node-local scratch without running package scripts."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess

from benchmarks.next_sglang_localdeps import download
from benchmarks.paired_rom import file_digest, save_json

REPO="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64"
FINGERPRINT="EB693B3035CD5710E231E123A4B469963BF863CC"
VERSIONS={
    "cuda-nvcc-12-6":"12.6.85-1",
    "cuda-crt-12-6":"12.6.85-1",
    "cuda-nvvm-12-6":"12.6.85-1",
    "cuda-cudart-12-6":"12.6.77-1",
    "cuda-cudart-dev-12-6":"12.6.77-1",
    "cuda-driver-dev-12-6":"12.6.77-1",
    "cuda-cccl-12-6":"12.6.77-1",
}


def signed_manifest(work):
    release,index,key=(work/x for x in ("InRelease","Packages.gz","3bf863cc.pub"))
    download(f"{REPO}/InRelease",release)
    download(f"{REPO}/3bf863cc.pub",key)
    gpg=work/"gpg"
    gpg.mkdir(exist_ok=True,mode=0o700)
    show=["gpg","--batch","--homedir",str(gpg)]
    inspected=subprocess.check_output([*show,"--with-colons","--show-keys",str(key)],text=True)
    if FINGERPRINT not in {l.split(":")[9] for l in inspected.splitlines() if l.startswith("fpr:")}:
        raise ValueError("Public NVIDIA repository signing fingerprint differs")
    keyring=work/"keyring.gpg"
    if not keyring.exists():
        subprocess.run([*show,"--dearmor","-o",str(keyring),str(key)],check=True)
    subprocess.run(["gpgv","--homedir",str(gpg),"--keyring",str(keyring),str(release)],check=True)
    expected=next(line.split()[0] for line in
                  release.read_text().split("SHA256:\n",1)[1].splitlines() if line.endswith(" Packages.gz"))
    download(f"{REPO}/Packages.gz",index)
    if file_digest(index)!=expected:
        raise ValueError("NVIDIA package index hash differs from signed release")
    packages={}
    with gzip.open(index,"rt") as src:
        for paragraph in src.read().split("\n\n"):
            fields=dict(l.split(": ",1) for l in paragraph.splitlines() if ": " in l and not l.startswith(" "))
            name=fields.get("Package")
            if fields.get("Version") == VERSIONS.get(name) and name in VERSIONS:
                packages[name]=fields
    if packages.keys()!=VERSIONS.keys():
        raise ValueError("A known CUDA 12.6 package disappeared from the signed index")
    return packages,expected


def stage_package(pkg,work):
    name=Path(pkg["Filename"]).name
    location=work/name
    download(f"{REPO}/{name}",location)
    if location.stat().st_size!=int(pkg["Size"]) or file_digest(location)!=pkg["SHA256"]:
        raise ValueError(f"Cannot verify package {name}")
    return location


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    work=Path("/tmp/rom-spec-icml-next-sglang/cuda-focal")
    work.mkdir(parents=True,exist_ok=True,mode=0o700)
    if work.stat().st_uid!=os.geteuid() or work.is_symlink():
        raise ValueError("Unexpected owner for the private CUDA stage directory")
    repo,expected=signed_manifest(work)
    disk=work/"toolkit"
    disk.mkdir(exist_ok=True)
    archive=Path("assets/serving/sglang-v0.5.12/cuda-packages")
    archive.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fetched in pool.map(lambda entry:stage_package(entry,work),repo.values()):
            if not (archive/fetched.name).exists():
                shutil.copyfile(fetched,archive/fetched.name)
            subprocess.run(["dpkg-deb","--extract",str(fetched),str(disk)],check=True)
    cuda=disk/"usr/local/cuda-12.6"
    for link,relative in (("include","targets/x86_64-linux/include"),("lib64","targets/x86_64-linux/lib")):
        path=cuda/link
        if not path.exists() and not path.is_symlink():
            path.symlink_to(relative,target_is_directory=True)
    version=subprocess.check_output([str(cuda/"bin/nvcc"),"--version"],text=True)
    src=work/"sm86.cu"
    src.write_text("#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n__global__ void probe(__nv_bfloat16* o) { o[0] = __float2bfloat16(1.0f); }\n")
    subprocess.run([str(cuda/"bin/nvcc"),"-arch=sm_86","-c",str(src),"-o",str(work/"sm86.o")],check=True)
    receipt=dict(cuda_home=str(cuda),nvcc_version=version,public_key_fingerprint=FINGERPRINT,
                 signed_index_sha256=expected,packages={n:dict(version=entry["Version"],filename=entry["Filename"],
                     sha256=entry["SHA256"]) for n,entry in repo.items()},sm86_test_object_sha256=file_digest(work/"sm86.o"))
    save_json(out/"toolchain.json",receipt)
    (work/"verified.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(version,flush=True)


if __name__=="__main__":
    main()

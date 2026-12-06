"""Stage Focal's C++20 host compiler and smoke-check it without system changes."""
from concurrent.futures import ThreadPoolExecutor
import lzma
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from benchmarks.next_sglang_localdeps import UBUNTU, download
from benchmarks.paired_rom import file_digest, save_json

ROOT=Path("/tmp/rom-spec-icml-next-sglang")
VERSION="10.5.0-1ubuntu1~20.04"
INDEXES={
    ("focal-updates","main"): {"gcc-10-base":VERSION,"libgcc-10-dev":VERSION},
    ("focal-updates","universe"): {"gcc-10":VERSION,"g++-10":VERSION,"cpp-10":VERSION,"libstdc++-10-dev":VERSION},
    ("focal","main"): {"libisl22":None},
}


def signed_packages(release,component,names,work):
    dest=work/release
    dest.mkdir(exist_ok=True)
    signature=dest/"InRelease"
    relative=f"{component}/binary-amd64/Packages.xz"
    index=dest/f"{component}-Packages.xz"
    uri=f"{UBUNTU}/dists/{release}"
    download(f"{uri}/InRelease",signature)
    subprocess.run(["gpgv","--keyring","/usr/share/keyrings/ubuntu-archive-keyring.gpg",str(signature)],check=True)
    sha=next(line.split()[0] for line in signature.read_text().split("SHA256:\n",1)[1].splitlines()
             if line.endswith(" "+relative))
    download(f"{uri}/{relative}",index)
    if file_digest(index)!=sha:
        raise ValueError("The Ubuntu compiler index differs from signed metadata")
    found={}
    with lzma.open(index,"rt") as fh:
        for block in fh.read().split("\n\n"):
            x=dict(line.split(": ",1) for line in block.splitlines() if ": " in line and not line.startswith(" "))
            n=x.get("Package")
            if n in names and names[n] in (None,x.get("Version")):
                if n in found:
                    raise ValueError(f"Ambiguous apt version for {n}")
                found[n]=x
    if set(found)!=set(names):
        raise ValueError(f"Missing a Focal GCC dependency in {relative}")
    return found,sha


def fetch(work,info):
    dest=work/Path(info["Filename"]).name
    download(f"{UBUNTU}/{info['Filename']}",dest)
    if file_digest(dest)!=info["SHA256"] or dest.stat().st_size!=int(info["Size"]):
        raise ValueError(f"Package {dest.name} hash/size mismatch")
    return dest


def wrapper(path, compiler, libraries):
    content=f"""#!/bin/sh
export LD_LIBRARY_PATH={shlex.quote(str(libraries))}\${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}
exec {shlex.quote(str(compiler))} "$@"
""".replace("\\$", "$")
    path.write_text(content)
    path.chmod(0o755)


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    work=ROOT/"gcc-focal"
    work.mkdir(exist_ok=True,mode=0o700)
    if work.stat().st_uid!=os.geteuid() or work.is_symlink():
        raise ValueError("Unexpected owner for GCC staging folder")
    tree=work/"compiler"
    tree.mkdir(exist_ok=True)
    artifacts=Path("assets/serving/sglang-v0.5.12/gcc-packages")
    artifacts.mkdir(exist_ok=True)
    index_receipt={}
    packages={}
    for (release,component),names in INDEXES.items():
        found,sha=signed_packages(release,component,names,work)
        packages.update(found)
        index_receipt[f"{release}/{component}"]=sha
    with ThreadPoolExecutor(max_workers=4) as pool:
        for f in pool.map(lambda info:fetch(work,info),packages.values()):
            if not (artifacts/f.name).exists():
                shutil.copyfile(f,artifacts/f.name)
            subprocess.run(["dpkg-deb","--extract",str(f),str(tree)],check=True)
    tools=ROOT/"build-tools"
    tools.mkdir(exist_ok=True)
    for name,target in (("g++","g++-10"),("c++","g++-10"),("gcc","gcc-10"),("cc","gcc-10")):
        wrapper(tools/name,tree/"usr/bin"/target,tree/"usr/lib/x86_64-linux-gnu")
    binary=subprocess.check_output([str(tools/"c++"),"--version"],text=True).splitlines()[0]
    probe=work/"concepts.cc"
    probe.write_text("#include <concepts>\nstatic_assert(std::integral<int>);\nint main(){ return 0; }\n")
    executable=work/"concepts_test"
    subprocess.run([str(tools/"c++"),"-std=c++20",str(probe),"-o",str(executable)],check=True)
    subprocess.run([str(executable)],check=True)
    result=dict(compiler=binary,bin_dir=str(tools),signed_index_digests=index_receipt,
                packages={name:dict(sha256=v["SHA256"],filename=v["Filename"],version=v["Version"])
                          for name,v in packages.items()},concept_probe_sha256=file_digest(executable))
    save_json(out/"host_compiler.json",result)
    print(binary,flush=True)


if __name__=="__main__":
    main()

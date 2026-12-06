"""Stage official draft teachers from an exact-byte public mirror on the auxiliary host."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parent
PIN={
    "dspark_qwen3_8b_block7":("03326e5043815da1f81b109078b2889737c26017",
                              "5c922d1f96c8d18dbdf005c40ea99878d9133d70eaa3be4bd1077ee5f2afc1e5",4742170330),
    "eagle3_qwen3_8b_ttt7":("f6485ba8d21e11942958617dbe7e71b467f38f38",
                            "3f74680b5dffaa2f954a06e43c92139305f5ccaa71934707ca5a87c172625615",3093334184),
}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def stage(item):
    name,(revision,canonical,size)=item
    repo=f"deepseek-ai/{name}"
    info=f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=false"
    with urlopen(info,timeout=30) as response:
        listing=json.load(response)["Data"]["Files"]
    wanted={r["Path"]:r for r in listing if r["Path"] in {"config.json","model.safetensors"}}
    if set(wanted)!={"config.json","model.safetensors"} or (
        wanted["model.safetensors"]["Sha256"],wanted["model.safetensors"]["Size"])!=(canonical,size):
        raise ValueError(f"Auxiliary mirror does not match the pinned publisher checkpoint: {name}")
    folder=ROOT/name
    folder.mkdir(exist_ok=True)
    staged={}
    for filename,r in sorted(wanted.items()):
        path=folder/filename
        checksum=r["Sha256"]
        if not path.exists():
            part=path.with_suffix(path.suffix+".part")
            url=f"https://modelscope.cn/models/{repo}/resolve/master/{filename}"
            subprocess.run(["curl","-fsSL","--retry","3","--retry-delay","2","--connect-timeout","12",
                            "--speed-time","60","--speed-limit","16384","--continue-at","-",
                            "--output",str(part),url],check=True)
            if part.stat().st_size!=r["Size"] or digest(part)!=checksum:
                raise ValueError(f"Publisher mismatch {name}/{filename}")
            part.replace(path)
        if path.stat().st_size!=r["Size"] or digest(path)!=checksum:
            raise ValueError(f"Retained publisher file mismatch {name}/{filename}")
        staged[filename]=dict(sha256=checksum,size=r["Size"])
        print(name,filename,checksum,flush=True)
    return name,dict(source=info,canonical_hf_revision=revision,files=staged)

def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        result=dict(pool.map(stage,PIN.items()))
    (ROOT/"official_teacher_aux_receipt.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

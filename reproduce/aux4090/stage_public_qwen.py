"""Stage official public weights independently on the auxiliary 4090."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parent
target=root/"Qwen3-8B"
target.mkdir(exist_ok=True)
base="https://modelscope.cn/models/Qwen/Qwen3-8B/resolve/master"
metadata=json.loads((root/"public_model_files.json").read_text())["Data"]["Files"]

def digest(path):
    with path.open("rb") as source:
        measure=sha256()
        for block in iter(lambda:source.read(8*1024*1024),b""):
            measure.update(block)
        return measure.hexdigest()

def transfer(record):
    name=record["Path"]
    if Path(name).name!=name:
        raise ValueError(f"Unsafe mirror artifact name: {name}")
    checksum=record["Sha256"]
    size=record["Size"]
    if len(checksum)!=64:
        raise ValueError(f"Unattested artifact {name}")
    path=target/name
    part=target/(name+".part")
    if not path.exists():
        cached=root/(name+".modelscope")
        if cached.is_file() and cached.stat().st_size==size and digest(cached)==checksum:
            part.write_bytes(cached.read_bytes())
        else:
            subprocess.run(["curl","-fSL","--retry","3","--retry-delay","2",
                            "--connect-timeout","12","--speed-time","60","--speed-limit","16384",
                            "--continue-at","-","--output",str(part),f"{base}/{name}"],check=True)
        if part.stat().st_size!=size or digest(part)!=checksum:
            raise ValueError(f"Mirror shard bytes did not match the publisher digest: {name}")
        part.replace(path)
    if path.stat().st_size!=size or digest(path)!=checksum:
        raise ValueError(f"Retained artifact content changed: {name}")
    print("Verified",name,size,checksum,flush=True)
    return name,{"sha256":checksum,"bytes":size,"revision":record["Revision"]}

items={"config.json","generation_config.json","merges.txt","model.safetensors.index.json","tokenizer.json",
       "tokenizer_config.json","vocab.json","chat_template.jinja"}
wanted=[row for row in metadata if row["Path"] in items or row["Path"].endswith(".safetensors")]
if sum(row["Path"].endswith(".safetensors") for row in wanted)!=5:
    raise ValueError("Expected the publisher's five Qwen3-8B weight shards")
fixed={"config.json":"f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
       "model.safetensors.index.json":"f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
       "tokenizer.json":"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"}
if {r["Path"]:r["Sha256"] for r in wanted if r["Path"] in fixed}!=fixed:
    raise ValueError("Source config, index or vocabulary differ from the pinned A40 metadata")
with ThreadPoolExecutor(max_workers=2) as pool:
    receipts=dict(pool.map(transfer,wanted))
report={"official_source":base,"artifacts":receipts,
        "scope":"Downloaded from the public mirror directly on the auxiliary host. Training data and main cluster checkpoints were not copied."}
(root/"qwen_public_receipt.pending.json").write_text(json.dumps(report,indent=2))
(root/"qwen_public_receipt.pending.json").replace(root/"qwen_public_receipt.json")

"""Record the original target file hashes for independently retrieved official weights."""

import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.corpus import TARGET


def main():
    source=json.loads((TARGET/"model.safetensors.index.json").read_text(encoding="utf-8"))
    keys=set(source["weight_map"].values())|{"config.json","model.safetensors.index.json","generation_config.json",
                                          "tokenizer.json","tokenizer_config.json"}
    files={}
    for name in sorted(keys):
        path=TARGET/name
        files[name]=dict(bytes=path.stat().st_size,sha256=file_digest(path))
        print(name,files[name],flush=True)
    save_json(Path(os.environ["ROM_NEXT_RUN"])/"pinned_target.json",dict(target=str(TARGET),files=files))


if __name__=="__main__":
    main()

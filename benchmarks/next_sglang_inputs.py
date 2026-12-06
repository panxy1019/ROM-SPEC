"""Freeze reusable token inputs for both the staggered pilot and open-loop study."""
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json, sha256

MODEL=Path("models/Qwen3-8B")
PANEL=Path("results/raw/E3-Q8-development-split-001/development_cohort.json")

SLOTS=((0,0.00,64),(32,0.06,21),(1,0.12,48),(33,0.40,13),(2,0.50,32),(34,0.70,29))


def main():
    from tokenizers import Tokenizer
    p=json.loads(PANEL.read_text())
    chosen=p["selected"]
    if sha256(json.dumps(chosen,sort_keys=True).encode())!=p["selection_sha256"] or len(chosen)!=64:
        raise ValueError("Frozen development cohort changed")
    tok=Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    rows=[]
    for pos,r in enumerate(chosen):
        raw=tok.encode(r["prompt"],add_special_tokens=False).ids
        if sha256(json.dumps(raw,separators=(",",":")).encode())!=r["raw_token_sequence_sha256"]:
            raise ValueError(f"Tokenization drift for {r['id']}")
        rows.append(dict(id=r["id"],row=pos,input_ids=tok.encode(r["prompt"],add_special_tokens=True).ids))
    arrivals=[dict(id=f"smoke-{slot}",prompt_row=slot,planned_s=arrival,output_length=length,
                   input_ids=rows[slot]["input_ids"]) for slot,arrival,length in SLOTS]
    out=Path(os.environ["ROM_NEXT_RUN"])
    original=Path("results/raw/E1-Q8-sglang-native-smoke-001/smoke_protocol.json")
    if json.loads(original.read_text())["arrivals"]!=arrivals:
        raise ValueError("Compiled input list is not identical to the original HF pilot")
    save_json(out/"workload.json",dict(panel_sha256=file_digest(PANEL),slots=arrivals,prompts=rows,
                                       original_smoke_sha256=file_digest(original),
                                       tokenizer_sha256=file_digest(MODEL/"tokenizer.json")))
    print(f"Verified {len(rows)} prompt token hashes and six original arrivals",flush=True)


if __name__=="__main__":
    main()

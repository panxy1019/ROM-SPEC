"""Audit paired fixed output horizons and input-context control runs."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import file_digest, save_json


RAW=Path("results/raw")


def read(phase,family,choice,selection_sha):
    root=RAW/f"P2-R3-{phase}-{family}-001"
    src=root/"long_results.json"
    data=json.loads(src.read_text())
    p=data["protocol"]
    if (root/"status").read_text().strip()!="passed" or file_digest(root/"server.log")!=data["log_sha256"]:
        raise ValueError(f"Long-horizon run is incomplete or altered at {root}")
    if (p["source"]!=choice["selected"][family] or p["frozen_selection_sha256"]!=selection_sha
            or p["source_fingerprints"]!=choice["deployment_fingerprints"][family]):
        raise ValueError(f"Long run changed the selected decoding path at {root}")
    cells={}
    for a in data["cells"]:
        key=(a["width"],a["horizon"],a["controlled_context"],a["repetition"])
        if key in cells:
            raise ValueError("Repeated fixed-shape comparison")
        cells[key]=a
    return cells,p,dict(source=str(src),sha256=file_digest(src))


def measure(phase,choice,selection_sha):
    dflash,p0,r0=read(phase,"dflash",choice,selection_sha)
    rom,p1,r1=read(phase,"rom",choice,selection_sha)
    names=("max_context","horizons","ingress_widths","inputs_sha256","input_context_sweep")
    if dflash.keys()!=rom.keys() or any(p0[k]!=p1[k] for k in names):
        raise ValueError(f"{phase} runs have different data shapes or context budgets")
    panels={}
    for coords,reference in dflash.items():
        arm=rom[coords]
        if arm["input_and_length"]!=reference["input_and_length"] or arm["output_tokens"]!=reference["output_tokens"]:
            raise ValueError(f"Mismatched prompt or fixed token budget at {coords}")
        count=0
        for a,b in zip(arm["rows"],reference["rows"],strict=True):
            input_len=len(a["output_ids"])
            if input_len!=coords[1] or len(b["output_ids"])!=input_len:
                raise ValueError(f"Actual output length is incorrect at {coords}")
            if a["meta_info"]["id"]!=b["meta_info"]["id"]:
                raise ValueError(f"Request order differs at {coords}")
            count+=a["output_ids"]==b["output_ids"]
        panels.setdefault(coords[:3],[]).append(dict(repetition=coords[-1],exact=count,
            raw_rom=arm["raw_tokens_s"],raw_dflash=reference["raw_tokens_s"],ratio=arm["raw_tokens_s"]/reference["raw_tokens_s"],
            realized_rom=arm["realized_u"],realized_dflash=reference["realized_u"],
            peak_rom=arm["peak_nvml_used_bytes"],peak_dflash=reference["peak_nvml_used_bytes"]))
    result=[]
    for (width,horizon,context),cells in sorted(panels.items()):
        result.append(dict(width=width,horizon=horizon,context=context,groups=len(cells),
            samples=cells,mean_exact=sum(x["exact"] for x in cells)/(width*len(cells)),
            **{m:median(x[m] for x in cells) for m in ("raw_rom","raw_dflash","ratio","realized_rom","realized_dflash")}))
    return dict(phase=phase,measurements=result,receipts=[r0,r1],resource_context_cap=p0["max_context"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection",type=Path)
    args=p.parse_args()
    sel=json.loads(args.selection.read_text())
    sha=file_digest(args.selection)
    data=[measure(phase,sel,sha) for phase in ("long","context")]
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"length_evidence.json",dict(selection_sha256=sha,measurements=data))
    lines=["# Controlled length and input-context serving","",
           "The two selected Qwen3-8B deployments use exactly the same prompts and physical GPU resource limits. "
           "Each row has two atomic ingress groups. Throughput includes prefill and output drain. "
           "The controlled contexts repeat the original prompt tokens to the specified length.","",
           "| Experiment | B | Context | Fixed output | ROM tok/s | DFlash tok/s | Paired ratio | Realized u ROM / control | Exact seq |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for q in data:
        for x in q["measurements"]:
            c=x["context"] or "Original"
            lines.append(f"| {q['phase']} | {x['width']} | {c} | {x['horizon']} | {x['raw_rom']:.2f} | "
                         f"{x['raw_dflash']:.2f} | {x['ratio']:.3f} | {x['realized_rom']:.3f} / {x['realized_dflash']:.3f} | "
                         f"{x['mean_exact']:.1%} |")
    lines.extend(["","The length controls use fixed outputs with EOS ignored. NVML peaks and raw input/output token lists are kept in the measurements. The open-loop throughput and SLO claims use independent natural requests.", ""])
    (out/"long_horizon_context_report.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()

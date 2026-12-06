"""Render the serving supplement tables from a sealed development aggregate."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json


LABELS = {
    "native": "Native",
    "eagle3": "EAGLE-3",
    "dflash": "DFlash",
    "rom8": "ROM-8",
    "rom16": "ROM-16",
    "rom28": "ROM-28",
}


def render(dataset, footprint):
    cells = dataset["cells"]
    rates = sorted({row["request_rate"] for row in cells})
    modes = [method for method in LABELS if method in dataset["files"]]
    table = {(row["mode"], row["request_rate"]): row for row in cells}
    if len(rates) != 3 or len(table) != len(modes) * len(rates):
        raise ValueError("The supplement needs the complete three-rate serving matrix")
    cap_labels = " & ".join(f"{r:.2f}" for r in rates)
    result = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"& \multicolumn{3}{c}{SLO goodput (tokens/s)} & \multicolumn{3}{c}{P95 TTFT (s)}\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        fr"Method & {cap_labels} & {cap_labels}\\",
        r"\midrule",
    ]
    for mode in modes:
        values = [table[mode, rate]["median"] for rate in rates]
        goodput = [f"{metrics['goodput_tokens_s']:.1f}" for metrics in values]
        latency = [f"{metrics['ttft_p95_s']:.3f}" for metrics in values]
        result.append(" & ".join([LABELS[mode], *goodput, *latency]) + r"\\")
    result.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Three arrival rates in requests per second on the common eager",
        r"engine. Every entry is a median across three paired development traces.}",
        r"\label{tab:serving-rates}",
        r"\end{table}",
        r"",
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & Tokens/s & Draft MiB & $\bar a$ & $\tau$ & $u$ & Exact\\",
        r"\midrule",
    ])
    mib = 1024**2
    sizes = {mode: item["file_bytes"]/mib for mode,item in footprint["external"].items()}
    for mode in modes:
        high = table[mode, rates[-1]]
        if mode == "native":
            size = 0.
        elif mode.startswith("rom"):
            size = footprint["rom_file_bytes"]/mib
        else:
            size = sizes[mode]
        active = [f"{high[m]:.3f}" if high[m] is not None else "--"
                  for m in ("accepted_per_sequence_pass","nominal_tau","realized_u")]
        exact = sum(table[mode, rate]["exact_sequences"] for rate in rates)
        n = sum(table[mode, rate]["paired_requests"] for rate in rates)
        result.append(" & ".join([LABELS[mode], f"{high['median']['tokens_s']:.1f}",
                                  f"{size:.2f}", *active, f"{exact}/{n}"]) + r"\\")
    result.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Throughput and active-sequence counters at the highest rate.",
        r"Draft MiB counts the incremental serialized checkpoint bytes. Exact",
        r"sequence totals pool all three rates against native.}",
        r"\label{tab:serving-counters}",
        r"\end{table}",
        "",
    ])
    return "\n".join(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison",type=Path)
    parser.add_argument("footprint",type=Path)
    args=parser.parse_args()
    results=json.loads(args.comparison.read_text())
    receipt=json.loads(args.comparison.with_name("report_manifest.json").read_text())
    aggregate_digest=file_digest(args.comparison)
    if aggregate_digest!=receipt["artifacts"][args.comparison.name]:
        raise ValueError("The aggregate differs from the sealed comparison receipt")
    out=Path(os.environ["ROM_NEXT_RUN"])
    table=out/"serving_tables.tex"
    table.write_text(render(results,json.loads(args.footprint.read_text())),encoding="utf-8")
    save_json(out/"serving_tables_receipt.json",dict(
        aggregate_sha256=aggregate_digest,footprint_sha256=file_digest(args.footprint),
        latex_sha256=file_digest(table)))
    print("Serving tables rendered from the verified matrix.",flush=True)


if __name__=="__main__":
    main()

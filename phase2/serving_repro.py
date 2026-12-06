"""Decompose matched service goodput into raw delivery and SLO-qualified token shares."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import file_digest, save_json


TTFT_SLO = 1.
TPOT_SLO = .08
MODES = ("native", "eagle3", "dflash", "rom8", "rom16", "rom28")


def measure(record):
    requests = record["rows"]
    totals = dict(ok=0, ttft=0, tpot=0, both=0)
    counts = dict(ok=0, ttft=0, tpot=0, both=0)
    for row in requests:
        time_to_first_ok = row["ttft_s"] <= TTFT_SLO
        time_per_token_ok = row["tpot_s"] <= TPOT_SLO
        key = "ok" if time_to_first_ok and time_per_token_ok else (
            "tpot" if time_to_first_ok else "ttft" if time_per_token_ok else "both"
        )
        totals[key] += len(row["output_ids"])
        counts[key] += 1
        if row["slo"] != (key=="ok"):
            raise ValueError("A stored SLO outcome used a different endpoint")
    stats = record["stats"]
    if stats["requests"] != sum(counts.values()) or sum(totals.values()) != stats["generated_tokens"]:
        raise ValueError("A stored trace omitted requests or generated tokens")
    raw = sum(totals.values())/stats["seconds"]
    goodput = totals["ok"]/stats["seconds"]
    if not math.isclose(raw, stats["tokens_s"]) or not math.isclose(goodput, stats["goodput_tokens_s"]):
        raise ValueError("Raw and SLO-qualified throughput fail independent recomputation")
    return dict(raw_tokens_s=raw, slo_tokens_s=goodput, slo_token_fraction=goodput/raw,
                seconds=stats["seconds"], by_reason_tokens=totals, by_reason_requests=counts,
                ttft_p95_s=stats["ttft_p95_s"], tpot_p95_s=stats["tpot_p95_s"],
                max_dispatch_lag_s=stats["max_dispatch_lag_s"])


def results(path, digest):
    if file_digest(path)!=digest:
        raise ValueError(f"Load fingerprint differs: {path}")
    data=json.loads(path.read_text())
    return data["protocol"]["trace_sha256"], {row["trace"]:dict(rate=row["requested_rate"],**measure(row))
                                               for row in data["results"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate_run")
    args=parser.parse_args()
    raw=Path("results/raw")
    old=json.loads((raw/"E2-Q8-openloop-eager-width-report-001/report_manifest.json").read_text())
    new=json.loads((raw/args.aggregate_run/"report_manifest.json").read_text())
    receipt={}
    shared_digest=set()
    for arm in MODES:
        older,newer=old["files"][arm],new["files"][arm]
        frozen,active=tuple(results(raw/r["run"]/"load_results.json",r["sha256"]) for r in (older,newer))
        shared_digest.update((frozen[0],active[0]))
        if frozen[1].keys()!=active[1].keys():
            raise ValueError(f"Missing historical or current trace for {arm}")
        receipt[arm]=dict(original=frozen[1], rerun=active[1])
    if len(shared_digest)!=1:
        raise ValueError("Eager reruns and the original arms must share one exact trace digest")

    pairs=[]
    for trace, baseline in receipt["dflash"]["rerun"].items():
        for arm in ("rom8","rom16","rom28","native","eagle3"):
            current=receipt[arm]["rerun"][trace]
            raw_ratio=current["raw_tokens_s"]/baseline["raw_tokens_s"]
            then=baseline["slo_token_fraction"]
            share=current["slo_token_fraction"]/then if then else None
            ratio=raw_ratio*share if share is not None else None
            pairs.append(dict(trace=trace,rate=baseline["rate"],arm=arm,control="dflash",
                              raw_ratio=raw_ratio,slo_share_ratio=share,slo_ratio=ratio,
                              log_raw=math.log(raw_ratio),log_slo_share=math.log(share) if share else None))
    rows=[]
    for arm in MODES:
        for rate in sorted({m["rate"] for m in receipt[arm]["rerun"].values()}):
            ref=receipt[arm]["original"]
            now=receipt[arm]["rerun"]
            traces=[t for t,v in now.items() if v["rate"]==rate]
            pair=[v for v in pairs if v["arm"]==arm and v["rate"]==rate]
            med=lambda f:median(f(t) for t in traces)
            rows.append(dict(arm=arm,rate=rate,trace_count=len(traces),
                             raw_median=med(lambda t:now[t]["raw_tokens_s"]),
                             goodput_median=med(lambda t:now[t]["slo_tokens_s"]),
                             goodput_previous=med(lambda t:ref[t]["slo_tokens_s"]),
                             paired_raw_change=med(lambda t:now[t]["raw_tokens_s"]/ref[t]["raw_tokens_s"]-1),
                             paired_ttft_only_token_share=med(lambda t:now[t]["by_reason_tokens"]["ttft"] /
                                                                  sum(now[t]["by_reason_tokens"].values())),
                             paired_tpot_only_token_share=med(lambda t:now[t]["by_reason_tokens"]["tpot"] /
                                                                  sum(now[t]["by_reason_tokens"].values())),
                             median_ratio_to_dflash=median(v["slo_ratio"] for v in pair) if pair else 1.,
                             median_raw_ratio_to_dflash=median(v["raw_ratio"] for v in pair) if pair else 1.,
                             median_slo_share_ratio_to_dflash=median(v["slo_share_ratio"] for v in pair) if pair else 1.))

    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"replay_decomposition.json", dict(trace_sha256=next(iter(shared_digest)), summary=rows,
              paired_trace_decomposition=pairs, original_and_rerun=receipt,
              scope="Within each trace, goodput = delivered token throughput × SLO-qualified token share. "
                    "The decomposition is an accounting identity. TTFT misses do not explain mechanism without iteration and queue traces."))
    text=["# Phase II 共同 eager 同流量回归","",
          "| 路径 | 请求/s | 原 goodput | 复跑 raw | 复跑 goodput | 配对 raw 变化 | vs DFlash goodput |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"| {r['arm']} | {r['rate']:.3f} | {r['goodput_previous']:.2f} | {r['raw_median']:.2f} "
                    f"| {r['goodput_median']:.2f} | {r['paired_raw_change']:+.2%} | {r['median_ratio_to_dflash']:.3f} |")
    text.extend(["","每条轨迹的 goodput 等于实际发送输出吞吐乘以满足 SLO 的输出词元占比。"
                    "逐条记录单独保留超 TTFT、超 TPOT 和同时超标。"
                    "比值按完整轨迹配对，表中跨轨迹中位数的乘积无须等于 goodput 中位比。",""])
    (out/"serving_replay.md").write_text("\n".join(text),encoding="utf-8")
    print(f"Audited {2*len(MODES)*len(receipt['native']['rerun'])} historical and repeated trace records.",flush=True)


if __name__=="__main__":
    main()

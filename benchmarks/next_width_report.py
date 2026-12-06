"""Report the paired 16/28 fixed-trajectory allocation review from raw verified rounds."""
import json
import os
from pathlib import Path

import numpy as np

from benchmarks.next_width_oracle import review
from benchmarks.paired_rom import file_digest, save_json

ROOT=Path("results/raw/E6-Q8-width-oracle-002")
CONTROLS={"entropy":1,"margin":4}


def audited_delta(groups,b):
    controls=[name for name,width in CONTROLS.items() if width==b]
    if len(controls)!=1:
        raise ValueError("Unexpected batch size")
    name=controls[0]
    groups=[x for x in groups if x["batch"]==b]
    calc=[review(g) for g in groups]
    diff=np.array([x["ratio"]-x[name] for x in calc])
    passes=np.array([x["rounds"]*b for x in calc])
    r=np.random.default_rng(61409+b)
    strata=[]
    for source in sorted({x["source"] for x in groups}):
        chosen=[i for i,x in enumerate(groups) if x["source"]==source]
        strata.append(r.choice(chosen,size=(10000,len(chosen)),replace=True))
    draws=np.concatenate(strata,axis=1)
    ci=np.quantile(diff[draws].sum(axis=1)/passes[draws].sum(axis=1),[.025,.975])
    return dict(control=name,delta=float(diff.sum()/passes.sum()),ci95=ci.tolist())


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    source=ROOT/"rounds.json"
    summary=json.loads((ROOT/"summary.json").read_text())
    if summary["rounds_sha256"]!=file_digest(source):
        raise ValueError("Recorded rows changed since width study")
    rows=json.loads(source.read_text())
    report=[
        "# 等物理查询预算的宽度分配诊断","",
        "使用 Qwen3-8B 的冻结开发集 64 个提示，各生成 64 token。B=1 有 64 组，B=4 有 16 组。"
        "保留 wide pass 的祖先和目标 logits，重新计算保留前 16 个节点时能提交的 token。"
        "每组约三分之一轮可分配 28 槽，其余 16 槽。所有分配器遵循相同配额。","",
        "| B | 验证轮数 | 28 槽轮数 | 物理槽总数 | 哈希控制 | 最高观测普通信号 | 证书比值 | 事后 oracle |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    compared={}
    for c in summary["cells"]:
        b=c["batch"]
        v=c["arms"]
        per=lambda x:v[x]["commits_per_physical_row_pass"]
        strongest="entropy" if b==1 else "margin"
        if per(strongest)!=max(per(x) for x in ("entropy","margin","top1_prob")):
            raise ValueError("The selected descriptive best in the frozen result differs")
        compared[str(b)]=audited_delta(rows,b)
        report.append(f"| {b} | {c['rounds']:,} | {c['wide_reserved']} | {c['common_query_slots']:,} "
                      f"| {per('independent_budget'):.4f} | {per(strongest):.4f} ({strongest}) "
                      f"| {per('ratio'):.4f} | {per('observed_oracle'):.4f} |")
        compared[str(b)]["oracle_relative_over_hash"]=per("observed_oracle")/per("independent_budget")-1
        compared[str(b)]["oracle_relative_over_descriptive_best"]=per("observed_oracle")/per(strongest)-1
    report.extend(["","提交数以每物理行每 pass 为单位。上表的普通信号列是开发数据上观察到的最大值，后续验证需固定对应控制。","",
                  "| B | 比值减普通信号，配对差 [95% CI] | oracle 对哈希 | oracle 对普通信号 |",
                  "|---:|---:|---:|---:|"])
    for b,d in compared.items():
        lo,hi=d["ci95"]
        report.append(f"| {b} | {d['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                      f"| {100*d['oracle_relative_over_hash']:+.2f}% | {100*d['oracle_relative_over_descriptive_best']:+.2f}% |")
    report.extend(["","在固定参考轨迹上，证书比值相对普通信号的收益没有得到支持。"
                   "事后 oracle 在此配额内的提升不足 5%。"
                   "因此当前不扩展这条仅依赖根节点信号的调度路线。"
                   "结论适用于固定树、给定配额和相同 logits。真实服务会改变后续轨迹和开销，"
                   "仍需单独测量误差分配的成本与端到端收益。",""])
    (out/"width_oracle_results.md").write_text("\n".join(report))
    save_json(out/"report_manifest.json",dict(input_sha256=summary["rounds_sha256"],comparison=compared,
            report_sha256=file_digest(out/"width_oracle_results.md")))


if __name__=="__main__":
    main()

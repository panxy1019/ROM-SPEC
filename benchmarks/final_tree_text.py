"""Add the paired, cost-matched tree contrast to both manuscript drafts."""
import json
from pathlib import Path
from benchmarks import final_tree_table as tt

root=Path(__file__).resolve().parents[1]
p=root/"results/paper_artifacts"
matched=json.loads((root/"results/final-tree/matched.json").read_text())
assert matched["complete"] and matched["schedules"]
paragraphs=[
    "In a separate paired block we exchanged the measured width distributions between disjoint 16-prompt folds of each task. The uncertified drafter retained the rank router but used the donor schedule to cap and pad verification. This preserves the marginal graph-width budget while removing the connection between a prompt's error signal and its allotted width.",
    "在另一个配对区组中，我们交换每个任务内两组互不重叠的 16 条提示所产生的宽度分布。无证书对照继续使用相同的候选排序器，并在验证前按另一组提示给出的宽度进行截断与填充。这样可以保留近似相同的物理查询预算，同时移除当前问题的误差信号与宽度分配之间的联系。"]
for b in (1,4):
    rs=[tt.checked_records(matched,b,a) for a in ("dynamic","matched")]
    ix=tt.bootstrap_indices(rs[0],b)
    data=[tt.counter_rows(x) for x in rs]
    sm=[tt.summarize(x,b,64*32) for x in data]
    c=tt.paired_comparison(data[0],data[1],ix,b,64*32)
    wl,wr=[x["slots"] for x in sm]
    delta=c["accepted_delta"]
    lo,hi=c["accepted_ci"];sl,sh=c["speed_ci"]
    paragraphs[0]+=f" At B={b}, dynamic and donor-replay policies scheduled {wl:.3f} and {wr:.3f} physical slots per sequence-pass. Dynamic minus replay accepted {delta:+.4f} draft tokens per sequence-pass (paired 95% interval {lo:+.4f} to {hi:+.4f}). Its speedup was {c['speed']:.4f}× ({sl:.4f}–{sh:.4f})."
    paragraphs[1]+=f" B={b} 时，动态策略与异组宽度重放分别使用 {wl:.3f} 和 {wr:.3f} 个物理槽位。动态策略每序列轮接受量的配对差值为 {delta:+.4f}（95% 区间 {lo:+.4f} 至 {hi:+.4f}），速度比为 {c['speed']:.4f} 倍（{sl:.4f}–{sh:.4f}）。"
for name,mark,body in zip(("icml_methods_results.md","icml_methods_results_zh.md"),
    ("[Three-way and budget-matched measurements]","[消融 A 完整记录]"),paragraphs):
    path=p/name
    text=path.read_text()
    assert mark in text
    if body.split(". ")[0] not in text and body[:30] not in text:
        text=text.replace(mark,"\n\n"+body+" "+mark)
        path.write_text(text)
print(paragraphs[0])

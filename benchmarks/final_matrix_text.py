"""Insert verified cross-target numerical results in the English and Chinese drafts."""
import csv
import re
from pathlib import Path

P=Path(__file__).resolve().parents[1]/"results/paper_artifacts"
def table(rows):
    return {(r["model"],int(r.get("B",r.get("batch",0))),r.get("baseline",r.get("control"))):r for r in rows}
def attach(path,heading,text):
    old=path.read_text()
    if heading in old:
        start=old.index(heading)
        tail=old.find("\n## ",start+len(heading))
        old=old[:start].rstrip()+"\n\n"+(old[tail:].lstrip() if tail>=0 else "")
    path.write_text(old.rstrip()+"\n\n"+heading+"\n\n"+text.strip()+"\n")
def main():
    models=("Qwen3-8B","Llama-3.1-8B","Qwen3-14B")
    data=table(csv.DictReader((P/"final_graph_matrix.csv").open()))
    hf=table(csv.DictReader((P/"final_public_hf.csv").open()))
    assert len(data)==12 and len(hf)==18
    en=["To examine transfer without changing the meaning of the baseline, we held the measurement harness, 32-token budget, BF16 target, SDPA attention, and selection between 16 and 28 verification queries fixed. Llama-3.1-8B and Qwen3-14B used 32 distinct inputs at B=1 and 64 at B=4. The Qwen3-8B supplementary cohort comprised 8 and 16 inputs, respectively. All cohorts were balanced between tasks and began at the same offset. Each model used its own frozen drafter and model-specific certificate. The Llama model retained its previously chosen high-ratio cutoff of 160, whereas both Qwen models used 24. Thus the experiment measures transport of the scheduling design with target-specific fits. The two single-token controls in the first matrix use the same project verifier loop as ROM. The native graph captures the width-one backbone. The eager control allocates a static cache sized to the input and budget; the graph arms reserve 512 positions."]
    zh=["跨模型实验固定 32 个输出 token 的计时协议、BF16 目标权重、SDPA 注意力和 16/28 查询宽度选择器。Llama-3.1-8B 和 Qwen3-14B 的 B=1 与 B=4 分别采用 32、64 条不同提示；补充的 Qwen3-8B 行采用 8、16 条。各样本均从同一清单偏移量开始、两个任务各占一半。每个模型保留各自的冻结草稿器、证书和已定阈值，Llama 的经验尾部截断阈值为 160，两种 Qwen 为 24。因此本文检验的是调度设计在分模型拟合下的迁移表现。第一组结果使用相同验证循环，原生 CUDA 图仅捕获宽度一的目标主干。eager 的静态缓存依输入长度分配，图实现预留 512 个位置。"]
    for m in models:
        eg=[float(data[m,b,"eager"]["speedup"]) for b in (1,4)]
        gr=[float(data[m,b,"graph"]["speedup"]) for b in (1,4)]
        lo=[float(data[m,b,"graph"]["ci_lo"]) for b in (1,4)]
        hi=[float(data[m,b,"graph"]["ci_hi"]) for b in (1,4)]
        en.append(f"For {m}, median speedup over eager decode was {eg[0]:.3f}× at B=1 and {eg[1]:.3f}× at B=4. With width-one replay on the native path, the respective speedups were {gr[0]:.3f}× (95% prompt-group interval {lo[0]:.3f}–{hi[0]:.3f}) and {gr[1]:.3f}× ({lo[1]:.3f}–{hi[1]:.3f}).")
        zh.append(f"{m} 相对 eager 基线在 B=1 和 B=4 分别取得 {eg[0]:.3f} 倍和 {eg[1]:.3f} 倍配对中位加速。原生路径同样启用 CUDA 图后，两者分别为 {gr[0]:.3f} 倍（95% 按提示组自举区间 {lo[0]:.3f}–{hi[0]:.3f}）和 {gr[1]:.3f} 倍（{lo[1]:.3f}–{hi[1]:.3f}）。")
    en+=["We repeated the comparison using the public Hugging Face generation loop, with a shared ROM observation and three native arms for each group. For the graph control, only the singleton backbone call is replaced by a replay adapter. In both the default dynamic-cache eager control and the graph control, generation, token selection, output projection and stopping are handled by Transformers. The public API cohort contains 16 prompts and is distinct from the shared-verifier timing cohort. The two protocols therefore give complementary comparisons without identifying a pure loop-overhead effect."]
    zh+=["第二组对照直接调用 Hugging Face 的 model.generate()。其中默认 eager 使用动态缓存，CUDA 图对照使用相同公开生成循环，只将单步主干调用替换为重放适配器。第三个原生对照在相同静态缓存上 eager 执行，用来检查缓存配置。每个模型使用 16 条提示，每组运行共享一次 ROM 计时。由于它与第一组的提示样本不同，跨表相减不能单独估计 Python 循环开销。"]
    def vals(m,mode):
        return " / ".join(f"{float(hf[m,b,mode]['speedup']):.3f}×" for b in (1,4))
    brief=" · ".join(f"{m} {vals(m,'hf_eager')} (eager), {vals(m,'hf_graph')} (graph)" for m in models)
    en.append("The public API median speedups at B=1 / B=4 are "+brief+". The table reports throughput for each arm, the paired IQR, native graph replay counts and equality with static eager decode. [Shared-verifier matrix](final_graph_matrix.md) · [Public generation matrix](final_public_hf.md)")
    zh.append("按照 B=1 / B=4 的顺序，公开接口得到的中位加速为 "+brief+"。两组基线表均保留输入、批大小、分母和原始计时，以便将硬件与算法贡献分别检验。[共享验证循环](final_graph_matrix.md) · [公开生成接口](final_public_hf.md)")
    attach(P/"icml_methods_results.md","## 9. Cross-target speed under two generation interfaces","\n\n".join(en))
    attach(P/"icml_methods_results_zh.md","## 8　跨模型的配对吞吐与原生生成接口","\n\n".join(zh))
    for paper in ("icml_methods_results.md","icml_methods_results_zh.md"):
        draft=P/paper
        parts=re.split(r"(?m)(?=^## [0-9]+(?:\.|　))",draft.read_text())
        assert len(parts)>=9
        parts[1:]=sorted(parts[1:],key=lambda t:int(re.match(r"## ([0-9]+)",t).group(1)))
        draft.write_text("\n\n".join(x.rstrip() for x in parts)+"\n")
if __name__=="__main__":
    main()

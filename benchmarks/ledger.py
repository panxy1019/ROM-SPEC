"""Build the research ledger from saved measurements, preserving incomplete statuses."""
import json
from pathlib import Path
from datetime import datetime,timezone
root=Path(__file__).resolve().parents[1]
res=root/"results"
def save(p,s):
    tmp=p.with_suffix(p.suffix+".new")
    tmp.write_text(s)
    tmp.replace(p)
def main():
    records=[]
    lines=["# ROM-Spec experiment log","", "Measurements from the shared A40. A matched draft excludes the guaranteed anchor and the target correction. Performance uses paired wall times after warmup.",""]
    for p in sorted([*res.glob("*.json"),*res.glob("predeclared/paired*.json"),*res.glob("predeclared/quality*/scores*.json"),*res.glob("certified-tree/tree-*.json"),*res.glob("refined-quality/*/scores.json"),*res.glob("transfer-study/*/tree-*.json"),*res.glob("optional-attentive/paired-*.json"),*res.glob("paper_artifacts/gap_*/certificate_summary.json"),*res.glob("paper_artifacts/tree_certificate*/tree_certificate_summary.json"),*res.glob("paper_artifacts/tree_certificate*/tree_policy_selection.json")]):
        if p.name=="history.json":continue
        d=json.loads(p.read_text())
        entry={"file":str(p.relative_to(root))}
        if isinstance(d,dict) and isinstance(d.get("metrics"),list):
            entry["complete"]=d.get("complete",False)
            entry["measurements"]=[]
            for m in d["metrics"]:
                if "speedup" not in m:continue
                b=m["batch_size"];c=m["counters"]["rom"];v=max(c["verify_calls"]*b,1)
                a={"suite":m["dataset_or_suite"],"B":b,"speedup":m["speedup"],"matched_per_slot":c["matched_draft"]/v,"committed_per_slot":c["committed_by_verification"]/v,"equal_tokens":m["exact_tokens"],"tokens":m["generated_tokens"],"profile":m.get("profile")}
                entry["measurements"].append(a)
                if a["suite"] in ("gsm8k_humaneval","mt_bench"):
                    lines.append(f"- {p.stem}, {a['suite']}, B={b}: median {a['speedup']['median']:.3f}x; {a['matched_per_slot']:.3f} matched draft tokens per scheduled row/pass; {a['equal_tokens']}/{a['tokens']} equal tokens.")
        elif isinstance(d,dict) and "variants" in d:
            rows=d["variants"].get("exact_first",{}).get("heldout",[])
            entry["exact_prefix_counts"]=[r["exact_reference_prefix"] for r in rows]
            lines.append(f"- {p.stem}: held-out prefix counts by horizon {entry['exact_prefix_counts']}.")
        else:entry["results"]=d
        records.append(entry)
    lines+=["","## Diagnoses and refinements","",
    "Rank and basis sweeps tested whether trajectory reconstruction limited token prediction. Ridge-to-SwiGLU, MoE and EMA comparisons tested closure error. The known-anchor calibration gate showed zero extra approvals on held-out data. Numerical margin gates are heuristic and require target verification.",
    "Multi-step greedy-token supervision trades latent MSE against target prediction. Further tests increase the training bank, use prompt-local latent transitions and branch top-two proposals at several depths. Experiments with different policies and sample sizes remain distinct.",
    "Variable speculative windows and prompt-shortlist lengths exceeded the compilation cache. Fixed-size limits and masked vocabulary padding recovered the compiled pilot. The later tensor tree amortizes the host synchronization over each target call and records active and scheduled lane work.",
    "The pairwise logit-gap erosion estimator bounds the performance-relevant margin more directly than a full-vector norm. Calibration and held-out checks use separate problem groups. The later source replay confirms cases where B=4 target block logits differ despite a nonzero block margin. Task-score parity is the downstream losslessness criterion. Additional native tie-breaking experiments were withdrawn.",
    "The full downstream run freezes its model, policy and prompt configuration before scoring. Its study manifest and job chronology are in results/predeclared. Whole-problem calibration assumptions and finite-precision limits are in THEORY.md."]
    notes = root / "docs/refinement_notes.md"
    if notes.is_file():
        lines += ["", notes.read_text().strip()]
    for p in (res/"events.log",res/"predeclared/driver.log"):
        if p.exists():lines+=["","## "+p.name,"","\x60\x60\x60",p.read_text(),"\x60\x60\x60"]
    save(res/"history.json",json.dumps({"as_of":datetime.now(timezone.utc).isoformat(),"records":records},indent=2))
    save(root/"EXPERIMENT_LOG.md","\n".join(lines)+"\n")
if __name__=="__main__":main()

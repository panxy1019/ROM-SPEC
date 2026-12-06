"""Assemble the camera-ready evidence tables and check local sources and figures."""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/"results/paper_artifacts"
SECTIONS=("final_acceptance.md","final_public_hf.md","final_graph_matrix.md","final_tree_ablation.md","final_dense_ablation.md","final_certificate.md","final_quality.md")
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as handle:
        for buf in iter(lambda:handle.read(2**20),b""):
            h.update(buf)
    return h.hexdigest()

def main():
    heading = """# ROM-Spec | Final experimental tables

All timings use one NVIDIA A40. The following tables retain the measurement protocol appropriate to each scientific question. The historical acceptance records identify the source of the earlier batch-level counts. The paired control matrices evaluate dynamic 16/28 ROM-Spec against single-token generation. The two controlled ablations evaluate tree allocation and reduced-state dynamics. The full-task evaluation reports frozen Qwen3-8B responses, scored independently of the timing runs.

[ICML methods and results draft, English](icml_methods_results.md) · [中文方法与结果详稿](icml_methods_results_zh.md) · [Source and figure manifest](final_paper_manifest.json)

"""
    sections=[]
    for f in SECTIONS:
        txt=(PAPER/f).read_text().strip()
        # Keep explanatory text with the table when embedding standalone reports.
        txt=re.sub(r"^# (?!#)","## ",txt,count=1)
        txt=re.sub(r"(?m)^!\[[^\n]*?\]\([^)]+\)[ \t]*$","",txt)
        sections.append(txt.rstrip())
    text=heading+"\n\n".join(sections)+"\n"
    labels={"final_sequence_acceptance":"Historical per-sequence accounting",
            "final_public_hf":"Speedup using the public Hugging Face generation loop",
            "final_graph_matrix":"Speedup with a common verification loop",
            "final_tree_ablation":"Physical-width and acceptance comparison",
            "final_dense_ablation":"Matched-parameter drafter comparison",
            "final_quality_change":"Differences in full-task outcomes"}
    figures=sorted({p.stem for p in PAPER.glob("final_*.svg") if not p.stem.endswith("_pilot")})
    text+="\n## Figures\n"
    for stem in figures:
        caption=labels.get(stem,stem.replace("final_","").replace("_"," ").capitalize())
        text+=f"\n![{caption}]({stem}.svg)\n\n[{caption}, PNG]({stem}.png)\n"
    text+="\n## Reproduction\n\n"
    text+="The raw records linked from each table include prompt IDs or their manifests. The acceptance audit starts from unprofiled paired runs. The quality audit uses sealed full-test outputs. The two baseline matrices use different generation loops and explicit cache protocols. Speedups are paired within a matrix. Ratios across matrices or across historical configurations do not give a controlled estimate of any component. See the source and figure manifest for executable files and evidence hashes.\n"
    text+="\nFrom the project root, the following commands rebuild the combined baseline tables, acceptance and quality tables, and the final evidence index from sealed data.\n\n" + chr(96)*3 + "sh\nsource runtime/env.sh\n.venv/bin/python -m benchmarks.final_accounting\n.venv/bin/python -m benchmarks.final_graph_report --expanded\n.venv/bin/python -m benchmarks.final_public_hf_report\n.venv/bin/python -m benchmarks.final_tree_table\n.venv/bin/python -m benchmarks.final_tree_text\n.venv/bin/python -m benchmarks.final_matrix_text\n.venv/bin/python -m benchmarks.final_consolidate\n" + chr(96)*3 + "\n"
    (PAPER/"final_paper_tables.md").write_text(text)
    for file in [PAPER/"final_paper_tables.md",PAPER/"icml_methods_results.md",PAPER/"icml_methods_results_zh.md"]:
        for dest in re.findall(r"\]\(([^)\s]+)\)",file.read_text()):
            if "://" in dest or dest.startswith("#") or dest.startswith("final_paper_manifest.json"):continue
            path=file.parent/dest.split("#")[0]
            assert path.exists(),(file.name,dest)
    for stem in figures:
        svg=PAPER/f"{stem}.svg"; png=PAPER/f"{stem}.png"
        assert ET.parse(svg).getroot().tag.endswith("svg")
        with Image.open(png) as image:
            assert image.width>=600 and image.height>=300
            image.verify()
    files=set(p for p in PAPER.glob("final_*") if p.is_file() and p.name!="final_paper_manifest.json")
    files.update(PAPER.glob("icml_methods_results*.md"))
    files.update((ROOT/"benchmarks").glob("final_*.py"))
    files.update((ROOT/"runtime").glob("final-*.sh"))
    for folder in ("final-public-hf","final-graph","final-graph-expanded","final-tree","final-dense"):
        for path in (ROOT/"results"/folder).rglob("*"):
            if path.is_file() and path.suffix in (".json",".pt",".py"): files.add(path)
    for folder in ("qwen8b","qwen8b-dynamic-graph"):
        for name in ("scores.json","manifest.json","selection.json"):
            files.add(ROOT/"results/refined-quality"/folder/name)
    for name in ("tree_certificate_routing/tree_certificate_summary.json","refined_timing.csv","refined_quality.csv"):
        files.add(PAPER/name)
    tree=json.loads((ROOT/"results/final-tree/paired.json").read_text())
    dense=json.loads((ROOT/"results/final-dense/online.json").read_text())
    cohorts={}
    for b in (1,4):
        tids=[k for r in tree["rows"] if r["b"]==b and r["arm"]=="dynamic" for k in r["ids"]]
        dids=[k for r in dense["rows"] if r["batch_size"]==b and r["arm"]=="pod" for k in r["ids"]]
        assert tids==dids and len(set(tids))==len(tids)==64,(b,len(tids),len(dids))
        assert sum(k.lower().startswith("gsm8k") for k in tids)==32
        assert sum(k.lower().startswith("humaneval") for k in tids)==32
        cohorts[b]=tids
    assert cohorts[1]==cohorts[4]
    ledger={str(p.relative_to(ROOT)):{"bytes":p.stat().st_size,"sha256":digest(p)} for p in sorted(files)}
    manifest={"study":"ROM-Spec final consolidation","root":str(ROOT),"figures":figures,"shared_ablation_prompt_ids":cohorts[1],
              "tables":list(SECTIONS),"files":ledger}
    (PAPER/"final_paper_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    old=PAPER/"rom_certified_refinement.md"
    notice="The [final paper tables](final_paper_tables.md) include per-sequence denominators, public Hugging Face controls across three targets, and both 64-prompt ablations."
    archive=old.read_text()
    if notice not in archive:
        title,rest=archive.split("\n",1)
        old.write_text(title+"\n\n"+notice+"\n"+rest)
    print(f"Validated {len(figures)} SVG/PNG pairs, {len(SECTIONS)} component tables and {len(files)} files.")
if __name__=="__main__":
    main()

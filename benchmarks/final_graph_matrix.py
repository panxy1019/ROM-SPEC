"""Run eager and graphed single-token controls against one captured ROM per model."""
import copy
import json
import sys
from pathlib import Path
from benchmarks import paired_rom as bench
from benchmarks.run_refined_quality import timing_options
expanded = "--expanded" in sys.argv
out = Path("results/final-graph-expanded" if expanded else "results/final-graph")
out.mkdir(exist_ok=True)
key = sys.argv[1]
if key == "q8" and expanded and (out / "q8-preloaded.enabled").exists() and "--reuse-loaded" not in sys.argv:
    print("Qwen3-8B expanded comparison assigned to the preloaded tree replay process", flush=True)
    raise SystemExit(0)
ref = {"q8":"results/paired-qwen-refined-original-b1.json","l8":"results/transfer-study/llama8b/tree-llama-budgeted-wide-b1.json","q14":"results/transfer-study/qwen14b/tree-q14-budgeted-wide-b1.json"}[key]
base = json.loads(Path(ref).read_text())
flags = timing_options(base)
cert = base["rom_settings"]["tree_certificate"]
policy = json.loads(Path("artifacts/qwen-adaptive-budget-cap16.json").read_text())
if key != "q8":
    policy.update(rom_sha256=base["rom_settings"]["sha256"], certificate_sha256=cert["sha256"], protected_depth=cert["protected_depth"],prune_ratio=cert["prune_ratio"],selection_report="Transferred frozen Qwen 16/28 gate with local fixed-28 certificate")
policy_path = out/f"{key}-policy.json"
policy_path.write_text(json.dumps(policy,indent=2))
original = bench.benchmark_suite
def compare(model,tokenizer,decode,rom,suite,rows,size,device,args,report):
    if expanded and size == 1:
        per_dataset = 4 if key == "q8" else 16
        rows = [r for ds in ("gsm8k","humaneval") for r in [x for x in rows if x["dataset"] == ds][:per_dataset]]
    for mode in ("graph","eager") if size == 1 else ("eager","graph"):
        cell = copy.deepcopy(report)
        cell["batch_sizes"] = [size]
        cell["sources"][suite]["dataset_counts"] = {ds:sum(r["dataset"] == ds for r in rows) for ds in ("gsm8k","humaneval")}
        cell["sources"][suite]["example_ids"] = [r["id"] for r in rows]
        cell["target_graph_capture"] = {k:v for k,v in cell["target_graph_capture"].items() if k.endswith(f"/B{size}")}
        target = args.graph_arenas.get(("target",size))
        if mode == "eager":
            args.graph_arenas.pop(("target",size))
            del cell["target_graph_capture"][f"target/B{size}"]
        destination = args.output
        args.output = out/f"{key}-b{size}-{mode}.json"
        original(model,tokenizer,decode,rom,suite,rows,size,device,args,cell)
        cell["complete"] = True
        bench.save_json(args.output,cell)
        args.output = destination
        args.graph_arenas["target",size] = target
    if expanded and key == "l8" and size == 1:
        from benchmarks.final_public_hf import run_preloaded

        run_preloaded(key, model, tokenizer, decode, rom, device, args, report)
bench.benchmark_suite = compare
sys.argv = [sys.argv[0], *flags,"--adaptive-tree-budget",str(policy_path),"--target-graph","both","--datasets","gsm8k","humaneval","--limit",("8" if key == "q8" else "32") if expanded else "4","--offset-per-dataset","8" if expanded else "0","--max-new-tokens","32" if expanded else "64","--batch-size",*(("4","1") if expanded else ("1","4")),"--repeats","1" if expanded else "2","--warmup","1","--profile-batches","0","--output",str(out/f"{key}-driver.json")]
bench.main()

"""Run the frozen Qwen baseline suite using the weights resident after tree verification."""
import runpy
import sys
from pathlib import Path
from benchmarks import paired_rom as bench

def expanded_matrix(model, tokenizer):
    gate=Path("results/final-graph-expanded/q8-preloaded.enabled")
    if not gate.exists():
        return
    original=bench.load_model
    original_suite=bench.benchmark_suite
    original_argv=sys.argv
    def reuse(path,dtype,device,attention_backend=None):
        if Path(path).resolve()!=Path("models/Qwen3-8B").resolve():
            raise ValueError(path)
        assert str(model.dtype)=="torch.bfloat16" and model.config._attn_implementation==attention_backend
        assert next(model.parameters()).is_cuda
        return model,tokenizer
    try:
        bench.load_model=reuse
        sys.argv=["final_graph_matrix","q8","--expanded","--reuse-loaded"]
        runpy.run_module("benchmarks.final_graph_matrix",run_name="__main__")
    finally:
        bench.load_model=original
        bench.benchmark_suite=original_suite
        sys.argv=original_argv

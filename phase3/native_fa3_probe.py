"""Run BF16 paged ragged FA3 at the actual Qwen head widths on the A40."""
import importlib.metadata
import json
import os
from pathlib import Path

import pyarrow  # Load the Arrow native runtime first on this host.
import torch
import sglang
from sgl_kernel.flash_attn import flash_attn_with_kvcache


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    torch.manual_seed(2027)
    shape = (7, 32, 128)
    make = lambda dims: torch.randn(dims, device="cuda", dtype=torch.bfloat16)
    query, k, v = make(shape), make((4, 16, 8, 128)), make((4, 16, 8, 128))
    i32 = lambda x: torch.tensor(x, device="cuda", dtype=torch.int32)
    metadata = dict(cache_seqlens=i32([29, 23]), page_table=i32([[0, 1], [2, 3]]),
                    cu_seqlens_q=i32([0, 3, 7]), max_seqlen_q=4, causal=True, ver=3)
    expected = flash_attn_with_kvcache(query, k, v, **metadata)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = flash_attn_with_kvcache(query, k, v, **metadata)
    graph.replay()
    torch.cuda.synchronize()
    if tuple(result.shape) != shape or not torch.isfinite(result).all() or not torch.equal(expected, result):
        raise ValueError("Ragged FA3 GPU result differs between eager and a real CUDA Graph replay")
    data = dict(device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                torch=torch.__version__, cuda=torch.version.cuda, sglang=sglang.__file__,
                kernel=importlib.metadata.version("sglang-kernel"), shape=shape,
                splits=[0, 3, 7], eager_graph_exact=True)
    (out / "native_fa3_probe.json").write_text(json.dumps(data, indent=2))
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    main()

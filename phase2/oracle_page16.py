"""Inspect the pinned FlashInfer page-size-16 prerequisites and ROM guard on CPU."""

import argparse
import importlib.metadata
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

from benchmarks import next_sglang_smoke as engine
from benchmarks.next_sglang_rom import validate
from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_report import require


def accepted_stock_cli():
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(parser)
    stock = {}
    for arm in ("native", "dflash", "eagle3"):
        command = engine.server_command(arm, 30000)
        command[command.index("--attention-backend") + 1] = "flashinfer"
        command += ["--page-size", "16"]
        parsed = parser.parse_args(command[4:])
        require(parsed.page_size == 16 and parsed.attention_backend == "flashinfer",
                f"The stock {arm} CLI rewrote the requested page or attention backend")
        stock[arm] = dict(flags=command[4:], target_attention=parsed.attention_backend,
                          draft_attention=parsed.speculative_draft_attention_backend,
                          tree_fanout=parsed.speculative_eagle_topk,
                          algorithm=parsed.speculative_algorithm)
    return stock


def stock_live(run):
    status = (run / "status").read_text().strip()
    log = run / "server.log"
    protocol = json.loads((run / "variant_protocol.json").read_text())
    raw = json.loads((run / "load_results.json").read_text())
    require(status == "passed" and protocol["attention_backend"] == "flashinfer"
            and file_digest(log) == raw["server_sha256"], "The supplied run is not a verified stock FlashInfer control")
    server_log = log.read_text()
    size = re.search(r"server_args=.*?page_size=(\d+),", server_log)
    require(size is not None, "The actual initialized page size could not be verified")
    samples = re.findall(r"Decode batch,.*?cuda graph: (True|False)", server_log)
    raw_path = run / "load_results.json"
    return dict(run=str(run), server_sha256=raw["server_sha256"], page_size=int(size.group(1)),
                result_sha256=file_digest(raw_path), graph_samples=len(samples),
                graph_replays=sum(x == "True" for x in samples),
                completed_requests=sum(len(result["rows"]) for result in raw["results"]))


def compare_stock(page_one, page_sixteen):
    left, right = stock_live(page_one), stock_live(page_sixteen)
    require((left["page_size"], right["page_size"]) == (1, 16), "Stock controls must measure page sizes 1 and 16")
    runs = [json.loads((path / "load_results.json").read_text()) for path in (page_one, page_sixteen)]
    protocols = [run["protocol"] for run in runs]
    require(all(protocols[0][key] == protocols[1][key] for key in ("input_sha256", "trace_sha256", "graph")),
            "The stock controls did not share the same frozen trace")
    pairs = []
    for small, large in zip(*(run["results"] for run in runs), strict=True):
        a = {row["id"]: row["output_ids"] for row in small["rows"]}
        b = {row["id"]: row["output_ids"] for row in large["rows"]}
        require(small["trace"] == large["trace"] and set(a) == set(b), "Stock controls served different requests")
        pairs.append(dict(trace=small["trace"], paired=len(a), exact=sum(a[k] == b[k] for k in a),
                          raw_toks_s=[arm["stats"]["tokens_s"] for arm in (small, large)],
                          goodput_toks_s=[arm["stats"]["goodput_tokens_s"] for arm in (small, large)]))
    return dict(stock_page1=left, stock_page16=right, paired_client_sequences=pairs,
                scope="Actual Native FlashInfer fixed-length service with page sizes one and sixteen")


def main():
    import flashinfer
    from sglang.srt import server_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-run", type=Path, nargs="+")
    args = parser.parse_args()
    receipt = Path(os.environ["ROM_NEXT_CUDA_RECEIPT"])
    stack = json.loads(receipt.read_text())
    tools = receipt.parents[1] / "build-tools"
    cache_roots = {Path(os.environ["FLASHINFER_WORKSPACE_BASE"]), receipt.parents[1] / "flashinfer"}
    libraries = sorted({file for tree in cache_roots
                        for file in (tree / ".cache/flashinfer" / flashinfer.__version__ / "86").rglob("*.so")
                        if "prefill" in file.name or "decode" in file.name})
    try:
        cubin = importlib.metadata.version("flashinfer-cubin")
    except importlib.metadata.PackageNotFoundError:
        cubin = None
    guard_args = dict(speculative_num_draft_tokens=16, tp_size=1, dp_size=1, disable_overlap_schedule=True,
                enable_mixed_chunk=False, chunked_prefill_size=-1, page_size=16,
                attention_backend="flashinfer")
    try:
        validate(SimpleNamespace(**guard_args))
    except ValueError as exc:
        rom_guard = str(exc)
    else:
        raise ValueError("The pinned ROM guard unexpectedly accepted page size 16")
    report = dict(stock_cli=accepted_stock_cli(), rom_guard=rom_guard,
                  flashinfer_version=flashinfer.__version__, flashinfer_cubin_version=cubin,
                  paged_decode=hasattr(flashinfer, "BatchDecodeWithPagedKVCacheWrapper"),
                  paged_prefill=hasattr(flashinfer, "BatchPrefillWithPagedKVCacheWrapper"),
                  cuda_toolkit_receipt_sha256=file_digest(receipt),
                  build_tools={f: (tools / f).is_file() for f in ("g++", "ninja")},
                  nvcc_exists=(Path(stack["cuda_home"]) / "bin/nvcc").is_file(),
                  local_sm86_attention_libraries=[dict(path=str(file), sha256=file_digest(file))
                                                  for file in libraries],
                  engine_cli_source_sha256=file_digest(Path(server_args.__file__)),
                  verification="CPU CLI parse, installed module import, and local JIT/cache prerequisite check")
    if args.stock_run:
        if len(args.stock_run) == 2:
            report["stock_live"] = compare_stock(*args.stock_run)
        else:
            require(len(args.stock_run) == 1, "Provide one actual stock run or a matched page-size-one and sixteen pair")
            report["stock_live"] = stock_live(args.stock_run[0])
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "page16_feasibility.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "stock_cli"}), flush=True)


if __name__ == "__main__":
    main()

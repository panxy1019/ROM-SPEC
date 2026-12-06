"""Generate real greedy target continuations using the local native SGLang scheduler."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import aiohttp

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase3.serving_deployment import configured, set_option


async def generate(url, rows, workers, output):
    semaphore = asyncio.Semaphore(workers)
    timeout = aiohttp.ClientTimeout(total=360, connect=30, sock_read=300)
    progress = Counter()
    begin = perf_counter()
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=workers)) as session:
        async def one(row):
            async with semaphore:
                body = dict(rid="p4-" + row["id"], input_ids=row["input_ids"], stream=False,
                            sampling_params=dict(temperature=0., max_new_tokens=row["cap"], ignore_eos=False))
                async with session.post(url + "/generate", json=body) as response:
                    if response.status != 200:
                        raise RuntimeError(f"Native generation HTTP {response.status}: {(await response.text())[:500]}")
                    packet = await response.json()
                tokens = packet["output_ids"]
                meta = packet["meta_info"]
                finish = meta.get("finish_reason")
                if not tokens or len(tokens) > row["cap"] or not finish or finish["type"] not in {"stop", "length"}:
                    raise ValueError(f"Invalid target response for {row['id']}: {len(tokens)}, {finish}")
                progress[row["split"]] += 1
                progress["generated_tokens"] += len(tokens)
                record = {k: v for k, v in row.items() if k != "text"} | dict(
                    output_ids=tokens, finish_reason=finish, prompt_length=len(row["input_ids"]),
                    engine_completion_tokens=meta.get("completion_tokens"))
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
                measured = sum(progress[k] for k in ("train", "dev", "confirm"))
                if measured % 64 == 0 or measured == len(rows):
                    output.flush()
                    print(f"{measured}/{len(rows)} prompts, {progress['generated_tokens']} generated tokens, "
                          f"{progress['generated_tokens']/(perf_counter()-begin):.0f} tok/s cumulative", flush=True)

        await asyncio.gather(*(one(row) for row in rows))
    return dict(progress), perf_counter() - begin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--train-from", type=int, default=0)
    parser.add_argument("--train-to", type=int, default=0)
    parser.add_argument("--include", nargs="*", default=[], choices=("dev", "confirm"))
    parser.add_argument("--max-running", type=int, default=64, choices=(16, 32, 64))
    parser.add_argument("--context-length", type=int, default=2048)
    args = parser.parse_args()
    out = Path(os.environ["ROM_NEXT_RUN"])
    manifest = json.loads(args.corpus.with_name("corpus_receipt.json").read_text())
    if manifest["corpus_sha256"] != file_digest(args.corpus):
        raise ValueError("Prompt selection differs from frozen manifest")
    rows = [json.loads(line) for line in args.corpus.open(encoding="utf-8")]
    train = [r for r in rows if r["split"] == "train"]
    if not 0 <= args.train_from <= args.train_to <= len(train):
        parser.error("Training slice must be a disjoint interval in the frozen manifest")
    selected = [r for r in rows if r["split"] in args.include] + train[args.train_from:args.train_to]
    if not selected:
        parser.error("No frozen prompts requested")
    if max(len(row["input_ids"])+row["cap"] for row in selected) > args.context_length:
        parser.error("The frozen input/output caps exceed the requested engine context")
    port = engine.port_number()
    command, env, frozen = configured("native", port, out, overlay=Path("external/sglang-v0.5.12-dspark"))
    for key, value in (("--context-length", args.context_length), ("--max-running-requests", args.max_running),
                       ("--cuda-graph-max-bs", args.max_running), ("--decode-log-interval", 80)):
        set_option(command, key, value)
    i = command.index("--cuda-graph-bs") + 1
    j = next((k for k in range(i, len(command)) if command[k].startswith("--")), len(command))
    command[i:j] = [str(x) for x in (1, 2, 4, 8, 16, 24, 32, 48, 64) if x <= args.max_running]
    receipt = dict(argv=command, frozen_native=frozen, corpus_sha256=manifest["corpus_sha256"],
                   train_interval=[args.train_from,args.train_to], heldout_splits=args.include,
                   requested_prompts=len(selected), included_ids=[x["id"] for x in selected],
                   target_semantics="Greedy, observed Native SGLang emitted token IDs, natural EOS.")
    save_json(out / "generation_protocol.json", receipt)
    partial = out / "trajectories.inprogress.jsonl"
    with (out / "server.log").open("x") as log, partial.open("x") as output:
        server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            receipt["ready_s"] = engine.wait_ready(server, port, 480)
            receipt["counts"], receipt["wall_generate_s"] = asyncio.run(
                generate(f"http://127.0.0.1:{port}", selected, 2 * args.max_running, output)
            )
        finally:
            engine.stop_server(server)
    path = out / "trajectories.jsonl"
    partial.replace(path)
    receipt["generated_sha256"] = file_digest(path)
    save_json(out / "generation_receipt.json", receipt)


if __name__ == "__main__":
    main()

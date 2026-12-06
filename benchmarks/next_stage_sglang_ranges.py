"""Retrieve and verify byte ranges of the released SGLang wheel after a stalled transfer."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
from pathlib import Path
import re
import subprocess

from benchmarks.next_stage_sglang import ROOT, WHEEL, WHEEL_HASH, WHEEL_URL, main as stage
from benchmarks.paired_rom import file_digest, save_json

SIZE = 348223055
CHUNK = 4 * 1024 * 1024
WORKERS = 8
RELAYS = ("https://ghfast.top/", "https://gh-proxy.com/", "")


def fetch_range(start, use_relays):
    end = min(start + CHUNK, SIZE) - 1
    path = ROOT / "kernel-ranges-4m" / str(start)
    content_range = re.compile(rf"^content-range:\s*bytes {start}-{end}/{SIZE}\s*$", re.I | re.M)
    if path.exists() and path.stat().st_size == end-start+1:
        return path
    scratch = path.with_suffix(".partial")
    header = path.with_suffix(".headers")
    canonical = WHEEL_URL.replace("+", "%2B")
    routes = RELAYS if use_relays else ("",)
    codes = []
    for retry in range(5):
        url = routes[retry % len(routes)] + canonical
        try:
            result = subprocess.run(
                ["curl", "-fsSL", "--connect-timeout", "7", "--max-time", "38",
                 "--max-filesize", str(end-start+1), "--range", f"{start}-{end}",
                 "-D", str(header), "-o", str(scratch), f"{url}?romrange={start}-{retry}" if not use_relays else url],
                text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if (result.returncode == 0 and scratch.stat().st_size == end-start+1
                    and content_range.search(header.read_text() )):
                scratch.rename(path)
                return path
            codes.append(result.returncode)
        finally:
            header.unlink(missing_ok=True)
    scratch.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to retrieve wheel byte range {start}-{end}; curl exit codes {codes}")


def main(use_relays):
    out = Path(os.environ["ROM_NEXT_RUN"])
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "kernel-ranges-4m").mkdir(exist_ok=True)
    wheel = ROOT / WHEEL
    if not wheel.exists():
        starts = range(0, SIZE, CHUNK)
        temporary = wheel.with_suffix(".verified_part")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool, temporary.open("wb") as dest:
            for done, part in enumerate(pool.map(lambda start: fetch_range(start,use_relays), starts), start=1):
                with part.open("rb") as source:
                    while data := source.read(1 << 20):
                        dest.write(data)
                if done % 10 == 0 or done == len(starts):
                    print(f"Verified returned Content-Range for {done}/{len(starts)} parts", flush=True)
        if temporary.stat().st_size != SIZE or file_digest(temporary) != WHEEL_HASH:
            raise ValueError("Reassembled wheel differs from the official release digest")
        temporary.rename(wheel)
    save_json(out/"range_transfer.json",
              dict(bytes=SIZE, chunk_bytes=CHUNK, workers=WORKERS, release_sha256=WHEEL_HASH,
                   transport="public byte relays verified against GitHub digest" if use_relays else "GitHub Releases"))
    stage()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-relays",action="store_true")
    main(parser.parse_args().use_relays)

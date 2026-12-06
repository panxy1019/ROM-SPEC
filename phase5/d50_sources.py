"""Acquire and verify public training-only sources for the nested D50 cohort."""

from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import subprocess

from benchmarks.paired_rom import file_digest, save_json


MATH_HOME = "https://huggingface.co/datasets/EleutherAI/hendrycks_math"
MATH_REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
MATH_SHA256 = {
    "algebra": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
    "counting_and_probability": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31",
    "geometry": "9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f",
    "intermediate_algebra": "0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6",
    "number_theory": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
    "prealgebra": "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc",
    "precalculus": "28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e",
}
SQUAD_REV = "eee5fdbf62f8613a7812b03419e6b29617b74fd1"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
SELF_INSTRUCT_REV = "0b26ccaa415992100fa32df62d41b994cf928e23"
SELF_INSTRUCT_PATH = "data/gpt3_generations/batch_221203/all_instances_82K.jsonl"


def git_blob_sha1(path):
    digest = sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch(out, name, url, revision, license_url, expected, *, download_url=None, git_blob=False):
    download_url = download_url or url
    partial = out / (name + ".part")
    subprocess.run([
        "curl", "--proto", "=https", "--fail", "--silent", "--show-error", "--location",
        "--connect-timeout", "10", "--max-time", "150", "--retry", "2",
        "--output", str(partial), download_url,
    ], check=True)
    actual = (git_blob_sha1 if git_blob else file_digest)(partial)
    if actual != expected:
        raise ValueError(f"Publisher digest mismatch for {name}")
    target = out / name
    partial.replace(target)
    print(name, target.stat().st_size, flush=True)
    return dict(url=url, download_url=download_url, revision=revision, license=license_url,
                publisher_digest=dict(kind="git-blob-sha1" if git_blob else "sha256", value=expected),
                bytes=target.stat().st_size, sha256=file_digest(target))

def squad_queries(path, protected):
    from benchmarks.next_development_split import text_form
    from phase4.corpus import entry

    data = json.loads(path.read_text())
    if data["version"] != "1.1" or len(data["data"]) != 442:
        raise ValueError("Expected the pinned SQuAD 1.1 training articles")
    for article in data["data"]:
        paragraphs = article["paragraphs"]
        text = [paragraph["context"] for paragraph in paragraphs]
        for index, paragraph in enumerate(paragraphs):
            passage = text[index]
            if sha256(text_form(passage).encode()).hexdigest() in protected:
                continue
            following = []
            length = len(passage)
            for additional in text[index + 1:index + 12]:
                if (length + len(additional) > 12_000
                        or sha256(text_form(additional).encode()).hexdigest() in protected):
                    break
                following.append(additional)
                length += len(additional)
            for qa in paragraph["qas"]:
                question = qa["question"].strip()
                if not question or not qa["answers"]:
                    continue
                # Longer requests place the original evidence before real neighboring paragraphs.
                long = bool(following) and sha256(qa["id"].encode()).digest()[0] < 64
                reference = "\n\n".join([passage, *following]) if long else passage
                prompt = (f"Reference material\n{reference}\n\n"
                          f"Question: {question}\n"
                          "Answer using the reference and briefly explain the supporting information.")
                row = entry(f"squad11/train/{qa['id']}", "qa", prompt,
                            doc=f"squad11/{article['title']}", source="squad-1.1-train",
                            aliases=[question])
                yield row, long


def training_pools(path, heldout_parents):
    from pyarrow.parquet import ParquetFile

    from benchmarks.next_development_split import text_form
    from phase4.corpus import entry, lines

    if (path / "status").read_text().strip() != "passed":
        raise ValueError("Verified D50 publisher inputs are required")
    receipt = path / "sources.json"
    records = json.loads(receipt.read_text())["files"]
    for name, artifact in records.items():
        if file_digest(path / name) != artifact["sha256"]:
            raise ValueError(f"D50 input bytes changed at {name}")
    math = []
    for subject in MATH_SHA256:
        file = ParquetFile(path / f"math-{subject}.parquet")
        for i, problem in enumerate(file.read(columns=["problem"])["problem"].to_pylist()):
            math.append(entry(f"hendrycks-math/train/{subject}/{i}", "math", problem,
                              source="hendrycks-math-train"))
    if len(math) != 7500:
        raise ValueError("Expected the 7,500 official MATH training rows")
    protected_wiki = {key.removeprefix("dolly/context/") for key in heldout_parents
                      if key.startswith("dolly/context/")}
    qa, long_qa = [], []
    for row, is_long in squad_queries(path / "squad-train.json", protected_wiki):
        (long_qa if is_long else qa).append(row)
    instruction = []
    for i, row in enumerate(lines(path / "self-instruct-train.jsonl")):
        query = row["instruction"].strip()
        context = row["input"].strip()
        if not query:
            continue
        prompt = f"{query}\n\nInput\n{context}" if context else query
        parent = sha256(text_form(query).encode()).hexdigest()
        instruction.append(entry(f"self-instruct/train/{i}", "instruction", prompt,
                                 doc=f"self-instruct/{parent}", source="self-instruct-82k",
                                 aliases=[query]))
    return dict(math=math, qa=qa, instruction=instruction), long_qa, file_digest(receipt)


def main():
    out = Path(os.environ["ROM_NEXT_RUN"])
    records = {}
    for subject, expected in MATH_SHA256.items():
        url = f"{MATH_HOME}/resolve/{MATH_REV}/{subject}/train-00000-of-00001.parquet"
        mirror = url.replace("huggingface.co", "hf-mirror.com", 1)
        name = f"math-{subject}.parquet"
        records[name] = fetch(out, name, url, MATH_REV, MATH_HOME, expected, download_url=mirror)
    records["squad-train.json"] = fetch(
        out, "squad-train.json", SQUAD_URL, SQUAD_REV, "https://creativecommons.org/licenses/by-sa/4.0/",
        "77f1d9a7daee11f7bc293832020f7709f63410ad", git_blob=True,
    )
    author = "https://raw.githubusercontent.com/yizhongw/self-instruct/" + SELF_INSTRUCT_REV
    records["self-instruct-train.jsonl"] = fetch(
        out, "self-instruct-train.jsonl", f"{author}/{SELF_INSTRUCT_PATH}", SELF_INSTRUCT_REV,
        f"{author}/LICENSE", "ccceb2677cbafcac4c996be47520b5581dd10295", git_blob=True,
    )
    save_json(out / "sources.json", dict(files=records, scope="Public training prompts only."))
    print("Verified and retained all public source bytes", flush=True)


if __name__ == "__main__":
    main()

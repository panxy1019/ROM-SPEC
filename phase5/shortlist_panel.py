"""Compare verified-token fallback on the existing development prompts and a Unicode copy stress test."""

import argparse
from hashlib import sha256
from math import ceil
import json
import os
import re
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase4.horizon_report import align, median_ci
from phase5.round_cost import slot_ratios


VERSION = "rom-spec-v4-dspark-shortlist-tail-v1"
RAW = Path("results/raw")
NORMAL = RAW / "P4-R2-dev-service-panel-001" / "dev_horizon_panel.json"
LIST = RAW / "P5-R3-dspark-shortlist-001" / "dspark_shortlist.pt"
PANEL = RAW / "P5-R7-dspark-tail-panel-001" / "shortlist_tail_panel.json"
CAP = 192
ARMS = ("official", "indexed", "fallback")


def freeze():
    import torch
    from transformers import AutoTokenizer

    from phase4.corpus import TARGET
    from phase4.dev_panel import load as load_normal

    normal = [dict(row, stratum="ordinary") for row in load_normal(NORMAL)]
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    archive = torch.load(LIST, map_location="cpu", mmap=True, weights_only=True)
    in_list = set(archive["order"][:archive["chosen"]].tolist())
    candidates = sorted(set(archive["order"].tolist()) - in_list - set(tokenizer.all_special_ids),
                        key=lambda token: sha256(f"{VERSION}/{token}".encode()).digest())
    words = []
    for token in candidates:
        word = tokenizer.decode([token], clean_up_tokenization_spaces=False).strip()
        if (not word.isascii() and word.isalpha() and tokenizer.encode(word, add_special_tokens=False) == [token]):
            words.append(word)
        if len(words) == 16 * 6:
            break
    if len(words) != 96 or len(set(words)) != len(words):
        raise ValueError("Need 96 separate Unicode tokens outside the frozen shortlist")
    synthetic = []
    for i in range(16):
        line = " ".join(words[i * 6:(i + 1) * 6])
        message = ("This is a Unicode round-trip check. Copy the following line exactly eight times. "
                   "Write each copy on its own line. Include only the eight lines and preserve spaces.\n\n" + line)
        ids = tokenizer.apply_chat_template([dict(role="user", content=message)], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False, return_dict=False)
        if len(ids) + CAP > 2048:
            raise ValueError("Unexpected test context length")
        synthetic.append(dict(id=f"shortlist-tail/unicode-{i:02d}", input_ids=ids, stratum="unicode-copy",
                              reference_line=line))
    return dict(version=VERSION, selection=normal + synthetic, normal_sha256=file_digest(NORMAL),
                shortlist_sha256=file_digest(LIST), tokenizer_sha256=file_digest(TARGET / "tokenizer.json"),
                scope="The pinned ordinary development panel and independently constructed Unicode "
                      "round-trip requests. The copy test is a stress probe and is excluded from deployment selection.")


def load(path):
    data = json.loads(path.read_text())
    selected = data["selection"]
    if (data["version"] != VERSION or len(selected) != 32 or len({row["id"] for row in selected}) != 32
            or [row["stratum"] for row in selected] != ["ordinary"] * 16 + ["unicode-copy"] * 16
            or data["normal_sha256"] != file_digest(NORMAL) or data["shortlist_sha256"] != file_digest(LIST)):
        raise ValueError("The frozen shortlist-tail panel changed")
    return selected


def minimum_verifier_rounds(tokens, vocabulary, width, *, fallback=False):
    """Count the shortest perfect-draft verification path after the prefill token."""
    if len(tokens) <= 1:
        return 0
    covered = [token in vocabulary for token in tokens]
    costs = [0] * (len(tokens) + 1)
    for first in range(len(tokens) - 1, 0, -1):
        end = min(len(tokens), first + width)
        if not fallback or covered[first - 1]:
            # The verifier can emit a token outside the shortlist only at the end of this round.
            end = next((i + 1 for i in range(first, end - 1) if not covered[i]), end)
        costs[first] = 1 + min(costs[first + 1:end + 1])
    return costs[1]


def same_output_work(candidate, reference, keys):
    paired = []
    for key in keys:
        left, right = candidate[key], reference[key]
        matching, count = align(left, right)
        if matching == count and left["verification_row_passes"] and right["verification_row_passes"]:
            paired.append(slot_ratios(left, right))
    return dict(groups=len(paired), comparisons={
        metric: median_ci([row[metric] for row in paired])
        for metric in ("new_tokens_per_slot_ratio", "wall_cost_ratio", "throughput_ratio")
    })


def compare(include_recent=False):
    import torch
    from transformers import AutoTokenizer

    from phase4.corpus import TARGET
    from phase4.horizon_report import index, runtime
    from phase5.evidence_bundle import read

    prompts = {row["id"]: row for row in load(PANEL)}
    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    vocabulary = torch.load(LIST, map_location="cpu", mmap=True, weights_only=True)
    allowed = set(vocabulary["order"][:vocabulary["chosen"]].tolist())
    arms = (*ARMS, "recent") if include_recent else ARMS
    specs, traces, receipts = {}, {}, {}
    for arm in arms:
        run = f"P5-R7-dspark-tail-{arm}-001"
        folder = RAW / run
        _, receipts[arm] = read(run, "horizon_results.json")
        p, cases, packet = index(folder)
        if (p["inputs_sha256"] != file_digest(PANEL) or p["workload_role"] != "development-shortlist-tail"
                or not p["respect_eos"] or not p["graph"] or p["cap"] != 8 or p["horizons"] != [CAP]
                or "True" not in packet["sampled_target_graph"]):
            raise ValueError("The measured arm differs from the frozen official target-verification contract")
        specs[arm], traces[arm] = p, cases
    indexed = specs["indexed"]["phase5_dspark_shortlist"]
    fallback = specs["fallback"]["phase5_dspark_shortlist"]
    if (indexed["sha256"] != file_digest(LIST)
            or fallback != indexed | {"fallback": "last_verified_token_outside_shortlist"}):
        raise ValueError("The fallback must use exactly the indexed vocabulary and same activation contract")
    if include_recent and specs["recent"]["phase5_dspark_shortlist"] != (
            indexed | {"fallback": "recent_verified_vocabulary_128"}):
        raise ValueError("The recent-vocabulary arm changed the frozen indexed head")
    from phase5.evidence_bundle import dspark_model_identity

    base = specs["official"]
    for arm in arms[1:]:
        if (runtime(base) != runtime(specs[arm]) or traces[arm].keys() != traces["official"].keys()
                or dspark_model_identity(base) != dspark_model_identity(specs[arm])):
            raise ValueError("Need the same official draft, target resources and measured request groups")
    log = (RAW / "P5-R7-dspark-tail-fallback-001" / "server.log").read_text()
    fallback_ids = set(re.findall(r"Observed DSpark full-head fallback on request (\S+)", log))
    measured_ids = {row["id"] for case in traces["fallback"].values() for row in case["input_and_length"]}
    measured_fallback = bool(fallback_ids & measured_ids)
    if include_recent:
        recent_log = (RAW / "P5-R7-dspark-tail-recent-001" / "server.log").read_text()
        recent_ids = set(re.findall(r"Observed DSpark recent verified vocabulary on request (\S+)", recent_log))
        real_requests = {row["id"] for case in traces["recent"].values() for row in case["input_and_length"]}
        if not recent_ids.intersection(real_requests):
            raise ValueError("The recent vocabulary did not run on a measured request")
    cells = []
    for stratum in ("ordinary", "unicode-copy"):
        for batch in (1, 4):
            keys = []
            for key, group in traces["official"].items():
                tags = {prompts[row["problem"]]["stratum"] for row in group["input_and_length"]}
                if len(tags) != 1:
                    raise ValueError("Mixed test populations in the same atomic request group")
                if tags == {stratum} and key[0] == batch:
                    keys.append(key)
            if len(keys) != 16 // batch:
                raise ValueError("Incorrect independent prompt population")
            summary = {}
            for arm in arms:
                observed = [traces[arm][key] for key in keys]
                ref = [traces["official"][key] for key in keys]
                equal = sum(align(a, b)[0] for a, b in zip(observed, ref, strict=True))
                slots = sum(row["verification_row_passes"] for row in observed)
                emitted = sum(row["output_tokens"] for row in observed)
                summary[arm] = dict(
                    sequences_matching_official=equal, tokens=emitted, slots=slots,
                    outside_shortlist=sum(token not in allowed for row in observed for req in row["rows"]
                                          for token in req["output_ids"]),
                    useful_tokens_per_slot=(emitted-16)/slots if slots else None,
                    median_wall_ms=median_ci([row["seconds"]*1000 for row in observed]),
                )
                if stratum == "unicode-copy":
                    copies = 0
                    for row in observed:
                        for request, output in zip(row["input_and_length"], row["rows"], strict=True):
                            lines = tokenizer.decode(output["output_ids"], skip_special_tokens=True).strip().splitlines()
                            copies += lines == [prompts[request["problem"]]["reference_line"]] * 8
                    summary[arm]["correct_copy_requests"] = copies
            effects = {arm: median_ci([traces[arm][key]["seconds"] / traces["fallback"][key]["seconds"]
                                       for key in keys]) for arm in ("indexed", "official")}
            reference_outputs = [row["output_ids"] for key in keys for row in traces["official"][key]["rows"]]
            width = base["cap"]
            oracle_rounds = dict(
                official_full_vocabulary=sum(ceil(max(0, len(tokens) - 1) / width) for tokens in reference_outputs),
                indexed=sum(minimum_verifier_rounds(tokens, allowed, width) for tokens in reference_outputs),
                fallback=sum(minimum_verifier_rounds(tokens, allowed, width, fallback=True)
                             for tokens in reference_outputs),
            )
            indexed_over_official = median_ci([traces["official"][key]["seconds"] / traces["indexed"][key]["seconds"]
                                                for key in keys])
            cell = dict(stratum=stratum,batch=batch,arms=summary,elapsed_speedup=effects,
                              indexed_over_official_elapsed_speedup=indexed_over_official,
                              oracle_rounds_on_official_outputs=oracle_rounds,
                              identical_output_work={
                                  "fallback_vs_indexed": same_output_work(traces["fallback"], traces["indexed"], keys),
                                  "fallback_vs_official": same_output_work(traces["fallback"], traces["official"], keys),
                                  "indexed_vs_official": same_output_work(traces["indexed"], traces["official"], keys),
                              })
            if include_recent:
                cell["recent_elapsed_speedup"] = {
                    control: median_ci([traces[control][key]["seconds"] / traces["recent"][key]["seconds"]
                                        for key in keys])
                    for control in ARMS
                }
                cell["identical_output_work"].update({
                    f"recent_vs_{control}": same_output_work(traces["recent"], traces[control], keys)
                    for control in ARMS
                })
            cells.append(cell)
            print(stratum,batch,cell.get("recent_elapsed_speedup", effects),flush=True)
    save_json(Path(os.environ["ROM_NEXT_RUN"]) / "shortlist_tail_results.json",
              dict(panel_sha256=file_digest(PANEL), fallback_observed=measured_fallback, receipts=receipts,
                   cells=cells, scope="Development mechanism comparison on actual naturally terminated server outputs. "
                                     "Elapsed time covers prefill through drain. The copy stress test is synthetic. "
                                     "The oracle gives the minimum rounds with ideal proposals on the official outputs "
                                     "at the measured verification width. The identical-output work diagnostics "
                                     "retain complete atomic groups with exactly equal emitted token sequences."))
    print("full-head fallback observed", measured_fallback, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compare", action="store_true")
    cli.add_argument("--include-recent", action="store_true")
    args = cli.parse_args()
    if args.compare:
        compare(include_recent=args.include_recent)
    else:
        out = Path(os.environ["ROM_NEXT_RUN"]) / "shortlist_tail_panel.json"
        save_json(out, freeze())
        print("Sealed 16 ordinary development prompts and 16 novel copy stress inputs", file_digest(out), flush=True)

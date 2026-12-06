"""Data contracts shared by the SGLang oracle worker and its result audit."""

import hashlib
import json


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def request_id(arm, logical_id):
    return f"p2oracle:{arm}:{logical_id}"


def request_parts(rid):
    tag, _, rest = rid.partition(":")
    arm, _, logical_id = rest.partition(":")
    return (arm, logical_id) if tag == "p2oracle" and logical_id else (None, rid)


def row_key(row):
    return row["id"], row["round"], row["prefix_sha256"]


def ancestry(parents):
    if not parents or parents[0] != -1:
        raise ValueError("A proposal starts with the last committed output anchor")
    paths = [[0]]
    for node, parent in enumerate(parents[1:], 1):
        if not 0 <= parent < node:
            raise ValueError("Proposal parents must precede their children")
        paths.append([*paths[parent], node])
    return paths


def check_siblings(tokens, parents):
    if len(tokens) != len(parents):
        raise ValueError("Tokens and parents differ in length")
    if len(set(zip(parents, tokens))) != len(tokens):
        raise ValueError("Duplicate token among siblings in a proposal")


def ideal_candidates(tokens, parents, future, cap, max_depth, remaining, *, chain):
    """Insert serial winners along the longest legal path, breaking ties by node index."""
    paths = ancestry(parents)
    check_siblings(tokens, parents)
    if len(tokens) > cap or remaining <= 0:
        raise ValueError("The recorded tree exceeds the physical cap or the request finished")
    limit = min(cap - 1, max_depth, remaining - 1)
    if len(future) < limit + 1:
        raise ValueError("The serial reference must include the possible bonus token")
    if chain:
        path = list(range(limit + 1))
        return [tokens[0], *future[:limit]], [-1, *range(limit)], path
    path = max(paths, key=len)[:limit + 1]
    result = tokens.copy()
    for step, node in enumerate(path[1:]):
        parent = parents[node]
        wanted = future[step]
        for peer, token in enumerate(result):
            if peer != node and parents[peer] == parent and token == wanted:
                result[peer] = result[node]
                break
        result[node] = wanted
    check_siblings(result, parents)
    return result, parents.copy(), path


def expected_layout(tokens, parents, prefix, cap, index):
    """Rebuild the target layout independently from the logical tree for validation."""
    paths = ancestry(parents)
    check_siblings(tokens, parents)
    if len(paths) > cap or prefix < 1:
        raise ValueError("Out-of-budget proposal layout")
    padding = cap - len(paths)
    positions = [prefix + len(path) - 1 for path in paths] + [prefix] * padding
    children = [[] for _ in range(cap)]
    for node, parent in enumerate(parents[1:], 1):
        children[parent].append(node)
    first = [group[0] if group else -1 for group in children]
    sibling = [-1] * cap
    for group in children:
        for a, b in zip(group, group[1:]):
            sibling[a] = b
    mask = b"".join(
        b"\x01" * prefix + bytes(col in path for col in range(cap))
        for path in [*paths, *([row] for row in range(len(paths), cap))]
    )
    return dict(tokens=tokens + [0] * padding, positions=positions,
                first=first, sibling=sibling, retrieve=list(range(index * cap, (index + 1) * cap)),
                mask_sha256=hashlib.sha256(mask).hexdigest())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

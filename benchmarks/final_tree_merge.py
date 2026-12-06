"""Seal the three-way tree measurements after checking both pinned segments."""

from itertools import groupby, permutations
import json
from pathlib import Path

from benchmarks import paired_rom as p


ROOT = Path("results/final-tree")
SOURCES = ("gsm8k", "humaneval")
BATCHES = (1, 4)
ORDERS = list(permutations(("dynamic", "fixed", "heuristic")))


def segment(filename, start, count, observed_per_source):
    data = json.loads((ROOT / filename).read_text())
    _, source = p.load_suites(SOURCES, count, BATCHES, start)
    assert data["complete"] and data["source"] == source
    assert source["gsm8k_humaneval"]["dataset_counts"] == {s: observed_per_source for s in SOURCES}
    for size in BATCHES:
        rows = (r for r in data["rows"] if r["b"] == size)
        seen = []
        for i, group in groupby(rows, key=lambda r: r["i"]):
            records = list(group)
            assert i == len(seen) and tuple(r["arm"] for r in records) == ORDERS[i % len(ORDERS)]
            ids = records[0]["ids"]
            assert len(ids) == size and all(r["ids"] == ids for r in records)
            seen.append(ids)
        assert [id_ for group in seen for id_ in group] == source["gsm8k_humaneval"]["example_ids"]
    return data


def main():
    names = ("offset68.json", "offset80.json")
    earlier = segment(names[0], 68, 12, 12)
    later = segment(names[1], 80, 32, 20)
    assert all(earlier[key] == later[key] for key in ("settings", "verifier", "heuristic", "budget"))
    suites, source = p.load_suites(SOURCES, 32, BATCHES, 68)
    expected = suites["gsm8k_humaneval"]
    assert len(expected) == len({r["id"] for r in expected}) == 64
    out = {
        **later, "source": source, "script": [earlier["script"], later["script"]],
        "segments": names, "rows": [],
    }
    for size in BATCHES:
        order = {tuple(r["id"] for r in expected[i:i + size]): i // size for i in range(0, 64, size)}
        records = [
            {**record, "i": order[tuple(record["ids"])]}
            for data in (earlier, later) for record in data["rows"] if record["b"] == size
        ]
        for arm in ORDERS[0]:
            selected = [r["i"] for r in records if r["arm"] == arm]
            assert sorted(selected) == list(range(64 // size))
        out["rows"].extend(sorted(records, key=lambda r: r["i"]))
    p.save_json(ROOT / "paired.json", out)


if __name__ == "__main__":
    main()

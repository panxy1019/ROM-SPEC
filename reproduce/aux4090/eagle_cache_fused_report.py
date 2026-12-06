"""Repeat the paired statistics for the site-local EAGLE cache kernel experiment."""

import hashlib
import json
from pathlib import Path
import random
from statistics import median


def main():
    source = Path('eagle_cache_fused_4090.json').read_bytes()
    raw = json.loads(source)
    report = dict(raw_sha256=hashlib.sha256(source).hexdigest(), replicates=6000,
                  bootstrap_unit='independent auxiliary prompt within each output offset', scopes={})
    for offset in (128, 512, 1024):
        cases = [row for row in raw['cases'] if row['offset'] == offset]
        if not cases or len(cases) != len({row['id'] for row in cases}):
            raise ValueError('Expected independent source prompts within each offset')
        comparisons = {}
        for arm in ('native', 'flash96', 'pod96'):
            pair = [(r['arms']['fused96'], r['arms'][arm]) for r in cases]
            ratios = [a['decode_s'] / b['decode_s'] for a, b in pair]
            times = [(a['decode_s'] + a['build_s']) / (b['decode_s'] + b['build_s']) for a, b in pair]
            rng = random.Random(90531 + offset)
            samples = sorted(median(rng.choices(ratios, k=len(ratios)))
                             for _ in range(report['replicates']))
            comparisons[arm] = dict(
                pairs=len(pair), decode_median_ratio=median(ratios),
                decode_ratio_ci95=[samples[149], samples[5849]],
                build_and_decode_median_ratio=median(times),
                memory_median_ratio=median(a['cache_bytes'] / b['cache_bytes'] for a, b in pair),
                whole_proposal_matches=sum(a['tokens'] == b['tokens'] for a, b in pair),
                acceptance_delta=sum(a['accepted'] - b['accepted'] for a, b in pair) / len(pair),
            )
        report['scopes'][str(offset)] = comparisons
    Path('eagle_cache_fused_paired_4090.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

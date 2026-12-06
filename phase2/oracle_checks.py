"""CPU tests for Q8/Q16 replay layout and ideal-path legality."""

import hashlib
import unittest

import torch

from benchmarks.next_sglang_rom import tree_geometry, _Proposal
from phase2.oracle_contract import expected_layout, ideal_candidates
from phase2.oracle_report import perfect_witness


class OracleChecks(unittest.TestCase):
    def test_layout_matches_physical_builder(self):
        plans = [_Proposal([12, 3, 8, 17, 9, 25], [-1, 0, 0, 1, 1, 3]),
                 _Proposal([29, 19], [-1, 0])]
        lengths = [13, 5]
        for cap in (8, 16):
            tokens, mask, positions, retrieve, first, sibling = tree_geometry(
                plans, lengths, cap, torch.device("cpu"))
            offset = 0
            for i, (plan, prefix) in enumerate(zip(plans, lengths, strict=True)):
                window = slice(i * cap, (i + 1) * cap)
                end = offset + cap * (prefix + cap)
                observed = dict(tokens=tokens[window].tolist(), positions=positions[window].tolist(),
                                first=first[i].tolist(), sibling=sibling[i].tolist(), retrieve=retrieve[i].tolist(),
                                mask_sha256=hashlib.sha256(mask[offset:end].numpy().tobytes()).hexdigest())
                self.assertEqual(observed, expected_layout(plan.tokens, plan.parents, prefix, cap, i))
                offset = end

    def test_longest_path_preserves_sibling_uniqueness(self):
        tokens = [12, 3, 8, 17, 9, 25]
        parents = [-1, 0, 0, 1, 1, 3]
        future = [8, 9, 77, 24, 23, 3, 8]
        self.assertEqual(ideal_candidates(tokens, parents, future, 8, 6, 7, chain=False),
                         ([12, 8, 3, 9, 17, 77], parents, [0, 1, 3, 5]))
        self.assertEqual(ideal_candidates(tokens, parents, future, 8, 6, 4, chain=True),
                         ([12, 8, 9, 77], [-1, 0, 1, 2], [0, 1, 2, 3]))

    def test_perfect_draft_rejects_real_target_mismatch(self):
        row = dict(ideal_path=[0, 1, 2], nodes=[0, 1], committed=[14, 20], serial_future=[14, 22, 24],
                   witness=dict(nodes=[0, 1, 2], dtype="torch.float32", serial=[14, 22, 24],
                                winners=[14, 20, 24], top_ids=[[14, 15], [20, 22], [24, 25]],
                                top_scores=[[11., 10.], [10.5, 10.4], [11., 10.]],
                                serial_scores=[11., 10.4, 11.]))
        planned, matched, failure = perfect_witness(row)
        self.assertEqual((planned, matched), (2, 1))
        self.assertEqual((failure["depth"], failure["serial_token"], failure["target_token"]), (2, 22, 20))
        row["witness"]["winners"][1] = 22
        with self.assertRaisesRegex(ValueError, "correct unique ideal child"):
            perfect_witness(row)


if __name__ == "__main__":
    unittest.main()

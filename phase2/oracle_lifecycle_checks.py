"""CPU regression fixtures for cancellation and re-prefill trace lineage."""

from copy import deepcopy
import unittest

from phase2.oracle_contract import digest
from phase2.oracle_lifecycle import validate_trace

RESUME = "life-resume-a"
ABORT = "life-abort-a"
SURVIVOR = "life-abort-b"


def row(rid, tokens, locations, slot):
    return dict(id=rid, input_ids=[1], output_ids=tokens, consumed=len(locations),
                cache=locations, slot=slot, prefix_sha256=digest([1, *tokens]))


def prefill(before, after, retained):
    return [dict(event="life_begin", mode="EXTEND", rows=before),
            dict(event="life_forward", mode="EXTEND", rows=after, retained=retained, graph=False)]


def fixture():
    a = row(RESUME, [], [11], 1)
    r = row(RESUME, [10], [], None)
    b = row(RESUME, [10], [12, 13], 1)
    c = row(ABORT, [], [14], 1)
    d = row(SURVIVOR, [], [15], 2)
    c_begin = row(ABORT, [20], [14], 1)
    d_begin = row(SURVIVOR, [30], [15], 2)
    c_mid = row(ABORT, [20, 21], [14, 16], 1)
    d_mid = row(SURVIVOR, [30, 31], [15, 17], 2)
    c_end = row(ABORT, [20, 21, 22], [14, 16, 18], 1)
    d_end = row(SURVIVOR, [30, 31, 32], [15, 17, 19], 2)
    return [
        dict(event="admitted", id=RESUME, slot=1),
        dict(event="kv_alloc", locs=[11]),
        *prefill([a], [a | {"prefill_next_id": 10}], [11]),
        dict(event="kv_free", locs=[11]),
        dict(event="retired", id=RESUME, slot=1, complete=False),
        dict(event="life_retract", before=a | {"output_ids": [10]}, after=r),
        dict(event="admitted", id=RESUME, slot=1),
        dict(event="kv_alloc", locs=[12, 13]),
        *prefill([b], [b | {"prefill_next_id": 11}], [12, 13]),
        dict(event="kv_free", locs=[12, 13]),
        dict(event="retired", id=RESUME, slot=1, complete=True),
        dict(event="admitted", id=ABORT, slot=1),
        dict(event="admitted", id=SURVIVOR, slot=2),
        dict(event="kv_alloc", locs=[14, 15]),
        *prefill([c, d], [c | {"prefill_next_id": 20}, d | {"prefill_next_id": 30}], [14, 15]),
        dict(event="life_begin", mode="DECODE", rows=[c_begin, d_begin]),
        dict(event="kv_alloc", locs=[16, 17]),
        dict(event="life_forward", mode="DECODE", rows=[c_mid, d_mid], retained=[16, 17], graph=False),
        dict(event="life_abort", id=ABORT, active={ABORT: 2, SURVIVOR: 2}),
        dict(event="life_begin", mode="DECODE", rows=[c_mid, d_mid]),
        dict(event="kv_alloc", locs=[18, 19]),
        dict(event="life_forward", mode="DECODE", rows=[c_end, d_end], retained=[18, 19], graph=False),
        dict(event="kv_free", locs=[14, 16, 18]),
        dict(event="retired", id=ABORT, slot=1, complete=True),
        dict(event="kv_free", locs=[15, 17, 19]),
        dict(event="retired", id=SURVIVOR, slot=2, complete=True),
    ]


class LifecycleChecks(unittest.TestCase):
    def setUp(self):
        self.events = fixture()
        self.requests = {rid: {"input_ids": [1]} for rid in (RESUME, ABORT, SURVIVOR)}
        self.clients = {RESUME: {"output_ids": [10, 11]}, ABORT: {"output_ids": [20, 21, 22]},
                        SURVIVOR: {"output_ids": [30, 31, 32]}}

    def test_retraction_and_abort_cover_actual_transitions(self):
        result = validate_trace(self.events, self.requests, self.clients)
        self.assertEqual(result["retired_requests"], 3)
        self.assertEqual(result["retractions"], {RESUME: 1, ABORT: 0, SURVIVOR: 0})

    def test_reject_repeated_slot_before_free(self):
        broken = deepcopy(self.events)
        slot_allocation = next(event for event in broken if event.get("locs") == [18, 19])
        slot_allocation["locs"] = [16, 19]
        with self.assertRaisesRegex(ValueError, "reissued live KV slots"):
            validate_trace(broken, self.requests, self.clients)

    def test_reject_unobserved_survivor_at_abort(self):
        broken = deepcopy(self.events)
        abort = next(event for event in broken if event["event"] == "life_abort")
        del abort["active"][SURVIVOR]
        with self.assertRaisesRegex(ValueError, "another request was live"):
            validate_trace(broken, self.requests, self.clients)


if __name__ == "__main__":
    unittest.main()

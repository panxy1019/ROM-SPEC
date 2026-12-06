"""SGLang plugin opt-in for the numeric and stopping-boundary probes."""

import json
import os

from benchmarks import next_sglang_rom as rom
from phase2.oracle_logits import logits_witness, register_native
from phase2.oracle_worker import OracleWorker


class BoundaryWorker(OracleWorker):
    def emit(self, event):
        if event["phase"] == "decode":
            live = len(event["rows"])
            bucket = self.model_runner.graph_runner.bs if event["graph"] else live
            if bucket < live:
                raise ValueError("The replayed graph bucket cannot cover the current batch")
            event["processed_width"] = bucket
            event["target_query_rows"] = bucket * self.cap
        super().emit(event)

    def select(self, arm, rows, key):
        if arm != "probe-g0" or any(row["round"] != 0 for row in rows):
            return super().select(arm, rows, key)
        candidates = [self.probes[arm][row["id"]] for row in rows]
        if any(c["prefix_sha256"] != row["prefix_sha256"]
               for c, row in zip(candidates, rows, strict=True)):
            return None, None, {"kind": "probe_miss", "reason": "re-prefilled anchor or prefix differed"}, None
        plans = [rom._Proposal(c["tokens"], c["parents"]) for c in candidates]
        return plans, None, {"kind": "probe"}, candidates

    @staticmethod
    def witness(logits, offset, probe):
        return logits_witness(logits[offset:offset + len(probe["tokens"])], probe["pair_ids"])


def register():
    if native_out := os.environ.get("ROM_PHASE2_NATIVE_LOGITS"):
        register_native(native_out, json.loads(os.environ["ROM_PHASE2_NATIVE_PAIR"]))
        return

    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class VerifiedTree(CustomSpecAlgo):
        def is_ngram(self):
            return True

    @SpeculativeAlgorithm.register("ROMG0", validate_server_args=rom.validate, spec_class=VerifiedTree)
    def factory(_args):
        return BoundaryWorker

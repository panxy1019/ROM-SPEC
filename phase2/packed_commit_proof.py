"""Check terminal tokens and request isolation before running the real pinned verifier."""

from dataclasses import dataclass, field
from collections import Counter
import json
import os
from pathlib import Path
import random

from phase2.packed_commit import commit_selection


@dataclass
class Request:
    limit: int
    stop: set
    require_reasoning: bool
    output_ids: list = field(default_factory=list)
    reasoning: int = 0
    spec_verify_ct: int = 0
    spec_num_correct_drafts: int = 0
    stopped: bool = False
    histogram: Counter = field(default_factory=Counter)

    def update_reasoning_tokens(self, token, end):
        self.reasoning += token != end

    def check_finished(self):
        self.stopped = len(self.output_ids)>=self.limit or self.output_ids[-1] in self.stop

    def finished(self):
        return self.stopped

    def update_spec_correct_drafts_histogram(self,count):
        self.histogram[count]+=1


def check(rng,batch,cap):
    flat=[]
    predicted = [None]*(batch*cap)
    requests = []
    expected = ([],[],[])
    for i in range(batch):
        q = rng.randrange(1,cap+1)
        logical = [i*cap,*rng.sample(range(i*cap+1,(i+1)*cap),q-1)]
        proposed = rng.sample(range(24,300),q)
        for idx,token in zip(logical,proposed,strict=True):
            predicted[idx]=token
        limit = rng.randrange(1,cap+1)
        designated = rng.randrange(0,q+1)
        stop = set() if designated==q else {proposed[designated]}
        keep = min(q,limit,designated+1)
        flat.extend(logical+[-1]*(cap-q))
        requests.append(Request(limit,stop,i%2==0))
        expected[0].extend(logical[:keep])
        expected[1].extend(proposed[:keep])
        expected[2].append(keep-1)
    got=commit_selection(requests,flat,predicted,cap,29)
    assert got==expected
    collected=[]
    for req, count in zip(requests,got[2],strict=True):
        assert req.spec_verify_ct==1 and req.spec_num_correct_drafts==count
        assert req.histogram=={count:1}
        if req.require_reasoning:
            assert req.reasoning==sum(t!=29 for t in req.output_ids)
        collected.extend(req.output_ids)
    assert collected==got[1]


def main():
    rng=random.Random(8859)
    shapes=0
    for batch in (1,2,3,4,8,16):
        for q in (2,3,4,6,8,12,16,28):
            for repetition in range(12):
                check(rng,batch,q)
                shapes+=1
    bad=[Request(1,set(),False),Request(1,set(),False)]
    try:
        commit_selection(bad,[2,-1,2,-1],[1,2,3,4],2,None)
    except ValueError as exc:
        assert "different request" in str(exc)
    else:
        raise AssertionError("A cross-request acceptance should fail")
    out=Path(os.environ["ROM_NEXT_RUN"])
    (out/"packed_commit_proof.json").write_text(json.dumps(dict(cases=shapes,cross_request_rejected=True)))
    print(f"Validated {shapes} variable-width terminal and reasoning commit cases.")


if __name__=="__main__":
    main()

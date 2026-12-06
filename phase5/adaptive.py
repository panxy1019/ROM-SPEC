"""Batch-wide measured-cost scheduling for the eager target tree verifier."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import mkdtemp

from benchmarks.paired_rom import file_digest, save_json
from src.beam import BeamSettings


LOGGER = logging.getLogger(__name__)
VERSION = "p5-adaptive-verifier-1"
SHAPES = {"112": (1,1,2), "213": (2,1,3), "314": (3,1,4), "516": (5,1,6), "426": (4,2,6)}
BUCKETS = (1,4,16)


def add_flags(parser):
    parser.add_argument("--phase5-policy", type=Path)


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != VERSION or set(data.get("buckets",{})) != {"1","4","16"}:
        raise ValueError("Unexpected verification scheduler cost table")
    arm = data["buckets"]["1"]
    if not 2 <= len(arm) <= len(SHAPES) or any(set(row)!=set(arm) for row in data["buckets"].values()):
        raise ValueError("Every active-request bucket needs the same alternative shapes")
    if not set(arm).issubset(SHAPES) or any(v["round_s"]<=0 or v["accepted"]<=0
                                          for row in data["buckets"].values() for v in row.values()):
        raise ValueError("The measured verifier shape and round costs must be valid")
    return data


def configure(family, argv, env, receipt, args):
    for key in ("ROM_P5_POLICY","ROM_P5_POLICY_USAGE"):
        env.pop(key,None)
    if not args.phase5_policy:
        return
    if (family!="rom" or "ROM_V3_CHECKPOINT" not in env or "--disable-cuda-graph" not in argv
        or "--disable-overlap-schedule" not in argv or env.get("ROM_V3_AUDIT")):
        raise ValueError("Use the verified latent cache and synchronous eager target for adaptive geometry")
    if ("--attention-backend" not in argv
            or argv[argv.index("--attention-backend") + 1] != "triton"):
        raise ValueError("Adaptive verification requires the pinned Triton target attention backend")
    path=args.phase5_policy.resolve(strict=True)
    config=load(path)
    supported=set(config["buckets"]["1"])
    maximum=int(argv[argv.index("--speculative-num-draft-tokens")+1])
    if maximum<max(SHAPES[name][2] for name in supported):
        raise ValueError("Reserve scheduler capacity for the largest selectable physical width")
    # Keep qualification I/O local and flush once per finished request.
    if not getattr(args,"preflight",False):
        raw=Path(mkdtemp(prefix="rom-v4-geometry-",dir="/tmp"))/"verifier_usage.jsonl"
        env.update(ROM_P5_POLICY=str(path),ROM_P5_POLICY_USAGE=str(raw))
    receipt["phase5_policy"]=dict(sha256=file_digest(path),config=config,physical_width_max=maximum)


def finish(env,out):
    name=env.get("ROM_P5_POLICY_USAGE")
    if name is None:
        return {}
    path=Path(name)
    if not path.is_file():
        path.parent.rmdir()
        return {}
    output=out/path.name
    copyfile(path,output)
    path.unlink()
    path.parent.rmdir()
    result=defaultdict(deque)
    for line in output.read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        result[row["rid"]].append(row)
    return result


def counts(usage,rids,claimed):
    if not usage:
        raise ValueError("Adaptive run has no actual verifier slot receipts")
    aggregate=Counter()
    for rid in rids:
        if not usage[rid]:
            raise ValueError(f"Missing adaptive geometry receipt for {rid}")
        row=usage[rid].popleft()
        aggregate.update(row["shapes"])
    if sum(aggregate.values())!=claimed:
        raise ValueError("Actual adaptive decode calls disagree with target sequence-slot passes")
    return dict(physical_rows=sum(SHAPES[shape][2]*n for shape,n in aggregate.items()),shapes=aggregate)


class Scheduler:
    def __init__(self,worker,path,output):
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from phase4.serving_runtime import Replay

        self.worker=worker
        self.runtime=worker.v3_runtime
        self.target_attention=worker.model_runner.attn_backend
        if (not isinstance(self.target_attention,TritonAttnBackend)
                or self.target_attention.num_draft_tokens!=worker.cap):
            raise ValueError("Expected a single Triton target backend with the reserved verifier width")
        self.cost=load(Path(path))["buckets"]
        self.alternatives={}
        for name in self.cost["1"]:
            d,lanes,cap=SHAPES[name]
            settings=BeamSettings(lanes,d,worker.settings.branch_margin)
            self.alternatives[name]=(cap,settings,Replay(self.runtime.model,settings,self.runtime.replay.path))
        self.output=Path(output).open("a",encoding="utf-8",buffering=1)
        self.last={}
        self.hold={}
        self.ewma={}
        LOGGER.info("ROM-Spec v4 adaptive physical verification enabled with %s",sorted(self.alternatives))

    def bucket(self,n):
        return str(next(x for x in BUCKETS if n<=x))

    def choose(self,batch,before):
        n=len(before)
        key=self.bucket(n)
        ratio=self.ewma.get(key,1.)
        remaining=batch.token_to_kv_pool_allocator.available_size()
        mean_prefix=sum(before)/n
        # Charge proportionally to the extra physical query rows in a long-prefix batch.
        penalty=min(.50,max(0.,mean_prefix-512.)/16384)
        capacity_headroom=max(1.,remaining/max(1,n))
        table=self.cost[key]
        scores={}
        for name,row in table.items():
            cap=SHAPES[name][2]
            prospective=1+min(cap-1,row["accepted"]*ratio)
            width_penalty=1+penalty*cap/2+max(0.,8-capacity_headroom)/8*(cap-2)
            scores[name]=prospective/(row["round_s"]*width_penalty)
        best=max(scores,key=scores.get)
        current=self.last.get(key)
        if (current and (self.hold[key]>0 or scores[current]*1.05>=scores[best])
            and remaining>=n*SHAPES[current][2]):
            return current
        if best!=current:
            self.last[key]=best
            self.hold[key]=8
        return best

    @contextmanager
    def apply(self,name):
        worker=self.worker
        attention=self.target_attention
        original=(worker.cap,worker.settings,self.runtime.replay,attention.num_draft_tokens)
        worker.cap,worker.settings,self.runtime.replay=self.alternatives[name]
        # Eager Triton builds query and tree-mask offsets from the active physical width.
        attention.num_draft_tokens=worker.cap
        try:
            yield
        finally:
            worker.cap,worker.settings,self.runtime.replay,attention.num_draft_tokens=original

    def observe(self, name, requests, accepted):
        key=self.bucket(len(requests))
        observed=(sum(accepted)/len(accepted))/self.cost[key][name]["accepted"]
        ratio=min(2.,max(.2,observed))
        self.ewma[key]=.95*self.ewma.get(key,1.)+.05*ratio
        self.hold[key]=max(0,self.hold[key]-1)
        for req in requests:
            usage=getattr(req,"rom_v4_geometry_usage",None)
            if usage is None:
                usage=Counter()
                req.rom_v4_geometry_usage=usage
            usage[name]+=1
            if req.finished():
                self.output.write(json.dumps(dict(rid=req.rid,shapes=usage),separators=(",",":"))+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("C2","AR3"),default="C2")
    parser.add_argument("--no-tree",action="store_true")
    args=parser.parse_args()

    out=Path(os.environ["ROM_NEXT_RUN"])
    signals={}
    tables={str(width):{} for width in BUCKETS}
    prototypes=[name for name in SHAPES if not (args.no_tree and name=="426")]
    for name in prototypes:
        run=Path(f"results/raw/P5-R1-geometry-{args.model}-{name}-001")
        if (run/"status").read_text().strip()!="passed":
            raise ValueError(f"Planning requires a live completed shape run at {run}")
        path=run/"horizon_results.json"
        data=json.loads(path.read_text(encoding="utf-8"))
        if data["protocol"]["cap"]!=SHAPES[name][2]:
            raise ValueError(f"Measured geometry does not match {name}")
        signals[name]=file_digest(path)
        for width in BUCKETS:
            rows=[x for x in data["cases"] if x["width"]==width]
            tables[str(width)][name]=dict(
                round_s=median(x["seconds"]*width/x["verification_row_passes"] for x in rows),
                accepted=sum(x["accepted_drafts"] for x in rows)/sum(x["verification_row_passes"] for x in rows),
                paired_groups=len(rows))
    path=out/"adaptive_policy.json"
    save_json(path,dict(version=VERSION,model=args.model,buckets=tables,signals=signals,
        scope="Short development panel with whole-wall round proxy. Long-prefix/KV-headroom continuous penalty. "
              "Acceptance EWMA and 8-round, 5% hysteresis use only past verified outputs. Native is separately measured."))
    load(path)
    print(json.dumps(tables),flush=True)


if __name__=="__main__":
    main()

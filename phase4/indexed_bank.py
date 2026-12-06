"""Fast, immutable trajectory tensors and causal window/anchor selection."""
import json
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest

D0_BANK = Path("results/raw/P3-R2-context-bank-001/bank.pt")
CORE = ("z","layers","token","position","winner")
TEACHER = ("top_ids","top_logit","short_lse","distill","short_top","replay_winner")
OFFSETS = (0,12,32,128,256,512,1024)


class Bank:
    def __init__(self, stores, split, *, rank, device, want_teacher=True, use_d0=False, truncate=None):
        files = []
        self.eos = torch.tensor([151643,151645],device=device)
        self.records = []
        self.device = device
        if use_d0:
            if stores or rank!=128:
                raise ValueError("Use original D0 by itself, with the original rank128")
            before = torch.load(D0_BANK,map_location="cpu",mmap=True,weights_only=True)[split]
            self.d = {k:before[k].to(device) for k in CORE}
            order,count = before["trajectory"].unique_consecutive(return_counts=True)
            self.boundary = [0]+count.cumsum(0).tolist()
            self.records = [dict(id=before["records"][int(x)]["prompt_id"],
                                 group=before["records"][int(x)]["document_id"],
                                 domain=before["records"][int(x)]["domain"],
                                 prompt_length=before["records"][int(x)]["prompt_length"])
                            for x in order]
            self.rooted = before["greedy_prefix"].to(device)
            self.identity = [str(D0_BANK)]
        else:
            for run in stores:
                folder = Path(run)
                bank = json.loads((folder/"bank_manifest.json").read_text())
                files.extend((folder/x["file"],x["rows"],bank["basis_sha256"]) for x in bank["files"] if x["split"]==split)
            if not files or len({row[2] for row in files}) != 1:
                raise ValueError(f"Missing or inconsistent {split} feature shards")
            self.basis_sha = files[0][2]
            self.identity = [str(row[0]) for row in files]
            fields = CORE + (("short_top","replay_winner") if split!="train" else ())
            if split=="train" and want_teacher:
                fields = (*fields, *TEACHER[:4])
            n_all = sum(row[1] for row in files)
            self.d = {}
            self.boundary = [0]
            root = []
            first = 0
            seen = set()
            for path,n,_ in files:
                raw = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
                if raw["boundaries"][-1].item()!=n or raw["z"].shape[1]<rank:
                    raise ValueError(f"Sharded position count or rank mismatch {path}")
                for k in fields:
                    x=raw[k]
                    if k=="z":
                        x=x[:,:rank]
                    if k not in self.d:
                        self.d[k]=torch.empty((n_all,*x.shape[1:]),dtype=x.dtype,device=device)
                    self.d[k][first:first+n].copy_(x)
                for a,b,rec in zip(raw["boundaries"][:-1],raw["boundaries"][1:],raw["records"],strict=True):
                    if rec["id"] in seen:
                        raise ValueError("Duplicated prompt/document across data shards")
                    seen.add(rec["id"])
                    self.records.append(rec)
                    self.boundary.append(first+int(b))
                    root.append(rec["prompt_length"]-1)
                first+=n
            self.rooted = self.d["winner"]>=0
        for key in ("token","position","winner","top_ids","short_top","replay_winner"):
            if key in self.d and key in ("token","winner","position"):
                self.d[key]=self.d[key].to(dtype=torch.long)
        bounds = torch.tensor(self.boundary,device=device)
        count = bounds.diff()
        self.trajectory = torch.repeat_interleave(torch.arange(len(count),device=device),count)
        roots = torch.tensor([r["prompt_length"]-1 for r in self.records],device=device)
        self.from_root = self.d["position"]-roots[self.trajectory]
        self.inherited_offsets = torch.tensor([r.get("inherited_output_tokens",0) for r in self.records],
                                              device=device)
        if truncate:
            self.max_anchors = int(truncate)
        else:
            self.max_anchors = None

    def train_window_sets(self, horizon):
        length = len(self.trajectory)
        if length<=horizon:
            raise ValueError("No complete latent rollout windows")
        leading = torch.arange(length-horizon,device=self.device)
        row = leading+horizon
        has_support = self.d["winner"][row]>=0
        paired = ((self.trajectory[leading]==self.trajectory[row]) &
                  (self.d["position"][row]-self.d["position"][leading]==horizon))
        given = self.from_root[leading]>=0
        keep = leading[has_support & paired & given]
        if not len(keep):
            raise ValueError("No legal windows at this horizon")
        on = self.rooted[keep+horizon]
        return keep[on], keep[~on]

    def history(self, anchors, h):
        relative = torch.arange(1-h,1,device=self.device)
        raw = anchors[:,None]+relative
        idx = raw.clamp_min(0)
        pos = self.d["position"][idx]
        valid = ((raw>=0) & (self.trajectory[idx]==self.trajectory[anchors,None]) &
                 (pos==self.d["position"][anchors,None]+relative))
        return idx,pos.masked_fill(~valid,-1)

    def roots(self, offsets, horizon):
        edge = torch.arange(1, horizon+1,device=self.device)
        anchors = torch.isin(self.from_root,torch.as_tensor(offsets,device=self.device))
        rows = (anchors & (self.d["winner"]>=0) & self.rooted &
                ~torch.isin(self.d["winner"],self.eos)).nonzero().flatten()
        future = (rows[:,None]+edge).clamp_max(len(self.trajectory)-1)
        valid = ((self.trajectory[future]==self.trajectory[rows,None])
                 & (self.d["position"][future]==self.d["position"][rows,None]+edge)
                 & (self.d["winner"][future]>=0) & self.rooted[future])
        enabled = valid[:,0]
        rows, future, valid = rows[enabled],future[enabled],valid[enabled]
        return rows,future,valid

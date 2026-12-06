"""Opt-in verified-prefix ROM KV and proposal replay for the existing SGLang worker."""

from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.paired_rom import file_digest
from phase2.device_geometry import DevicePlans
from phase3.context_runtime import tail_indexes
from phase4.attention_rom import Architecture, AttentionROM
from phase4.draft import beam
from phase4.latent_kv import BranchScratch, CommittedRing, KV
from phase4.teacher_bank import D0, project_hidden


LOGGER = logging.getLogger(__name__)
BUCKETS = (1, 2, 4, 8, 16)


def bytes_for(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


class Replay:
    """Shared weights, fixed-bucket feeds and private ephemeral branch memory."""

    def __init__(self, model, settings, receipt=None):
        self.model = model
        self.settings = settings
        self.path = receipt
        self.cache = {}
        self.replayed = set()

    def scratch(self, x):
        a = self.model.arch
        if self.model.predicted_cache:
            return BranchScratch(len(x), 1 + self.settings.depth*self.settings.width,
                                 a.layers, a.kv_heads, self.model.head_dim, device=x.device, dtype=x.dtype)
        return None

    def roll(self, x, token, position, width, *known, scratch):
        return beam(self.model, x, token, position, KV(*known) if known else None, width,
                    depth=self.settings.depth, lanes=self.settings.width,
                    margin_limit=self.settings.branch_margin, scratch=scratch)

    def emit(self, **data):
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(data, separators=(",", ":")) + "\n")

    def __call__(self, z, anchors, position, widths, known):
        inputs = (z, anchors, position, widths)
        if known is not None:
            inputs += (known.key, known.value, known.position)
        if self.path is None:
            return self.roll(*inputs, scratch=self.scratch(z))
        n = len(z)
        bucket = next(i for i in BUCKETS if n <= i)
        if bucket not in self.cache:
            start = perf_counter()
            reserve = torch.cuda.memory_reserved(z.device)
            static = tuple(t.new_zeros((bucket, *t.shape[1:])) for t in inputs)
            if known is not None:
                static[-1].fill_(-1)
            scratch = self.scratch(static[0])
            for dst, src in zip(static, inputs, strict=True):
                dst[:n].copy_(src)
            stream = torch.cuda.Stream(device=z.device)
            stream.wait_stream(torch.cuda.current_stream(z.device))
            with torch.cuda.stream(stream):
                self.roll(*static, scratch=scratch)
                self.roll(*static, scratch=scratch)
            torch.cuda.current_stream(z.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.roll(*static, scratch=scratch)
            self.cache[bucket] = graph, static, result, scratch
            branch=bytes_for((scratch.key,scratch.value,scratch.position,scratch.parent,scratch.rows)) if scratch else 0
            self.emit(event="capture", bucket=bucket, seconds=perf_counter()-start,
                      additional_reserved_bytes=torch.cuda.memory_reserved(z.device)-reserve,
                      static_feed_and_result_bytes=bytes_for((*static,result)),branch_scratch_bytes=branch)
        graph, static, result, _scratch = self.cache[bucket]
        for dst, src in zip(static, inputs, strict=True):
            dst[:n].copy_(src)
        static[3][n:].zero_()
        if known is not None:
            static[-1][n:].fill_(-1)
        graph.replay()
        if bucket not in self.replayed:
            self.emit(event="first_replay", active=n, bucket=bucket)
            self.replayed.add(bucket)
        return result[:n]


class Runtime:
    def __init__(self, worker, model, basis, middle):
        self.model, self.basis, self.worker = model, basis, worker
        self.device = worker.device
        self.pool = worker.model_runner.req_to_token_pool
        self.pending = None
        self.recording = False
        self.graph_layers = getattr(worker.model_runner, "rom_graph_layers", ())
        self.witness=None
        witness_path=os.environ.get("ROM_P5_WITNESS_DIR")
        if witness_path:
            from phase5.live_prefix import Witness
            self.witness=Witness(witness_path)
        self.audit = os.environ.get("ROM_V3_AUDIT")
        self.ring = None
        if model.use_cache:
            arch = self.model.arch
            if hasattr(model,"memory"):
                from phase5.multiscale import SummaryRing
                self.ring=SummaryRing(self.pool.size+1,arch,model.memory,model.head_dim,model.frequency,
                                      device=self.device,dtype=model.embed.dtype)
            else:
                self.ring=CommittedRing(self.pool.size+1,arch.history,arch.layers,arch.kv_heads,
                                         model.head_dim,device=self.device,dtype=model.embed.dtype)
            self.encoder = middle["encoder"].float().to(self.device)
            self.mean = middle["mean"].float().to(self.device)
            layers = middle["layer_indices"]
            target = worker.model_runner.model
            if self.graph_layers:
                if tuple(layers) != self.graph_layers:
                    raise ValueError("Target graph and ROM feature coordinates differ")
            else:
                target.set_dflash_layers_to_capture(layers)
            if target.model.layers_to_capture != [i+1 for i in layers]:
                raise ValueError("Target capture indices do not match the training bank")
            target.logits_processor.register_forward_pre_hook(self.capture)
            free_target = self.pool.free

            def free(req):
                lease = getattr(req, "rom_v3_lease", None)
                if lease is not None:
                    if self.ring.slot(lease) != req.req_pool_idx:
                        raise ValueError("The ROM ring must retire the same request slot as target KV")
                    self.ring.release(lease)
                    req.rom_v3_lease = None
                    self.note("free", req, slot=lease.slot, generation=lease.generation)
                return free_target(req)

            self.pool.free = free
        graph = os.environ.get("ROM_V3_GRAPH") == "1"
        dest = Path(os.environ["ROM_PHASE2_CAPTURE_LOG"]) if graph else None
        self.replay = Replay(model, worker.settings, dest)
        if self.ring is not None:
            one = sum(x[0].numel()*x.element_size() for x in (self.ring.key,self.ring.value,self.ring.position))
            LOGGER.info("ROM v3 verified cache bytes/request=%d preallocated_rows=%d", one, len(self.ring.end))

    def note(self, event, req, **values):
        if self.audit:
            with open(self.audit, "a", encoding="utf-8") as audit:
                audit.write(json.dumps(dict(event=event, rid=req.rid, **values))+"\n")

    def encode(self, hidden):
        rank = self.model.arch.rank
        # The first 128 coordinates are exactly the original POD basis.
        if rank == self.worker.rom.rank:
            return self.worker.rom.encode(hidden)
        return project_hidden(self.basis, hidden, rank)

    def capture(self, _processor, inputs):
        ids, hidden, _, batch, auxiliary, *_ = inputs
        if self.graph_layers and batch.forward_mode.is_target_verify():
            return None
        if self.recording:
            if self.pending is not None or auxiliary is None or len(auxiliary) != len(self.encoder):
                raise ValueError("Expected one target pass with the original trained feature layers")
            self.pending = ids, hidden, auxiliary
        # Target logits and unmodified final hidden are still returned to the full verifier.
        if auxiliary is not None:
            return (*inputs[:4], None, *inputs[5:])
        return None

    def forward(self, target, batch, **kwargs):
        if self.ring is None:
            return target.forward_batch_generation(batch, **kwargs)
        if self.pending is not None:
            raise ValueError("An uncommitted target capture cannot be replaced")
        self.recording = True
        try:
            result = target.forward_batch_generation(batch, **kwargs)
        finally:
            self.recording = False
        if self.pending is None and self.graph_layers and kwargs.get("is_verify"):
            output = result.logits_output
            packed = output.hidden_states
            hidden_size = self.worker.model_runner.model_config.hidden_size
            expected = (batch.input_ids.numel(), hidden_size * (1 + len(self.graph_layers)))
            if packed is None or packed.shape != expected:
                raise ValueError("The target graph returned misaligned verified feature rows")
            final, *auxiliary = packed.split(hidden_size, dim=-1)
            self.pending = batch.input_ids, final, auxiliary
            output.hidden_states = final
        if self.pending is None:
            raise ValueError("The target did not return verified ROM feature rows")
        if self.witness and kwargs.get("is_verify"):
            self.witness.logits(result)
        return result

    def check_tokens(self,index,expected):
        if self.audit:
            ids=self.pending[0].index_select(0,index.flatten().long()).tolist()
            if ids!=expected:
                raise ValueError("The selected hidden/KV rows do not describe the actual consumed tokens")

    def observations(self, index, position, expected):
        ids, final, middle = self.pending
        self.pending = None
        if len(ids) != expected or len(final) != expected or any(len(x) != expected for x in middle):
            raise ValueError("Recorded rows do not belong to the full target batch")
        take = index.flatten()
        shape = index.shape
        z = self.encode(final.index_select(0, take)).reshape(*shape, -1).to(self.model.embed)
        m = torch.stack([(x.index_select(0,take).float()-mean) @ weight
                         for x, mean, weight in zip(middle,self.mean,self.encoder,strict=True)],dim=1)
        encode=getattr(self.model,"encode_observations",self.model.encode_history)
        return encode(z,m.reshape(*shape,2,32).to(self.model.embed),
                      ids.index_select(0,take).reshape(shape),position)

    def prefill(self, requests, ends):
        if self.ring is None:
            return
        if not requests or min(ends) < 1:
            raise ValueError("A full, nonempty prefill is required")
        h = self.model.arch.history
        index, valid = tail_indexes(ends, h, self.device)
        end = torch.tensor(ends, device=self.device, dtype=torch.long)
        position = (end[:, None] - h + torch.arange(h,device=self.device)).masked_fill(~valid, -1)
        if self.audit:
            ids=[]
            for req,stop in zip(requests,ends,strict=True):
                prefix=[*req.origin_input_ids,*req.output_ids]
                if len(prefix)!=stop:
                    raise ValueError("Full prefill does not describe the target's consumed token sequence")
                ids.extend(prefix[-h:])
            self.check_tokens(index[valid],ids)
        known = self.observations(index, position, sum(ends))
        for i, (req, stop) in enumerate(zip(requests,ends,strict=True)):
            # Target slot 0 is padding; real requests lease rows 1..size.
            if req.req_pool_idx is None or not 0 < req.req_pool_idx <= self.pool.size:
                raise ValueError("Invalid target prefill slot")
            if self.ring.owners[req.req_pool_idx] is not None:
                raise ValueError("Complete prefill received an already owned ROM memory row")
            lease = self.ring.claim(req.req_pool_idx, f"{req.rid}@{id(req)}")
            req.rom_v3_lease = lease
            retain = min(h,stop)
            self.ring.commit(lease, KV(*(v[i:i+1,-retain:] for v in (known.key,known.value,known.position))),
                             start=stop-retain, reset=True, validate=False)
            self.note("prefill", req, slot=lease.slot, generation=lease.generation, end=stop, retained=retain)

    def leases(self, requests, before):
        leases = [req.rom_v3_lease for req in requests]
        for req, lease, start in zip(requests,leases,before,strict=True):
            if self.ring.slot(lease) != req.req_pool_idx or self.ring.end[lease.slot] != start:
                raise ValueError("The ROM history does not identify the current request and committed prefix")
        return leases

    def commit(self, requests, before, after, accepted, cap):
        if self.ring is None:
            return
        counts = [end - start for start,end in zip(before,after,strict=True)]
        if min(counts) < 1 or max(counts) > cap or sum(counts) != accepted.numel():
            raise ValueError("Only actual accepted rows can update committed ROM KV")
        leases = self.leases(requests, before)
        # The accepted list is contiguous in request order. Retain just the final H
        # values if a future physical verification width exceeds the ring size.
        rows, positions = [], []
        for lease, start, end in zip(leases,before,after,strict=True):
            positions.extend(range(start,end))
            rows.extend([lease.slot]*(end-start))
        packed = torch.tensor((rows,positions), device=self.device, dtype=torch.long)
        if self.audit:
            ids=[]
            for req,start,end in zip(requests,before,after,strict=True):
                prefix=[*req.origin_input_ids,*req.output_ids[:-1]]
                if len(prefix)!=end:
                    raise ValueError("The verified request does not have exactly one pending target token")
                ids.extend(prefix[start:end])
            self.check_tokens(accepted,ids)
        obs = self.observations(accepted.flatten().long().unsqueeze(0), packed[1:2], len(requests)*cap)
        self.ring.commit_many(leases, counts, packed[0], obs, starts=before)
        for req, lease, start, end in zip(requests,leases,before,after,strict=True):
            self.note("commit", req, slot=lease.slot, generation=lease.generation, start=start, end=end)
        if self.witness:
            self.witness.finish(before,after,accepted,cap)

    def prepare(self, batch, prefix):
        z, anchors, widths, _ = self.worker.prepare_inputs(batch, prefix)
        depth, lanes = self.worker.settings.depth, self.worker.settings.width
        if max(widths):
            known = self.ring.read(self.leases(batch.reqs,prefix)) if self.ring is not None else None
            seed=z.to(self.model.embed)
            packed=self.replay(seed,anchors,batch.seq_lens.long()-1,anchors.new_tensor(widths),known)
            if self.witness and known is not None:
                self.witness.propose(batch,prefix,seed,anchors,widths,known,packed,(depth,lanes,self.worker.cap))
        else:
            packed = anchors.new_zeros((len(widths),3*depth*lanes+2))
        return DevicePlans(packed,anchors,batch.seq_lens,depth,lanes)


def setup(worker, archive, checkpoint):
    if not worker.packed_commit or os.environ.get("ROM_PHASE2_DEVICE_GEOMETRY") != "1":
        raise ValueError("ROM v3 requires the verified Phase II device geometry and packed commit")
    record = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    conf = record["config"]
    if conf["base_sha256"] != file_digest(archive):
        raise ValueError("The v3 checkpoint belongs to a different original ROM")
    basis = middle = None
    if conf["basis_sha256"]:
        p = Path(os.environ.get("ROM_V3_BASIS", conf["basis_path"]))
        if conf["basis_sha256"] != file_digest(p):
            raise ValueError("ROM v3 requires the exact training POD and shortlist artifact")
        basis = torch.load(p,map_location="cpu",mmap=True,weights_only=True)
        basis["projection"] = {key: t.to(worker.device) for key,t in basis["projection"].items()}
        middle = basis["middle"]
    arch = Architecture(**conf["architecture"])
    if arch.kind != "base" and middle is None:
        p = Path(os.environ.get("ROM_V3_D0_SOURCE",D0))
        middle = torch.load(p,map_location="cpu",mmap=True,weights_only=True)["projection"]
    make=AttentionROM
    extra={}
    if "memory" in conf:
        from phase5.multiscale import Memory, MultiScaleC2
        make=MultiScaleC2
        extra["memory"]=Memory(**conf["memory"])
    model=make(worker.rom,arch,teacher_basis=basis,shortlist_count=int(conf["shortlist_count"]),**extra)
    model.load_state_dict(record["weights"])
    dtype = dict(bfloat16=torch.bfloat16,float32=torch.float32)[os.environ.get("ROM_V3_DTYPE","bfloat16")]
    # Keep absolute-position rotation frequencies at training precision even for a BF16 drafter.
    frequency = model.frequency if model.use_cache else None
    model = model.to(device=worker.device,dtype=dtype).eval()
    if frequency is not None:
        model.frequency=frequency.to(worker.device,dtype=torch.float32)
    runtime = Runtime(worker,model,basis,middle)
    runtime.arm = conf['arm']
    projection=tuple(basis["projection"].values()) if basis else ()
    if runtime.ring is not None:
        projection+=runtime.encoder,runtime.mean
    ring=runtime.ring
    ring_tensors=(ring.storage() if hasattr(ring,"storage") else (ring.key,ring.value,ring.position)) if ring else ()
    runtime.replay.emit(event="loaded",arm=conf["arm"],architecture=asdict(arch),memory=conf.get("memory"),
                        dtype=str(dtype),checkpoint_sha256=file_digest(checkpoint),
                        parameter_bytes=bytes_for(model.parameters()),
                        frozen_buffer_bytes=bytes_for(model.buffers()),
                        projection_bytes=bytes_for(projection),
                        committed_ring_bytes=bytes_for(ring_tensors))
    LOGGER.info("ROM v3 active arm=%s checkpoint=%s arch=%s draft_dtype=%s",
                conf["arm"],file_digest(checkpoint),arch,dtype)
    return runtime

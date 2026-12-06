"""Fixed-cap ROM proposer for the pinned SGLang v1 target verifier."""
import json
import logging
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest
from src.beam import BeamSettings
from src.rom import ROMSpec, ROMState
from src.tensor_beam import expand_tensor_tree
from src.verify import _Proposal

LOGGER = logging.getLogger(__name__)
ARCHIVE = Path("artifacts/qwen-scaled.pt")
REFERENCE=Path("assets/legacy/paired-qwen-refined-original-b1.json")
DEPTH, LANES, VOCAB = 6,8,8192
PHYSICAL_CAPS=(8,16,28)


def tree_geometry(plans, lengths, cap, device):
    """Build the existing full-mask tree contract, with excluded padding slots."""
    tokens, positions, first, sibling, masks = [], [], [], [], []
    for plan,prefix in zip(plans,lengths,strict=True):
        valid=len(plan.tokens)
        if not 0<valid<=cap or len(plan.parents)!=valid or plan.parents[0]!=-1:
            raise ValueError("Invalid ROM root or query cap")
        tokens.append(plan.tokens + [0]*(cap-valid))
        mask=torch.zeros((cap,prefix+cap),dtype=torch.bool)
        mask[:,:prefix]=True
        children=[[] for _ in range(cap)]
        chain=[]
        for node,parent in enumerate(plan.parents):
            if node and not 0<=parent<node:
                raise ValueError("ROM proposals must be topologically ordered")
            if node:
                children[parent].append(node)
            path=(chain[parent] if node else [])+[node]
            chain.append(path)
            mask[node,[prefix+j for j in path]]=True
        for node in range(valid,cap):
            # The dummy query sees itself but never belongs to a verification path.
            mask[node,prefix+node]=True
        next_child=[c[0] if c else -1 for c in children]
        next_sibling=[-1]*cap
        for family in children:
            for left,right in zip(family,family[1:]):
                next_sibling[left]=right
        positions.append([prefix+len(path)-1 for path in chain]+[prefix]*(cap-valid))
        first.append(next_child)
        sibling.append(next_sibling)
        masks.append(mask.flatten())
    convert=lambda a: torch.tensor(a,dtype=torch.long,device=device)
    global_index=torch.arange(len(plans)*cap,device=device).reshape(len(plans),cap)
    return (convert(tokens).flatten(),torch.cat(masks).to(device),convert(positions).flatten(),
            global_index,convert(first),convert(sibling))


def validate(args):
    if (args.speculative_num_draft_tokens not in PHYSICAL_CAPS or args.tp_size!=1 or args.dp_size!=1
            or args.page_size!=1 or not args.disable_overlap_schedule or args.enable_mixed_chunk
            or args.chunked_prefill_size not in (-1,None)):
        raise ValueError("ROMNEXT pilot requires one GPU, page size 1, a registered fixed cap and complete prefills")
    args.speculative_eagle_topk=LANES
    args.speculative_num_steps=DEPTH


def register():
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class VerifiedTree(CustomSpecAlgo):
        def is_ngram(self):
            # Select the upstream target's v1 generic tree/KV contract.
            return True

    @SpeculativeAlgorithm.register("ROMNEXT",validate_server_args=validate,spec_class=VerifiedTree)
    def factory(_args):
        return ROMNextWorker


class ROMNextWorker:
    """Consume only target-verified hidden states. All decisions use target logits."""

    def __init__(self,server_args,gpu_id,tp_rank,dp_rank,moe_ep_rank,attn_cp_rank,moe_dp_rank,nccl_port,target_worker):
        self.target_worker=target_worker
        self.model_runner=target_worker.model_runner
        self.device=torch.device("cuda",gpu_id)
        self.cap=server_args.speculative_num_draft_tokens
        fingerprint=json.loads(REFERENCE.read_text())["rom_settings"]["sha256"]
        if file_digest(ARCHIVE)!=fingerprint:
            raise ValueError("The ROM archive differs from the frozen Qwen3-8B weights")
        self.rom=ROMSpec.load(ARCHIVE,device=self.device,dtype=torch.float32)
        if self.rom.requires_middle or self.rom.requires_history:
            raise ValueError("ROMNEXT consumes one verified final-layer row per request")
        # The certificate-free pilot uses the ordinary prefix-closed beam.
        self.rom.config.pop("tree_query_budget",None)
        self.shortlist=self.rom.shortlist_ids(size=VOCAB)
        self.head=self.rom.prepare_head(self.shortlist)
        self.settings=BeamSettings(LANES,DEPTH,6.0)
        self.trace_path=os.environ.get("ROM_NEXT_SERVING_TRACE")
        self.packed_commit=os.environ.get("ROM_PHASE2_PACKED_COMMIT")=="1"
        self.context_runtime=None
        checkpoint=os.environ.get("ROM_V2_CHECKPOINT")
        if checkpoint:
            from phase3.context_runtime import setup_context

            self.context_runtime=setup_context(self,ARCHIVE,checkpoint)
        self.v3_runtime=None
        v3_checkpoint=os.environ.get("ROM_V3_CHECKPOINT")
        if v3_checkpoint:
            if checkpoint:
                raise ValueError("Enable either ROM v2 or v3, not both")
            if os.environ.get("ROM_P5_EAGLE_CONTEXT"):
                from phase5.eagle_serving import setup
                self.v3_runtime=setup(self,v3_checkpoint)
            else:
                from phase4.serving_runtime import setup
                self.v3_runtime=setup(self,ARCHIVE,v3_checkpoint)
        self.adaptive=None
        path=os.environ.get("ROM_P5_POLICY")
        if path:
            from phase5.adaptive import Scheduler
            self.adaptive=Scheduler(self,path,os.environ["ROM_P5_POLICY_USAGE"])
        LOGGER.info("ROMNEXT loaded with maximum physical verification cap %d",self.cap)

    def clear_cache_pool(self):
        return None

    def update_weights_from_tensor(self, recv_req):
        return self.target_worker.update_weights_from_tensor(recv_req)

    def write_trace(self, details):
        if self.trace_path:
            with open(self.trace_path,"a") as fh:
                fh.write(json.dumps(details,separators=(",",":"))+"\n")

    def store_verified(self, requests, hidden, consumed):
        if hidden.ndim!=2 or len(hidden)!=len(requests):
            raise ValueError("The target did not return one verified row per request")
        latent=self.v3_runtime.encode(hidden) if self.v3_runtime is not None else self.rom.encode(hidden)
        for req,z,count in zip(requests,latent,consumed,strict=True):
            req.rom_next_state=(int(count),z.detach().clone())

    def prefill(self,batch):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        worker_batch=batch.get_model_worker_batch()
        worker_batch.capture_hidden_mode=CaptureHiddenMode.LAST
        runtime=self.v3_runtime or self.context_runtime
        if runtime is None:
            result=self.target_worker.forward_batch_generation(worker_batch)
        else:
            result=runtime.forward(self.target_worker,worker_batch)
        hidden=result.logits_output.hidden_states
        ends=batch.seq_lens_cpu.tolist()
        self.store_verified(batch.reqs,hidden,ends)
        if runtime is not None:
            runtime.prefill(batch.reqs,ends)
        result.logits_output.hidden_states=None
        self.write_trace(dict(phase="prefill",rows=[dict(req=req.rid,consumed=count,
                            cache_len=req.kv_committed_len) for req,count in zip(batch.reqs,ends,strict=True)]))
        return result

    def prepare_inputs(self,batch,prefix):
        states=[]
        for req,consumed in zip(batch.reqs,prefix,strict=True):
            end,z=req.rom_next_state
            if end!=consumed or not req.output_ids:
                raise ValueError("The ROM seed is not aligned to the last committed cache position")
            states.append(z)
        z=torch.stack(states)
        tokens=[req.output_ids[-1] for req in batch.reqs]
        anchors=torch.tensor(tokens,dtype=torch.long,device=self.device)
        remaining=[max(0,req.sampling_params.max_new_tokens-len(req.output_ids)) for req in batch.reqs]
        widths=[min(self.settings.depth,n-1) if n else 0 for n in remaining]
        return z,anchors,widths,tokens

    def prepare_tree(self,batch,prefix):
        z,anchors,widths,tokens=self.prepare_inputs(batch,prefix)
        plans=[_Proposal([anchor],[-1]) for anchor in tokens]
        if max(widths):
            proposer,memory=self.rom,z
            if self.context_runtime is not None:
                proposer=self.context_runtime.model
                memory=self.context_runtime.proposal_context(batch.reqs,prefix)
            expand_tensor_tree(proposer,ROMState(z,memory),anchors,widths,plans,settings=self.settings,
                               gate=None,eos=set(),shortlist=self.shortlist,prepared_head=self.head,
                               depth=DEPTH,primary_first=True)
        # The ordinary beam enumerates topologically. Limit the target queries
        # while leaving the beam's scoring and producer work unchanged.
        for plan in plans:
            del plan.tokens[self.cap:]
            del plan.parents[self.cap:]
        return plans

    @torch.inference_mode()
    def forward_batch_generation(self,batch):
        if batch.forward_mode.is_extend():
            return self.prefill(batch)
        if not batch.forward_mode.is_decode() or not batch.sampling_info.is_all_greedy or batch.has_grammar:
            raise ValueError("ROMNEXT qualification supports greedy text decode without structured output")
        before=batch.seq_lens_cpu.tolist()
        if self.adaptive is None:
            return self.verify_tree(batch,before)
        shape=self.adaptive.choose(batch,before)
        with self.adaptive.apply(shape):
            result=self.verify_tree(batch,before)
        self.adaptive.observe(shape,batch.reqs,result.num_correct_drafts_per_req_cpu)
        return result

    def verify_tree(self,batch,before):
        from sglang.srt.layers.utils.logprob import add_output_logprobs_for_spec_v1
        from sglang.srt.managers.scheduler import GenerationBatchResult
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        plans=self.prepare_tree(batch,before)
        geometry=tree_geometry(plans,before,self.cap,self.device)
        if self.packed_commit:
            from phase2.packed_commit import make_verify_input

            verify=make_verify_input(geometry,self.cap)
        else:
            verify=NgramVerifyInput(*geometry,self.cap)
        verify.capture_hidden_mode=CaptureHiddenMode.FULL
        batch.spec_info=verify
        batch.forward_mode=ForwardMode.TARGET_VERIFY
        verify.prepare_for_verify(batch,1)
        allocated=batch.out_cache_loc.tolist() if self.trace_path else None
        worker_batch=batch.get_model_worker_batch()
        runtime=self.v3_runtime or self.context_runtime
        if runtime is None:
            result=self.target_worker.forward_batch_generation(worker_batch,is_verify=True)
        else:
            result=runtime.forward(self.target_worker,worker_batch,is_verify=True)
        output=result.logits_output
        states=output.hidden_states
        if states is None or states.shape[0]!=len(plans)*self.cap:
            raise ValueError("The target must supply every evaluated verification hidden row")
        output.hidden_states=None
        output, committed, nc=verify.verify(batch,output,1)
        counts=getattr(verify,"correct_drafts_per_req_cpu",None)
        if counts is None:
            counts=verify.num_correct_drafts.cpu().tolist()
            indices=verify.accept_indices[(verify.num_accept_tokens.cumsum(0)-1)]
        else:
            indices=verify.last_accepted_indices
        after=batch.seq_lens_cpu.tolist()
        self.store_verified(batch.reqs,states[indices],after)
        if runtime is not None:
            runtime.commit(batch.reqs,before,after,verify.accept_indices,self.cap)
        if batch.return_logprob:
            add_output_logprobs_for_spec_v1(batch,verify,output)
        if self.trace_path:
            kept=batch.out_cache_loc.tolist()
            selected=verify.accept_indices.tolist()
            keep_set=set(kept)
            if kept != [allocated[i] for i in selected] or len(keep_set)!=len(kept):
                raise ValueError("SGLang committed a different KV path than the greedy verifier")
            self.write_trace(dict(phase="verify",cap=self.cap,allocated=allocated,kept=kept,
                released=[j for j in allocated if j not in keep_set],
                rows=[dict(req=req.rid,consumed=n0,committed_cache=n1,accepted=k,finished=req.finished(),
                           tokens=plan.tokens,parents=plan.parents)
                      for req,n0,n1,k,plan in zip(batch.reqs,before,after,counts,plans,strict=True)]))
        batch.forward_mode=ForwardMode.DECODE
        return GenerationBatchResult(logits_output=output,next_token_ids=committed,num_correct_drafts=nc,
                                     num_correct_drafts_per_req_cpu=counts,
                                     can_run_cuda_graph=result.can_run_cuda_graph,
                                     accept_lens=verify.num_accept_tokens)

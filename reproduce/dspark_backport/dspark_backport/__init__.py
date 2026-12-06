"""Register the fixed-width DSpark research baseline with SGLang v0.5.12."""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def validate_server_args(args):
    if args.tp_size != 1 or args.pp_size != 1 or args.dp_size != 1 or args.enable_dp_attention:
        raise ValueError("This DSpark backport serves BF16 Qwen3-8B on one CUDA GPU.")
    if args.device != "cuda" or args.dtype not in ("bfloat16", "bf16"):
        raise ValueError("DSpark requires --device cuda --dtype bfloat16.")
    if os.getenv("SGLANG_RAGGED_VERIFY_MODE", "static") != "static":
        raise ValueError("The DSpark v0.5.12 backport supports static verification only.")
    if args.speculative_draft_model_path is None:
        raise ValueError("DSpark requires the local official Qwen3-8B draft snapshot.")
    config_path = Path(args.speculative_draft_model_path) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "architectures": ["Qwen3DSparkModel"],
        "block_size": 7,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "target_layer_ids": [1, 9, 17, 25, 33],
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected official DSpark draft config at {config_path}.")
    width = int(os.environ.get("ROM_P5_DSPARK_VERIFY_WIDTH", "8"))
    if width not in (4, 8) or args.speculative_num_draft_tokens not in (None, width):
        raise ValueError("DSpark target verification width must match its registered protocol.")
    if args.speculative_num_steps not in (None, 1) or args.speculative_eagle_topk not in (None, 1):
        raise ValueError("Static DSpark uses one linear draft block per target verification.")
    if (
        args.speculative_dflash_block_size is not None
        or args.speculative_draft_window_size is not None
    ):
        raise ValueError("Static DSpark uses the official full-history block7 draft.")

    args.speculative_num_draft_tokens = width
    args.speculative_num_steps = 1
    args.speculative_eagle_topk = 1
    args.disable_overlap_schedule = True
    args.enable_mixed_chunk = False
    if args.max_running_requests is None:
        args.max_running_requests = 48


def configure():
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    class DSparkSpecAlgo(CustomSpecAlgo):
        def is_dflash(self):
            # Select the original engine's shared linear verifier and target aux capture.
            return True

        def is_frozen_kv_mtp(self):
            return False

    @SpeculativeAlgorithm.register(
        "DSPARK", spec_class=DSparkSpecAlgo, validate_server_args=validate_server_args
    )
    def make_worker(server_args):
        from sglang.srt.server_args import (
            get_global_server_args,
            set_global_server_args_for_scheduler,
        )
        from sglang.srt.speculative import dflash_worker

        width = server_args.speculative_num_draft_tokens
        if width < 8:
            verify_base = dflash_worker.DFlashVerifyInput

            class NarrowVerifyInput(verify_base):
                def prepare_for_verify(self, batch, page_size, **kwargs):
                    if self.draft_token_num != 8 or not batch.sampling_info.is_all_greedy:
                        raise ValueError("Narrow DSpark needs the original block and greedy verification")
                    self.draft_token = self.draft_token.reshape(-1,8)[:,:width].contiguous().reshape(-1)
                    self.positions = self.positions.reshape(-1,8)[:,:width].contiguous().reshape(-1)
                    self.draft_token_num = width
                    self.num_tokens_per_batch = width
                    return super().prepare_for_verify(batch,page_size,**kwargs)

            # This worker module runs only DSpark in the opt-in server process.
            dflash_worker.DFlashVerifyInput = NarrowVerifyInput

        class DSparkWorker(dflash_worker.DFlashWorker):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                if width < 8:
                    import torch
                    self._block_pos_offsets = torch.arange(8,device=self.device,dtype=torch.int64)
                self._logged_physical_query = False

            def _draft_query_width(self, verify_width):
                return 7

            def _prepare_for_speculative_decoding(self,batch,draft_input):
                if width==8 or batch.forward_mode.is_idle():
                    return super()._prepare_for_speculative_decoding(batch,draft_input)
                # Only the proposal-side buffer uses an anchor plus the intact seven parallel slots.
                self.block_size=8
                try:
                    super()._prepare_for_speculative_decoding(batch,draft_input)
                finally:
                    self.block_size=width
                if batch.spec_info.draft_token_num!=width or batch.input_ids.numel()!=batch.batch_size()*width:
                    raise ValueError("DSpark's target did not receive the selected physical row count")
                if not self._logged_physical_query:
                    logger.info("Observed DSpark verifier width %s with %s intact draft positions.",
                                width,self.draft_block_size)
                    self._logged_physical_query=True

            def _prepare_draft_server_args(self, draft_server_args):
                # Native DSpark shares the frozen target embedding and LM head.
                # The head must be attached before capturing the Markov proposal in the graph.
                draft_server_args.disable_cuda_graph = True

            def _finish_draft_runner_init(self):
                target = self.target_worker.model_runner.model
                self.draft_model.attach_shared_lm_head(target.lm_head)
                runner=self.draft_model_runner
                if self.draft_model.compact:
                    run_forward=runner.forward
                    def compact_forward(batch,*args,**kwargs):
                        if batch.input_embeds is not None:
                            batch.input_embeds=self.draft_model.project_student_input(batch.input_ids,batch.input_embeds)
                        return run_forward(batch,*args,**kwargs)
                    runner.forward=compact_forward
                runner.server_args.disable_cuda_graph=self.server_args.disable_cuda_graph
                if not self.server_args.disable_cuda_graph:
                    previous_args = get_global_server_args()
                    set_global_server_args_for_scheduler(runner.server_args)
                    try:
                        runner.init_device_graphs()
                    finally:
                        set_global_server_args_for_scheduler(previous_args)
                # Report a real replay, not just successful graph capture.
                if runner.graph_runner is not None:
                    forward = runner.forward

                    def observe_first_replay(*args, **kwargs):
                        result = forward(*args, **kwargs)
                        if result.can_run_graph:
                            logger.info("Observed DSPARK draft CUDA Graph replay.")
                            runner.forward = forward
                        return result

                    runner.forward = observe_first_replay
                logger.info(
                    "Initialized static DSPARK: 7 draft positions, %s target positions, "
                    "vanilla BF16 Markov, draft graph=%s.",
                    self.block_size,
                    runner.graph_runner is not None,
                )

            def _sample_draft_block(self, output, lm_head, block_ids):
                from .model import DRAFT_TOKENS_KEY

                return output.customized_info[DRAFT_TOKENS_KEY][0][: block_ids.shape[0]]

        if os.environ.get("ROM_P5_DSPARK_RECENT_VOCAB") == "1":
            from .recent_vocabulary import worker_class

            return worker_class(DSparkWorker)
        if os.environ.get("ROM_P5_DSPARK_OOV_FALLBACK") != "1":
            return DSparkWorker

        class VerifiedTokenFallback(DSparkWorker):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._full_head_rows = ()
                self._logged_full_head = False
                self._full_head_request = None
                if self.draft_model.shortlist_host is None:
                    raise ValueError("The full-head fallback requires the indexed draft vocabulary")

            def _prepare_for_speculative_decoding(self, batch, draft_input):
                if batch.forward_mode.is_idle() or batch.batch_size() > 4:
                    return super()._prepare_for_speculative_decoding(batch, draft_input)
                vocabulary = self.draft_model.shortlist_host
                # The synchronous scheduler has already committed these output IDs.
                self._full_head_rows = tuple(
                    i for i, req in enumerate(batch.reqs)
                    if req.output_ids and req.output_ids[-1] not in vocabulary
                )
                if not self._logged_full_head:
                    self._full_head_request = next(
                        (batch.reqs[i].rid for i in self._full_head_rows
                         if not batch.reqs[i].rid.endswith("-warm")), None,
                    )
                try:
                    return super()._prepare_for_speculative_decoding(batch, draft_input)
                finally:
                    self._full_head_rows = ()
                    self._full_head_request = None

            def _sample_draft_block(self, output, lm_head, block_ids):
                from .model import DRAFT_TOKENS_KEY

                proposal = output.customized_info[DRAFT_TOKENS_KEY][0]
                active = block_ids.shape[0]
                if not self._full_head_rows or len(proposal) > 4:
                    return proposal[:active]
                model = self.draft_model
                hidden = output.hidden_states.view(active, self.draft_block_size, -1)
                anchors = block_ids[:, 0]
                if self._full_head_request is not None:
                    logger.info("Observed DSpark full-head fallback on request %s", self._full_head_request)
                    self._logged_full_head = True
                if len(self._full_head_rows) == active:
                    return model.default_proposal(hidden.flatten(0, 1), anchors)
                rows = block_ids.new_tensor(self._full_head_rows)
                replacements = model.default_proposal(
                    hidden.index_select(0, rows).flatten(0, 1), anchors.index_select(0, rows),
                )
                return proposal[:active].index_copy(0, rows, replacements)

        return VerifiedTokenFallback

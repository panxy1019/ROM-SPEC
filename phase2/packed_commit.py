"""Opt-in synchronized greedy commit for SGLang v0.5.12 page-1 ROM requests."""

from functools import lru_cache

import torch


def commit_selection(requests, indices, predictions, cap, think_end_id):
    """Use only the actual upstream-verifier path through each request's terminal token."""
    kept, emitted, counts = [], [], []
    for row, req in enumerate(requests):
        count = 0
        for node in indices[row*cap:(row+1)*cap]:
            if node == -1:
                break
            if not row*cap <= node < (row+1)*cap:
                raise ValueError("The greedy verifier returned a slot from a different request")
            token = predictions[node]
            kept.append(node)
            emitted.append(token)
            count += 1
            req.output_ids.append(token)
            if req.require_reasoning and think_end_id is not None:
                req.update_reasoning_tokens(token, think_end_id)
            req.check_finished()
            if req.finished():
                break
        if not count:
            raise ValueError("The upstream verifier omitted the target-emitted anchor row")
        counts.append(count-1)
        req.spec_verify_ct += 1
        req.spec_num_correct_drafts += count-1
        req.update_spec_correct_drafts_histogram(count-1)
    return kept, emitted, counts


@lru_cache(maxsize=1)
def input_type():
    import triton
    from sglang.srt.speculative.ngram_info import NgramVerifyInput, assign_req_to_token_pool

    class PackedGreedyInput(NgramVerifyInput):
        def verify(self, batch, output, page_size, vocab_mask=None):
            sampling = batch.sampling_info
            if (page_size != 1 or not sampling.is_all_greedy or batch.has_grammar or vocab_mask is not None
                    or sampling.has_custom_logit_processor or sampling.penalizer_orchestrator.is_required
                    or sampling.logit_bias is not None or len(batch.reqs) != len(sampling)
                    or output.hidden_states is not None):
                return super().verify(batch,output,page_size,vocab_mask)

            self._greedy_verify(batch,output)
            cap = self.draft_token_num
            size = len(batch.reqs)*cap
            packed = torch.cat((self.accept_indices.flatten(),self.predict)).tolist()
            kept, emitted, counts = commit_selection(batch.reqs,packed[:size],packed[size:],cap,
                                                     batch.model_config.think_end_id)
            retained = set(kept)
            released = [i for i in range(size) if i not in retained]
            total = len(kept)
            final_rows = []
            choices = 0
            for n in counts:
                choices += n+1
                final_rows.append(kept[choices-1])
            device = self.device
            indices = torch.tensor(kept+released+emitted+counts+final_rows,device=device,dtype=torch.int32)
            self.accept_indices, evict, self.accept_tokens, self.num_correct_drafts, self.last_accepted_indices = (
                indices.split((total,size-total,total,len(counts),len(counts))))
            self.correct_drafts_per_req_cpu = counts
            self.num_accept_tokens = self.num_correct_drafts + 1

            output.next_token_logits = output.next_token_logits[self.accept_indices]
            old_slots = batch.out_cache_loc
            batch.token_to_kv_pool_allocator.free(old_slots[evict])
            batch.out_cache_loc = old_slots[self.accept_indices]
            for req, count in zip(batch.reqs,counts,strict=True):
                req.kv_committed_len += count + 1
                req.kv_allocated_len = req.kv_committed_len

            end = batch.seq_lens + self.num_accept_tokens
            bs = len(batch.reqs)
            assign_req_to_token_pool[(bs,)](
                batch.req_pool_indices, batch.req_to_token_pool.req_to_token, batch.seq_lens,
                end, batch.out_cache_loc, batch.req_to_token_pool.req_to_token.shape[1],
                triton.next_power_of_2(bs),
            )
            batch.seq_lens.copy_(end)
            batch.seq_lens_cpu.add_(torch.tensor([n+1 for n in counts],dtype=batch.seq_lens_cpu.dtype))
            return output, self.accept_tokens, sum(counts)

    return PackedGreedyInput


def make_verify_input(geometry, cap):
    return input_type()(*geometry,cap)

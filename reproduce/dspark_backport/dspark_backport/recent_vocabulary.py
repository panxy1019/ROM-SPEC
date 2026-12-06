"""Re-rank only indexed DSpark rows with recent, already verified rare tokens."""

from itertools import chain
import logging

import torch
from torch.nn import functional as F

from .model import DRAFT_TOKENS_KEY, INDEXED_LOGITS_KEY

logger = logging.getLogger(__name__)
POSITIONS = 128


def rare_tokens(prompt, output, shortlist, size):
    tail = output[-POSITIONS:]
    context = chain(prompt[-(POSITIONS - len(tail)):], tail) if len(tail) < POSITIONS else tail
    return tuple(sorted({token for token in context if 0 <= token < size and token not in shortlist}))


def rescore(model, hidden, indexed_logits, anchors, words, useful):
    # The indexed projection has already run inside the draft graph. Only the additional
    # head rows and the dependent Markov decisions need to be computed again.
    recent_weights = model.lm_head.weight[words]
    recent_base = torch.bmm(hidden, recent_weights.transpose(1, 2))
    recent_base = recent_base.masked_fill(~useful[:, None, :], -torch.inf)
    markov = model.markov_head
    recent_markov = markov.markov_w2.weight[words].transpose(1, 2)
    proposals = []
    previous = anchors
    for original, recent in zip(indexed_logits.unbind(1), recent_base.unbind(1), strict=True):
        state = markov.markov_w1(previous)
        best, index = (original + F.linear(state, model.indexed_markov_weights)).max(dim=-1)
        alt, alt_index = (recent + torch.bmm(state[:, None], recent_markov)[:, 0]).max(dim=-1)
        rare = words.gather(-1, alt_index[:, None])[:, 0]
        previous = torch.where(alt > best, rare, model.indexed_ids[index])
        proposals.append(previous)
    return torch.stack(proposals, dim=1)


def worker_class(base):
    class RecentVocabularyWorker(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._recent_rows = ()
            self._logged_recent = False
            self._recent_request = None
            if self.draft_model.shortlist_host is None:
                raise ValueError("Recent vocabulary requires the indexed DSpark head")

        def _prepare_for_speculative_decoding(self, batch, draft_input):
            if batch.forward_mode.is_idle() or batch.batch_size() > 4:
                return super()._prepare_for_speculative_decoding(batch, draft_input)
            model = self.draft_model
            rows = []
            for i, request in enumerate(batch.reqs):
                words = rare_tokens(request.origin_input_ids_unpadded, request.output_ids,
                                    model.shortlist_host, model.config.vocab_size)
                if words:
                    rows.append((i, words))
            self._recent_rows = rows
            if not self._logged_recent:
                self._recent_request = next(
                    (batch.reqs[i].rid for i, _ in rows if "-warm" not in batch.reqs[i].rid), None,
                )
            try:
                return super()._prepare_for_speculative_decoding(batch, draft_input)
            finally:
                self._recent_rows = ()
                self._recent_request = None

        def _sample_draft_block(self, output, lm_head, block_ids):
            graph_output = output.customized_info
            draft = graph_output[DRAFT_TOKENS_KEY][0]
            active = block_ids.shape[0]
            if not self._recent_rows or len(draft) > 4:
                return draft[:active]
            model = self.draft_model
            rows = block_ids.new_tensor([i for i, _ in self._recent_rows])
            sizes = block_ids.new_tensor([len(words) for _, words in self._recent_rows])
            words = block_ids.new_tensor([words + (0,) * (POSITIONS - len(words))
                                          for _, words in self._recent_rows])
            useful = torch.arange(POSITIONS, device=block_ids.device)[None] < sizes[:, None]
            hidden = output.hidden_states.view(active, self.draft_block_size, -1).index_select(0, rows)
            base_logits = graph_output[INDEXED_LOGITS_KEY][0].index_select(0, rows)
            anchors = block_ids[:, 0].index_select(0, rows)
            new_draft = rescore(model, hidden, base_logits, anchors, words, useful)
            if self._recent_request is not None:
                logger.info("Observed DSpark recent verified vocabulary on request %s", self._recent_request)
                self._logged_recent = True
            return draft[:active].index_copy(0, rows, new_draft)

    return RecentVocabularyWorker

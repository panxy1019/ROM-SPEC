"""Project a fixed draft vocabulary directly from rows of the shared full BF16 target head."""

import triton
import triton.language as tl


@triton.jit
def _indexed_head(X, W, SELECT, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    weight_rows = tl.load(SELECT + columns, columns < N, other=0).to(tl.int32)
    inner = tl.arange(0, BK)
    logits = tl.full((BM, BN), 0, dtype=tl.float32)
    for step in range(tl.cdiv(K, BK)):
        tiles = step * BK + inner
        hidden = tl.load(X + rows[:, None] * K + tiles[None, :],
                         (rows[:, None] < M) & (tiles[None, :] < K), other=0)
        weights = tl.load(W + weight_rows[None, :] * K + tiles[:, None],
                          (columns[None, :] < N) & (tiles[:, None] < K), other=0)
        logits = tl.dot(hidden, weights, logits)
    tl.store(Y + rows[:, None] * N + columns[None, :], logits,
             (rows[:, None] < M) & (columns[None, :] < N))


def indexed_projection(hidden, shared_head, selected):
    hidden = hidden.contiguous()
    rows, width = hidden.shape
    size = selected.numel()
    logits = hidden.new_empty((rows, size))
    _indexed_head[(triton.cdiv(rows, 16), triton.cdiv(size, 32))](
        hidden, shared_head, selected, logits, rows, size, width, 16, 32, 64, num_warps=4
    )
    return logits

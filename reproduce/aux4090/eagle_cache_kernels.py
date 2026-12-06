"""Fuse the coordinate changes around split draft attention at one decode token."""

import torch
import triton
import triton.language as tl


@triton.jit
def project_kernel(query, axis, center, compressed, shift,
                   QUERY_HEAD_STRIDE: tl.constexpr, GROUP: tl.constexpr,
                   DIM: tl.constexpr, RANK: tl.constexpr, TILE: tl.constexpr):
    head = tl.program_id(0)
    block = tl.program_id(1)
    kv_head = head // GROUP
    full = tl.arange(0, DIM)
    col = block * TILE + tl.arange(0, TILE)
    q = tl.load(query + head * QUERY_HEAD_STRIDE + full).to(tl.float32)
    basis = tl.load(axis + (kv_head * DIM + full[:, None]) * RANK + col[None, :],
                    col[None, :] < RANK, other=0).to(tl.float32)
    projected = tl.sum(q[:, None] * basis, axis=0)
    tl.store(compressed + head * RANK + col, projected, col < RANK)
    if block == 0:
        origin = tl.load(center + kv_head * DIM + full).to(tl.float32)
        tl.store(shift + head, tl.sum(origin * q, axis=0))


@triton.jit
def merge_kernel(old, recent, log_old, log_recent, axis, center, shift, result,
                 OLD_STRIDE: tl.constexpr, RECENT_STRIDE: tl.constexpr,
                 OLD_LOG_STRIDE: tl.constexpr, RECENT_LOG_STRIDE: tl.constexpr,
                 GROUP: tl.constexpr, DIM: tl.constexpr, RANK: tl.constexpr,
                 PADDED_RANK: tl.constexpr, TILE: tl.constexpr, SCALE: tl.constexpr):
    head = tl.program_id(0)
    kv_head = head // GROUP
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, PADDED_RANK)
    compressed = tl.load(old + head * OLD_STRIDE + col, col < RANK, other=0).to(tl.float32)
    basis = tl.load(axis + (kv_head * DIM + row[:, None]) * RANK + col[None, :],
                    col[None, :] < RANK, other=0).to(tl.float32)
    origin = tl.load(center + kv_head * DIM + row).to(tl.float32)
    restored = tl.sum(basis * compressed[None, :], axis=1) + origin
    recent_value = tl.load(recent + head * RECENT_STRIDE + row).to(tl.float32)
    ratio_log = (tl.load(log_old + head * OLD_LOG_STRIDE) + SCALE * tl.load(shift + head)
                 - tl.load(log_recent + head * RECENT_LOG_STRIDE))
    old_weight = 1 / (1 + tl.exp(-ratio_log))
    tl.store(result + head * DIM + row, recent_value + old_weight * (restored - recent_value))


def project_query(query, axis, center):
    if (query.shape[0] != 1 or query.shape[2] != 1 or query.shape[-1] != 128
            or query.stride(-1) != 1 or query.dtype != torch.bfloat16):
        raise ValueError("The auxiliary kernel expects one BF16 request and one draft query")
    heads, dim = query.shape[1], query.shape[-1]
    group, rank = heads // axis.shape[0], axis.shape[-1]
    compressed = torch.empty((1, heads, 1, rank), dtype=query.dtype, device=query.device)
    shift = torch.empty((heads,), device=query.device, dtype=torch.float32)
    tile = 32
    project_kernel[(heads, triton.cdiv(rank, tile))](
        query, axis, center, compressed, shift, query.stride(1), group, dim, rank, tile,
    )
    return compressed, shift


def restore_and_mix(old, recent, log_old, log_recent, axis, center, shift, scale):
    heads, dim = recent.shape[1], recent.shape[-1]
    group, rank = heads // axis.shape[0], axis.shape[-1]
    result = torch.empty(recent.shape, dtype=recent.dtype, device=recent.device)
    tile = 16
    merge_kernel[(heads, dim // tile)](
        old, recent, log_old, log_recent, axis, center, shift, result,
        old.stride(1), recent.stride(1), log_old.stride(1), log_recent.stride(1),
        group, dim, rank, triton.next_power_of_2(rank), tile, scale,
    )
    return result

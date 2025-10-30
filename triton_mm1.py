from __future__ import annotations

import torch
import triton
import triton.language as tl
from helion.runtime import default_launcher as _default_launcher

@triton.jit
def _helion_matmul1(x, y, out, _BLOCK_SIZE_1: tl.constexpr, _BLOCK_SIZE_0: tl.constexpr, _BLOCK_SIZE_2: tl.constexpr):
    # src[test.py:45]: for tile_m, tile_n in hl.tile([m, n]):
    num_pid_m = tl.cdiv(4096, _BLOCK_SIZE_1)
    num_pid_n = tl.cdiv(4096, _BLOCK_SIZE_0)
    inner_2d_pid = tl.program_id(0)
    num_pid_in_group = 16 * num_pid_n
    group_id = inner_2d_pid // num_pid_in_group
    first_pid_m = group_id * 16
    group_size_m = min(num_pid_m - first_pid_m, 16)
    pid_0 = first_pid_m + inner_2d_pid % num_pid_in_group % group_size_m
    pid_1 = inner_2d_pid % num_pid_in_group // group_size_m
    offset_1 = pid_0 * _BLOCK_SIZE_1
    offset_0 = pid_1 * _BLOCK_SIZE_0
    # src[test.py:46]: acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
    acc = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1], 0.0, tl.float32)
    # src[test.py:47]: for tile_k in hl.tile(k):
    # src[test.py:48]:     x_tile = x[tile_m, tile_k] # .to(torch.bfloat16)
    # src[test.py:49]:     w_tile = y[tile_k, tile_n] # .to(torch.bfloat16)
    # src[test.py:47-50]: ...
    for offset_2 in tl.range(0, 4096, _BLOCK_SIZE_2):
        acc_copy = acc
        acc_copy_0 = acc_copy
        # src[test.py:48]: x_tile = x[tile_m, tile_k] # .to(torch.bfloat16)
        x_tile = tl.load(tl.make_block_ptr(x, [4096, 4096], [4096, 1], [offset_0, offset_2], [_BLOCK_SIZE_0, _BLOCK_SIZE_2], [1, 0]), boundary_check=[0, 1], padding_option='zero', eviction_policy='evict_last')
        # src[test.py:49]: w_tile = y[tile_k, tile_n] # .to(torch.bfloat16)
        w_tile = tl.load(tl.make_block_ptr(y, [4096, 4096], [4096, 1], [offset_2, offset_1], [_BLOCK_SIZE_2, _BLOCK_SIZE_1], [1, 0]), boundary_check=[0, 1], padding_option='zero', eviction_policy='evict_last')
        # src[test.py:50]: acc = hl.dot(x_tile, w_tile, acc=acc)
        acc = tl.dot(tl.cast(x_tile, tl.bfloat16), tl.cast(w_tile, tl.bfloat16), acc=acc_copy_0, input_precision='tf32', out_dtype=tl.float32)
    # src[test.py:51]: out[tile_m, tile_n] = acc.to(torch.bfloat16)
    v_0 = tl.cast(acc, tl.bfloat16)
    tl.store(tl.make_block_ptr(out, [4096, 4096], [4096, 1], [offset_0, offset_1], [_BLOCK_SIZE_0, _BLOCK_SIZE_1], [1, 0]), v_0, boundary_check=[0, 1])

def matmul1(x: torch.Tensor, y: torch.Tensor, *, _launcher=_default_launcher):
    # src[test.py:41]: m, k = x.size()
    m, k = x.size()
    # src[test.py:42]: k, n = y.size()
    k, n = y.size()
    # src[test.py:43]: out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    # src[test.py:45]: for tile_m, tile_n in hl.tile([m, n]):
    _BLOCK_SIZE_1 = 128
    _BLOCK_SIZE_0 = 128
    # src[test.py:47]: for tile_k in hl.tile(k):
    # src[test.py:48]:     x_tile = x[tile_m, tile_k] # .to(torch.bfloat16)
    # src[test.py:49]:     w_tile = y[tile_k, tile_n] # .to(torch.bfloat16)
    # src[test.py:47-50]: ...
    _BLOCK_SIZE_2 = 16
    # src[test.py:45]: for tile_m, tile_n in hl.tile([m, n]):
    # src[test.py:46]:     acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
    # src[test.py:47]:     for tile_k in hl.tile(k):
    # src[test.py:45-51]: ...
    _launcher(_helion_matmul1, (triton.cdiv(4096, _BLOCK_SIZE_1) * triton.cdiv(4096, _BLOCK_SIZE_0),), x, y, out, _BLOCK_SIZE_1, _BLOCK_SIZE_0, _BLOCK_SIZE_2, num_warps=4, num_stages=3)
    # src[test.py:53]: return out
    return out

def call():
    from torch._dynamo.testing import rand_strided
    # src[test.py:40]: def matmul1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # src[test.py:41]:     m, k = x.size()
    # src[test.py:42]:     k, n = y.size()
    # src[test.py:40-53]: ...
    x = rand_strided(size=(4096, 4096), stride=(4096, 1), dtype=torch.bfloat16, device='cuda:0')
    y = rand_strided(size=(4096, 4096), stride=(4096, 1), dtype=torch.bfloat16, device='cuda:0')
    matmul1(x, y)
if __name__ == '__main__':
    call()
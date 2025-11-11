from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch._inductor.runtime.triton_compat import libdevice
from helion.runtime import default_launcher as _default_launcher

@triton.jit
def _helion_rms_norm_example(x, weight, out, eps, _RDIM_SIZE_1: tl.constexpr):
    # src[impls.py:99]: for tile_m in hl.tile(m):
    pid_0 = tl.program_id(0)
    offset_0 = pid_0
    indices_0 = offset_0 + tl.zeros([1], tl.int32)
    indices_1 = tl.arange(0, _RDIM_SIZE_1).to(tl.int32)
    # src[impls.py:100]: x_tile = x[tile_m, :].to(torch.float32)
    load = tl.load(x + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), None)
    v_0 = tl.cast(load, tl.float32)
    # src[impls.py:103]: x_squared = x_tile * x_tile
    v_1 = v_0 * v_0
    # src[impls.py:104]: mean_x_squared = torch.mean(x_squared, dim=-1)
    mean_x_squared_extra = tl.cast(tl.sum(v_1, 1), tl.float32)
    v_2 = 1024
    v_3 = mean_x_squared_extra / v_2.to(tl.float32)
    # src[impls.py:105]: inv_rms_tile = torch.rsqrt(mean_x_squared + eps)
    v_4 = v_3 + eps
    v_5 = libdevice.rsqrt(v_4)
    # src[impls.py:108]: normalized = x_tile * inv_rms_tile[:, None]
    subscript = v_5[:, None]
    v_6 = v_0 * subscript
    # src[impls.py:109]: out[tile_m, :] = (normalized * weight[:].to(torch.float32)).to(out.dtype)
    load_1 = tl.load(weight + indices_1 * 1, None)
    v_7 = tl.cast(load_1, tl.float32)
    v_8 = v_7[None, :]
    v_9 = v_6 * v_8
    v_10 = tl.cast(v_9, tl.float16)
    tl.store(out + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), v_10, None)

def rms_norm_example(x: torch.Tensor, weight: torch.Tensor, eps: float=1e-05, *, _launcher=_default_launcher):
    """
    Performs Root Mean Square (RMS) normalization on the input tensor.

    RMS normalization normalizes by the root mean square of the elements:
    output = x / sqrt(mean(x^2) + eps) * weight

    Args:
        x: Input tensor of shape [M, N]
        weight: Scale parameter of shape [N]
        eps: Small constant for numerical stability

    Returns:
        Output tensor of shape [M, N] with RMS normalization applied
        RMS tensor of shape [M, 1] with RMS values for each element
    """
    # src[impls.py:94]: m, n = x.size()
    m, n = x.size()
    # src[impls.py:95]: assert weight.size(0) == n, f"weight size mismatch {weight.size(0)} != {n}"
    assert weight.size(0) == n, f'weight size mismatch {weight.size(0)} != {n}'
    # src[impls.py:97]: out = torch.empty_like(x)
    out = torch.empty_like(x)
    # src[impls.py:99]: for tile_m in hl.tile(m):
    _RDIM_SIZE_1 = 1024
    # src[impls.py:99]: for tile_m in hl.tile(m):
    # src[impls.py:100]:     x_tile = x[tile_m, :].to(torch.float32)
    # src[impls.py:99-109]: ...
    _launcher(_helion_rms_norm_example, (16,), x, weight, out, eps, _RDIM_SIZE_1, num_warps=4, num_stages=3)
    # src[impls.py:111]: return out
    return out

def call():
    from torch._dynamo.testing import rand_strided
    # src[impls.py:76]: def rms_norm_example(
    # src[impls.py:77]:     x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
    # src[impls.py:78]: ) -> tuple[torch.Tensor, torch.Tensor]:
    # src[impls.py:76-111]: ...
    x = rand_strided(size=(16, 1024), stride=(1024, 1), dtype=torch.float16, device='cuda:0')
    weight = rand_strided(size=(1024,), stride=(1,), dtype=torch.float16, device='cuda:0')
    eps = 1.1
    rms_norm_example(x, weight, eps)
if __name__ == '__main__':
    call()
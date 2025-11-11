import os

os.environ['HELION_AUTOTUNE_EFFORT'] = 'quick' # runtime/settings.py line 360

import torch
import torch.nn.functional as F
import torch, helion, helion.language as hl


def get_flops(x, W):
    assert len(x.shape) == len(W.shape) == 2
    d1, d2 = x.shape
    d2, d3 = W.shape
    rms_flops = d1 * (d2 + 3) # square everything, then /n, +eps, sqrt
    x_div_rms_flops = d1 * d2 # broadcast div x
    # no multiplication by affine for now
    linear_flops = 2 * d1 * d2 * d3
    return rms_flops + x_div_rms_flops + linear_flops

def get_rms_flops(x):
    d1, d2 = x.shape
    rms_flops = d1 * (d2 + 3) # square everything, then /n, +eps, sqrt
    x_div_rms_flops = d1 * d2 # broadcast div x
    return rms_flops + x_div_rms_flops

@torch.compile
def baseline(x: torch.Tensor, W: torch.Tensor, eps=1e-5):
    rms = F.rms_norm(x, normalized_shape=(x.shape[-1],), eps=eps)
    return rms @ W

def torch_rmsnorm(x: torch.Tensor, weight=None, eps=1e-5):
    return F.rms_norm(x, normalized_shape=(x.shape[-1],), weight=weight, eps=eps)

@helion.kernel(static_shapes=True)
def helion_rmsnorm(x: torch.Tensor, eps=1e-5):
    """
    Square x, rowmean, +eps, sqrt
    """
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)

    for tile_m in hl.tile(m):
        xv = x[tile_m, :]
        xsq = xv * xv
        mean_sq = torch.sum(xsq, axis=1, dtype=torch.float32) / n
        inv_rms = (mean_sq+ eps).rsqrt()
        normed = xv * inv_rms[:, None]
        out[tile_m, :] = normed.to(x.dtype)
    return out

@helion.kernel(static_shapes=True)
def helion_rmsnorm_2(x: torch.Tensor, eps=1e-5):
    m, n = x.shape
    out = torch.empty_like(x)

    for tile_m in hl.tile(m):
        xv = x[tile_m, :].to(torch.float32)
        # fused mean of squares
        mean_sq = torch.mean(xv * xv, dim=1)
        inv_rms = (mean_sq + eps).rsqrt()
        # multiply + store
        out[tile_m, :] = (xv * inv_rms[:, None]).to(x.dtype)
    return out

@helion.kernel(config=helion.Config(
        block_sizes=[1], 
        indexing=['pointer', 'pointer', 'pointer'],
        load_eviction_policies=['', '', 'last'], 
        num_stages=3, 
        num_warps=4, 
        pid_type='flat', 
        range_flattens=[None], 
        range_multi_buffers=[None], 
        range_num_stages=[0], range_unroll_factors=[0], 
        range_warp_specializes=[], reduction_loops=[None]), static_shapes=True, print_output_code=False)
def rms_norm_example(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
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
    m, n = x.size()
    assert weight.size(0) == n, f"weight size mismatch {weight.size(0)} != {n}"

    out = torch.empty_like(x)

    for tile_m in hl.tile(m):
        x_tile = x[tile_m, :].to(torch.float32)

        # Compute inverse RMS: 1/sqrt(mean(x^2) + eps)
        x_squared = x_tile * x_tile
        mean_x_squared = torch.mean(x_squared, dim=-1)
        inv_rms_tile = torch.rsqrt(mean_x_squared + eps)

        # Apply normalization and weight
        normalized = x_tile * inv_rms_tile[:, None]
        out[tile_m, :] = (normalized * weight[:].to(torch.float32)).to(out.dtype)

    return out

def baseline_helion(x: torch.Tensor, W: torch.Tensor, eps=1e-5):
    rms = helion_rmsnorm(x, eps)
    return rms @ W
            
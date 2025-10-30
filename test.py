import torch, helion, helion.language as hl
from time import time

# 890.9s to compile
# @helion.kernel(config=helion.Config(block_sizes=[128, 64, 16], indexing=['block_ptr', 'pointer', 'block_ptr'], l2_groupings=[4], load_eviction_policies=['', 'last'], loop_orders=[[0, 1]], num_stages=4, num_warps=4, pid_type='flat', range_flattens=[None, True], range_multi_buffers=[None, None], range_num_stages=[0, 4], range_unroll_factors=[0, 4], range_warp_specializes=[]), static_shapes=True)
# def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
#     m, k = x.size()
#     k, n = y.size()
#     out = torch.empty([m, n], dtype=x.dtype, device=x.device)

#     for tile_m, tile_n in hl.tile([m, n]):
#         acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
#         for tile_k in hl.tile(k):
#             acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
#         out[tile_m, tile_n] = acc

#     return out

# 63.3s 
# @helion.kernel(static_shapes=True, autotune_config_overrides={
#     "range_unroll_factors": [0, 0],
#     "range_num_stages": [0, 0],
#     "num_warps": 4,
#     "num_stages": 3,
#     "block_sizes": [128, 128, 16],
#     "pid_type": "flat",
#     "range_warp_specializes": [],
# })
@helion.kernel(
        print_output_code=True,
        config=helion.Config(
        block_sizes=[128, 128, 16], 
        indexing=['block_ptr', 'block_ptr', 'block_ptr'], 
        l2_groupings=[16], 
        load_eviction_policies=['last', 'last'], 
        loop_orders=[[1, 0]], 
        num_stages=3, 
        num_warps=4, 
        pid_type='flat', range_flattens=[None, None], range_multi_buffers=[None, None], range_num_stages=[0, 0], range_unroll_factors=[0, 0], range_warp_specializes=[]), static_shapes=True)
def matmul1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    k, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            x_tile = x[tile_m, tile_k] # .to(torch.bfloat16)
            w_tile = y[tile_k, tile_n] # .to(torch.bfloat16)
            acc = hl.dot(x_tile, w_tile, acc=acc)
        out[tile_m, tile_n] = acc.to(torch.bfloat16)

    return out


# 519.9s
# @helion.kernel(static_shapes=True, autotune_config_overrides={
#     "range_unroll_factors": [0, 0],
#     "range_num_stages": [0, 0],
# })
@helion.kernel(config=helion.Config(block_sizes=[64, 64, 64], 
                                    indexing=['block_ptr', 'pointer', 'block_ptr'], 
                                    l2_groupings=[16], 
                                    load_eviction_policies=['last', ''], 
                                    loop_orders=[[1, 0]], 
                                    num_stages=3, 
                                    num_warps=8, 
                                    pid_type='flat', 
                                    range_flattens=[None, True], 
                                    range_multi_buffers=[None, True], 
                                    range_num_stages=[0, 0], 
                                    range_unroll_factors=[0, 0], 
                                    range_warp_specializes=[]), static_shapes=True)
def matmul2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    k, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            x_tile = x[tile_m, tile_k] # .to(torch.bfloat16)
            w_tile = y[tile_k, tile_n] # .to(torch.bfloat16)
            acc = hl.dot(x_tile, w_tile, acc=acc)
        out[tile_m, tile_n] = acc.to(torch.bfloat16)

    return out

out = matmul1(torch.randn([4096, 4096], dtype=torch.bfloat16, device="cuda"),
             torch.randn([4096, 4096], dtype=torch.bfloat16, device="cuda"))

# def profile(op, repeats=10):
#     """Average execution time"""
#     op() # warmup
#     torch.cuda.synchronize()
#     start = time()
#     for _ in range(repeats):
#         op()
#     torch.cuda.synchronize()
#     finish = time()
#     return (finish - start) / repeats

# a = torch.randn([4096, 4096], dtype=torch.bfloat16, device="cuda")
# b = torch.randn([4096, 4096], dtype=torch.bfloat16, device="cuda")
# latency = profile(lambda: matmul1(a, b))
# flops = 2 * (4096**3)
# print('matmul1', (flops / latency) / 1e12)

# # latency = profile(lambda: matmul2(a, b))
# # print('matmul2', (flops / latency) / 1e12)

# ref = a @ b
# out = matmul1(a, b)
# print(torch.allclose(ref, out, atol=1e-3, rtol=1e-5), torch.max(torch.abs(ref - out)))

# latency = profile(lambda: a @ b)
# print('Pytorch latency:', (flops / latency) / 1e12)

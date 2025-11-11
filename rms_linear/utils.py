import functools
import torch
from time import time
import torch.utils.benchmark as benchmark
from triton import runtime
import statistics

def profile(op, repeats=10):
    """Average execution time"""
    op() # warmup
    torch.cuda.synchronize()
    start = time()
    for _ in range(repeats):
        op()
    torch.cuda.synchronize()
    finish = time()
    return (finish - start) / repeats

def profile_torch(op, repeats=10, num_threads=1):
    """Accurate timing for a PyTorch operation."""
    t = benchmark.Timer(
        stmt='op()',
        globals={'op': op},
        num_threads=num_threads
    )

    result = t.timeit(repeats)
    return result.mean  # seconds per run

# this is probably the profiling I want to use
def profile_ms(op, repeats=10):

    di = runtime.driver.active.get_device_interface()
    cache = runtime.driver.active.get_empty_cache_for_benchmark()

    clear_cache = functools.partial(
        runtime.driver.active.clear_cache,  # type: ignore[attr-defined]
        runtime.driver.active.get_empty_cache_for_benchmark(),  # type: ignore[attr-defined]
    )
    clear_cache()

    # warmup
    op()
    torch.cuda.synchronize()

    start = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]

    for i in range(repeats):
        clear_cache()
        start[i].record()
        op()
        end[i].record()

    torch.cuda.synchronize()
    return statistics.median([s.elapsed_time(e) for s, e in zip(start, end)])
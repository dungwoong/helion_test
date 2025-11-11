import torch
from impls import *
from utils import profile_ms
from helion._testing import run_example

assert torch.cuda.is_available()
torch.set_default_device('cuda')
torch.backends.cuda.matmul.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "tf32"

def run_benchmark(input_row, input_cols):
    x = torch.randn((input_row, input_cols), dtype=torch.bfloat16)
    w = torch.randn((input_cols,), dtype=torch.bfloat16)
    out = torch_rmsnorm(x, w)
    out_fp32 = torch_rmsnorm(x.to(torch.float32), w.to(torch.float32))
    out_helion = rms_norm_example(x, w)

    print('max diff to fp32:', torch.max(torch.abs(out - out_fp32)).detach().cpu().item())
    print('max diff to helion:', torch.max(torch.abs(out - out_helion)).detach().cpu().item())
    tlatency_ms = profile_ms(lambda: torch_rmsnorm(x, w), repeats=10)
    gflops = (get_rms_flops(x) / tlatency_ms) / 1e6
    print(f'PYTORCH {tlatency_ms=} {gflops=}')

    hlatency_ms = profile_ms(lambda: rms_norm_example(x, w), repeats=10)
    gflops = (get_rms_flops(x) / hlatency_ms) / 1e6
    print(f'HELION {hlatency_ms=} {gflops=}')

    print(f'Speedup = {tlatency_ms / hlatency_ms}')

    run_example(
        rms_norm_example,
        torch_rmsnorm,
        (x, w, 1e-5),
        kernel_name="helion_fwd_kernel",
        baseline_name="torch",
        rtol=1e-3,
        atol=1e-3,
    )

if __name__ == '__main__':
    # for first_dim in (16, 128, 256, 1024, 4096):
    #     print(f'running {first_dim}')
    #     run_benchmark(first_dim, 1024, 4096)
    # run_benchmark(2048, 8192) # reproduced helion outputs
    run_benchmark(16, 1024)

    # TODO profile rmsnorm helion vs other
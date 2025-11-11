import torch
from impls import baseline, get_flops, baseline_helion
from utils import profile_ms

assert torch.cuda.is_available()
torch.set_default_device('cuda')

def run_benchmark(input_row, input_cols, output_cols):
    x = torch.randn((input_row, input_cols), dtype=torch.bfloat16)
    w = torch.randn((input_cols, output_cols), dtype=torch.bfloat16)
    out = baseline(x, w)
    out_helion = baseline_helion(x, w)

    print('max diff:', torch.max(torch.abs(out - out_helion)).detach().cpu().item())
    latency_ms = profile_ms(lambda: baseline(x, w), repeats=10)
    tflops = (get_flops(x, w) / latency_ms) / 1e9
    print(f'PYTORCH {latency_ms=} {tflops=}')

if __name__ == '__main__':
    # for first_dim in (16, 128, 256, 1024, 4096):
    #     print(f'running {first_dim}')
    #     run_benchmark(first_dim, 1024, 4096)
    run_benchmark(16, 1024, 4096)

    # TODO profile rmsnorm helion vs other
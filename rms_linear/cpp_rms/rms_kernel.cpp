#include "my_rms.cuh"
#include <torch/extension.h>
#include <ATen/ATen.h>

void my_rmsnorm_launcher(at::Tensor x, at::Tensor y, float eps) {
    // assert x.cols / 32 is a multiple of 4

}
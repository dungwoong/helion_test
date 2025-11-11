#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

// LEARNNGS
// - We need to have multiple blocks do 1 thing because we don't know cols at compile time, THIS COULD AFFECT STATICSHAPES but ok
// - We need to somehow handle the broadcasting of w
//  - We can try marking it as const so it may cache in the read only cache(see restrict and const)
// - __grid_constant__ was used to pass stuff into kernels without moving to device mem(although it's supposed to just mark something constant across all blocks). Used in ThunderKittens
// - __restrict__ and const are used to try enabling read-only optimizations
// - float accumulation, first convert operands to float and then accumulate
// - I had an indexing problem where I mixed global with local indices so it was getting OOB *((int4 *)(&threadTile[start_col + i * 8])) = *(int4 *)(&X[(row * C) + start_col + (i * 256)]);
//  - maybe I can annotate vars with what layer I wanna use them at

// TODO look at what inline means not for constexprs

// To try: multiple rows per block

// X is r*c, w is just c
// naive, let's just do 1 warp per row right now and assert that C / (32 * 8)
namespace boi {
template <int WARP_TILE>
__global__ void rmsnorm(const bf16* __restrict__ X, const bf16* __restrict__ w, bf16* out, float eps, const int R, const int C) {
    // ok every warp holds <tile> elements, and then we use as many warps as we need to capture everything
    // we then have a shared sum, and atomic add to it, so it's like tree reduction
    constexpr int threadTileSize = WARP_TILE / 32;
    constexpr int numLoops = threadTileSize / 8;
    int warpid = threadIdx.x / 32;
    int laneid = threadIdx.x % 32;
    bf16 threadTile[threadTileSize];
    bf16 wTile[threadTileSize]; // same size for broadcast

    __shared__ float shared_sum;
    int row = blockIdx.x;
    int start_col = (warpid * WARP_TILE) + (laneid * 8); // TODO we can try a different load pattern that's more interleaved

    // 1. Load
    for (uint i = 0; i < numLoops; ++i) {
        // load in 8 things
        // we don't need smem do we
        *((int4 *)(&threadTile[i * 8])) = *(int4 *)(&X[(row * C) + start_col + (i * 256)]);
    }
    
    // 2. Square + sum
    // 2.1 local sum
    float localSum = 0;
    for (uint i = 0; i < 1; ++i) {
        localSum += __bfloat162float(threadTile[i]) * __bfloat162float(threadTile[i]);
    }

    // 2.2 warp shuffle

    // /n, +eps, sqrt
    // divide stuff by the thing
}
}


#include <iostream>
#include <string>
#include <fstream>

#define CudaCheckError()    __cudaCheckError( __FILE__, __LINE__ )
inline void __cudaCheckError( const char *file, const int line ) {
    cudaError err = cudaGetLastError();
    if ( cudaSuccess != err )
    {
        fprintf( stderr, "cudaCheckError() failed at %s:%i : %s\n",
                 file, line, cudaGetErrorString( err ) );
        exit( -1 );
    }
    // More careful checking. However, this will affect performance.
    // Comment away if needed.
    err = cudaDeviceSynchronize();
    if( cudaSuccess != err )
    {
        fprintf( stderr, "cudaCheckError() with sync failed at %s:%i : %s\n",
                 file, line, cudaGetErrorString( err ) );
        exit( -1 );
    }
}

int main() {
    std::cout << "Entered main!" << std::endl;

    constexpr int r = 1024;
    constexpr int c = 4096;

    bf16 *x = new bf16[r * c];
    bf16 *w = new bf16[c];
    bf16 *o = new bf16[r * c];

    bf16 *d_x, *d_w, *d_o;
    cudaMalloc(&d_x, r * c * sizeof(bf16));
    cudaMalloc(&d_w, c * sizeof(bf16));
    cudaMalloc(&d_o, r * c * sizeof(bf16));

    // 1 y per row
    std::cout << "Starting kernel\n";
    constexpr int tileSize = 2048;
    dim3 grid(r);
    dim3 block(32 * (c / tileSize));
    boi::rmsnorm<tileSize><<<grid, block>>>(d_x, d_w, d_o, 1e-5f, r, c);
    cudaDeviceSynchronize();
    CudaCheckError();

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_o);
    delete[] x, w, o;
    std::cout << "Done" << std::endl;
}
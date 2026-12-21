// ZW810E BF16 GEMV. One or multiple output rows per CTA with 128-bit loads.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using T = __nv_bfloat16;

__device__ __forceinline__ float reduce(float x) {
#pragma unroll
    for (int step = 16; step; step >>= 1) x += __shfl_down_sync(0xffffffff, x, step);
    return x;
}

template<int K, int THREADS, int ROWS, int LANES>
__global__ void gemv(const T* __restrict__ x, const T* __restrict__ w,
                     T* __restrict__ y, int perm, int blocks) {
    static_assert(K % (8 * THREADS) == 0, "exact load count");
    const int col = threadIdx.x;
    const int local = threadIdx.y;
    int idx = blockIdx.x;
    if (perm > 1) idx = (idx % perm) * (blocks / perm) + idx / perm;
    const int row = idx * ROWS + local;
    float a[LANES] = {};
    auto vx = reinterpret_cast<const uint4*>(x);
    auto vw = reinterpret_cast<const uint4*>(w + row * K);
#pragma unroll
    for (int tile = 0; tile < K / (8 * THREADS); ++tile) {
        const int off = tile * THREADS + col;
        const uint4 xa = vx[off], wa = vw[off];
        const auto xb = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const auto wb = reinterpret_cast<const __nv_bfloat162*>(&wa);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xv = __bfloat1622float2(xb[i]);
            const float2 wv = __bfloat1622float2(wb[i]);
            a[(2*i)%LANES] += xv.x * wv.x;
            a[(2*i+1)%LANES] += xv.y * wv.y;
        }
    }
    float total = a[0];
#pragma unroll
    for (int i=1; i<LANES; ++i) total += a[i];
    total = reduce(total);
    if constexpr (THREADS > 32) {
        constexpr int warps = THREADS / 32;
        __shared__ float sums[ROWS][warps];
        if (col % 32 == 0) sums[local][col/32] = total;
        __syncthreads();
        if (col == 0) {
            float result = sums[local][0];
#pragma unroll
            for (int j=1; j<warps; ++j) result += sums[local][j];
            y[row] = __float2bfloat16(result);
        }
    } else if (col == 0) {
        y[row] = __float2bfloat16(total);
    }
}

template<int K, int TP, int R>
int launch(const T* x, const T* w, T* y, int n, int lanes, int perm, cudaStream_t stream) {
    const int blocks = n/R;
    if (n%R || perm < 1 || blocks%perm) return -1;
    const dim3 shape(TP,R);
#define KERNEL(L) gemv<K,TP,R,L><<<blocks,shape,0,stream>>>(x,w,y,perm,blocks)
    switch (lanes) {
        case 2: KERNEL(2); break;
        case 8: KERNEL(8); break;
        default: return -2;
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int vector_kernel(const T* x, const T* w, T* y, int n, int k, int threads,
                             int rows, int lanes, int perm, cudaStream_t stream) {
#define TRY(K,T,R) if (k==K && threads==T && rows==R) return launch<K,T,R>(x,w,y,n,lanes,perm,stream);
#define SHAPES(K) TRY(K,32,2) TRY(K,32,4) TRY(K,32,8) TRY(K,64,1) TRY(K,64,2) TRY(K,64,4) TRY(K,128,1) TRY(K,128,2) TRY(K,128,4)
    SHAPES(5120)
    SHAPES(6144)
    SHAPES(17408)
    return -3;
}

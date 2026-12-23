#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
using __ppu_bfloat16 = __nv_bfloat16;
#include <hggc_mma.h>
using bf = __nv_bfloat16;
using b2 = __nv_bfloat162;
// 两个 4-bit 码分别放入 BF16 的尾数。128 + code - 136 精确恢复有符号整数。
// 这里不乘 scale。每组的两个 K16 点积都完成后，在 FP32 下乘一次组尺度。
__device__ __forceinline__ uint cv(uint u) {
    uint z = (u & 0x000f000f) | 0x43004300;
    b2 q = __hsub2(*reinterpret_cast<b2 *>(&z), __float2bfloat162_rn(136.f));
    return *reinterpret_cast<uint *>(&q);
}
__device__ __forceinline__ void dot(uint2 x, uint w, float4 &acc) {
    uint4 b = make_uint4(cv(w), cv(w >> 4), cv(w >> 8), cv(w >> 12));
    awmma::mma_dense_sync<8, 16, 16, float, bf, bf, float>(&acc, &x, &b, &acc, false);
}
struct alignas(32) Pair {
    float4 lo, hi;
};
__device__ __forceinline__ void dot16(uint4 x, uint w, Pair &acc) {
    uint4 b = make_uint4(cv(w), cv(w >> 4), cv(w >> 8), cv(w >> 12));
    awmma::mma_dense_sync<16, 16, 16, float, bf, bf, float>(&acc, &x, &b, &acc, false);
}
// 每个 warp 处理 T 个 16 列的 tile 和 R 个 8 行的激活片段。
// 不同 split 处理的 K 范围互不重叠，不使用原子累加。
template <int T, int R = 1>
__global__ void groupdot(const uint4 *__restrict__ x, const uint2 *__restrict__ w,
                         const half *__restrict__ s, float4 *__restrict__ dst, int G, int splits) {
    int lane = threadIdx.x % 32;
    int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int row = id / splits, split = id % splits;
    int span = G / splits;
    float4 acc[T][R] = {};
    for (int g = split * span; g < (split + 1) * span; g++) {
        uint4 a = x[g * 32 * R + lane];
        uint4 b;
        if constexpr (R == 2)
            b = x[g * 64 + lane + 32];
#pragma unroll
        for (int j = 0; j < T; j++) {
            int h = (row * T + j) * G + g;
            uint2 z = w[h * 32 + lane];
            half2 *ptr = (half2 *)(s + h * 16 + (lane % 4) * 4);
            float2 s0 = __half22float2(ptr[0]), s1 = __half22float2(ptr[1]);
            Pair v = {};
            if constexpr (R == 1) {
                dot(make_uint2(a.x, a.y), z.x, v.lo);
                dot(make_uint2(a.z, a.w), z.y, v.lo);
            } else {
                dot16(make_uint4(a.x, a.y, b.x, b.y), z.x, v);
                dot16(make_uint4(a.z, a.w, b.z, b.w), z.y, v);
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                float4 f = r ? v.hi : v.lo;
                acc[j][r].x += f.x * s0.x;
                acc[j][r].y += f.y * s0.y;
                acc[j][r].z += f.z * s1.x;
                acc[j][r].w += f.w * s1.y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < T; j++)
        for (int r = 0; r < R; r++)
            dst[(((row * T + j) * R + r) * splits + split) * 32 + lane] = acc[j][r];
}
__global__ void reduce(const float4 *buf, bf *y, int M, int N, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, l = i % 32, row = l / 4;
    int tile = i / 32;
    if (M > 8) {
        row += 8 * (tile % 2);
        tile /= 2;
    }
    float4 acc = {};
    for (int s = 0; s < splits; s++) {
        float4 a = buf[(i / 32 * splits + s) * 32 + l];
        acc.x += a.x;
        acc.y += a.y;
        acc.z += a.z;
        acc.w += a.w;
    }
    if (row < M) {
        b2 *p = (b2 *)(y + row * N + tile * 16 + (l % 4) * 4);
        p[0] = __floats2bfloat162_rn(acc.x, acc.y);
        p[1] = __floats2bfloat162_rn(acc.z, acc.w);
    }
}
// 单行复用同一布局，每个 block 计算 16 个输出通道。
template <int W, int U>
__global__ void mv(const uint4 *__restrict__ x, const uint2 *__restrict__ w,
                   const half *__restrict__ s, bf *__restrict__ y, int G) {
    const unsigned l = threadIdx.x % 32, n = blockIdx.x;
    unsigned col = l / 4 % 4 * 4 + l / 16;

    float left = 0, right = 0;
    for (unsigned j = 0; j < G; j += W * U) {
#pragma unroll
        for (int u = 0; u < U; u++) {
            unsigned g = j + u * W + threadIdx.x / 32;
            uint4 a = x[g * 4 + (l % 4)];
            uint2 z = w[(n * G + g) * 32 + l];
            float s0 = __half2float(s[(n * G + g) * 16 + col]),
                  s1 = __half2float(s[(n * G + g) * 16 + col + 2]);
            float v0 = 0, v1 = 0;
#pragma unroll
            for (int r = 0; r < 2; r++) {
                uint b = r ? z.y : z.x;
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    float val = __bfloat162float(((bf *)&a)[r * 4 + h]);
                    unsigned shift = (h % 2) * 16 + (h / 2) * 4;
                    v0 += val * (float(int(b >> shift & 15) - 8));
                    v1 += val * (float(int(b >> (shift + 8) & 15) - 8));
                }
            }
            left += v0 * s0;
            right += v1 * s1;
        }
    }
    left += __shfl_xor_sync(0xffffffff, left, 1);
    right += __shfl_xor_sync(0xffffffff, right, 1);
    left += __shfl_xor_sync(0xffffffff, left, 2);
    right += __shfl_xor_sync(0xffffffff, right, 2);
    __shared__ float tmp[W][16];
    if (l % 4 == 0) {
        tmp[threadIdx.x / 32][col] = left;
        tmp[threadIdx.x / 32][col + 2] = right;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float f = 0;
#pragma unroll
        for (int i = 0; i < W; i++)
            f += tmp[i][l];
        y[n * 16 + l] = __float2bfloat16(f);
    }
}
// 将 BF16 激活逆缩放并排列为每个 lane 对应两个 K16 片段。
__global__ void prepare(const bf *x, const float *inv, uint4 *out, int M, int K, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * K / 8)
        return;
    int g = i / (rows * 4), m = i / 4 % rows, k = g * 32 + (i % 4) * 4;
    uint4 v = {};
    if (m < M) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int u = k + r * 16;
            uint2 xx = *(const uint2 *)(x + m * K + u);
            float4 scale = *(const float4 *)(inv + u);
#pragma unroll
            for (int j = 0; j < 4; j++)
                ((bf *)&v)[4 * r + j] =
                    __float2bfloat16(__bfloat162float(((bf *)&xx)[j]) * ((float *)&scale)[j]);
        }
    }
    out[i] = v;
}
// Prefill 从同一份打包权重临时展开。每个 block 对应连续 8 组。
__global__ void expand(const uint2 *w, const half *s, bf *dst, int G) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned l = i % 32, h = i / 32, n = h / G * 16 + l / 4 % 4 * 4 + l / 16;
    uint2 z = w[i];
#pragma unroll
    for (int c = 0; c < 2; c++) {
        float a = __half2float(s[h * 16 + n % 16 + 2 * c]);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            unsigned u = r ? z.y : z.x;
            uint2 d;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int q = int((u >> (8 * c + 16 * (j % 2) + 4 * (j / 2))) & 15) - 8;
                ((bf *)&d)[j] = __float2bfloat16(q * a);
            }
            *(uint2 *)(dst + ((n + 2 * c) * G + h % G) * 32 + 16 * r + (l % 4) * 4) = d;
        }
    }
}
extern "C" int unpack(uint2 *w, half *s, bf *y, int N, int G, cudaStream_t stream) {
    expand<<<N * G / 128, 256, 0, stream>>>(w, s, y, G);
    return cudaGetLastError();
}
extern "C" int decode(bf *x, float *inv, uint4 *a, uint2 *w, half *s, float4 *tmp, bf *y, int M,
                      int N, int G, int splits, cudaStream_t stream) {
    int rows = (M == 1) ? 1 : (M > 8 ? 16 : 8);
    prepare<<<(G * rows + 31) / 32, 128, 0, stream>>>(x, inv, a, M, G * 32, rows);
    if (M == 1) {
        if (N == 34816)
            mv<16, 2><<<N / 16, 512, 0, stream>>>(a, w, s, y, G);
        else if (N == 5120)
            mv<8, 2><<<N / 16, 256, 0, stream>>>(a, w, s, y, G);
        else
            mv<4, 1><<<N / 16, 128, 0, stream>>>(a, w, s, y, G);
    } else {
        int blocks = N / 32 * splits;
#ifdef INT4_FIRST
        // 首版根据输入宽度 G 和输出宽度 N 选择每个 warp 负责的 tile 数。
        if (M > 8 && G == 544)
            groupdot<4, 2><<<blocks / 4, 64, 0, stream>>>(a, w, s, tmp, G, splits);
        else if (M > 8 && G == 192)
            groupdot<1, 2><<<blocks, 64, 0, stream>>>(a, w, s, tmp, G, splits);
        else if (M > 8)
            groupdot<2, 2><<<blocks / 2, 64, 0, stream>>>(a, w, s, tmp, G, splits);
        else if (N == 34816 || G == 192)
            groupdot<2><<<blocks / 2, 64, 0, stream>>>(a, w, s, tmp, G, splits);
        else
            groupdot<4><<<blocks / 4, 64, 0, stream>>>(a, w, s, tmp, G, splits);
#else
        // 调优版用轮换权重的测量结果选择 tile 数，分片数与 fast.py 配套。
        if (M <= 8)
            groupdot<2><<<blocks / 2, 64, 0, stream>>>(a, w, s, tmp, G, splits);
        else if (N == 34816 || N == 16384)
            groupdot<2, 2><<<blocks / 2, 64, 0, stream>>>(a, w, s, tmp, G, splits);
        else
            groupdot<1, 2><<<blocks, 64, 0, stream>>>(a, w, s, tmp, G, splits);
#endif
        reduce<<<N / 64 * (M > 8 ? 2 : 1), 128, 0, stream>>>(tmp, y, M, N, splits);
    }
    return cudaGetLastError();
}

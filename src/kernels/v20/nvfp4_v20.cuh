// src/kernels/v20/nvfp4_v20.cuh - the kernels of nvfp4_v20.hpp. The loop is nvfp4_v20_asm.inc, written by gen_nvfp4_v20.py at build
// time, which also describes the layouts of the tiles and of the int8 rows.
#pragma once
#include "basalt/gpu/runtime.hpp"

#include <cstdint>

#include "nvfp4_v20_asm.inc"

namespace basalt::kernels::v20 {

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
constexpr int kTile = 64;          // weight rows a wave
constexpr int kTok = 8;            // activation rows a tile
constexpr int kUnit = 128;         // values of K a unit
constexpr size_t kActUnit = 1024;  // bytes of a unit's int8 words for a tile of rows

// bytes of T rows' int8 words (their steps follow), and of both; whole pairs of tiles, which a wave of the prompt kernel reads
__host__ __device__ inline size_t act_tiles(int T) { return (size_t) ((T + 2 * kTok - 1) / (2 * kTok)) * 2; }
__host__ __device__ inline size_t act8_bytes(int T, int64_t K) { return act_tiles(T) * (size_t) (K / kUnit) * kActUnit; }
__host__ __device__ inline size_t rows_bytes(int T, int64_t K) { return act8_bytes(T, K) + act_tiles(T) * (size_t) (K / kUnit) * 64; }

// ---- one wave's lanes together
template <int C> __device__ __forceinline__ float dppf(float x) {
    const int i = __builtin_bit_cast(int, x);
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, C, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_of(float x, int l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(uint32_t, x), l)); }
__device__ __forceinline__ float wave_max(float x) {
    x = fmaxf(x, dppf<0xB1>(x));   // neighbours, pairs, halves of 8, of 16
    x = fmaxf(x, dppf<0x4E>(x));
    x = fmaxf(x, dppf<0x141>(x));
    x = fmaxf(x, dppf<0x140>(x));
    return fmaxf(fmaxf(lane_of(x, 0), lane_of(x, 16)), fmaxf(lane_of(x, 32), lane_of(x, 48)));
}

__device__ __forceinline__ float wave_sum(float x) {
    x += dppf<0xB1>(x);
    x += dppf<0x4E>(x);
    x += dppf<0x141>(x);
    x += dppf<0x140>(x);
    return (lane_of(x, 0) + lane_of(x, 16)) + (lane_of(x, 32) + lane_of(x, 48));
}

// 64 consecutive values of a row (block b = value / 64, a value a lane) as int8 with the step for a largest value of mx
__device__ __forceinline__ void put_block(float v, float mx, int lane, int b, int t, int64_t K, uint8_t* aq, float* as) {
    const float step = mx * (1.f / 127.f), inv = mx > 0.f ? 127.f / mx : 0.f;
    const int q = (int) __builtin_rintf(v * inv), tt = t / kTok, r = t % kTok;
    const size_t u = (size_t) tt * (size_t) (K / kUnit) + (b >> 1);
    aq[u * kActUnit + (size_t) (((b & 1) * 8 + (lane >> 3)) * 64 + r * 8 + (lane & 1) * 4 + ((lane >> 1) & 3))] = (uint8_t) (int8_t) q;
    if (lane == 0) as[u * 16 + (b & 1) * 8 + r] = step * (1.f / 64.f);   // the codes are doubled and the group scales times 32
}
__device__ __forceinline__ void put_block(float v, int lane, int b, int t, int64_t K, uint8_t* aq, float* as) { put_block(v, wave_max(fabsf(v)), lane, b, t, K, aq, as); }

__host__ __device__ __forceinline__ float bf16f(uint16_t v) { return __builtin_bit_cast(float, (uint32_t) v << 16); }
__host__ __device__ __forceinline__ uint16_t to_bf16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float value(float v) { return v; }
__device__ __forceinline__ float value(uint16_t v) { return bf16f(v); }

// bf16 or fp32 rows to int8 rows, 64 * S values of a row a block, with one step
template <class X, int S>
__global__ void __launch_bounds__(64 * S) quant_kernel(const X* __restrict__ x, int64_t ld, int64_t K, uint8_t* __restrict__ aq, float* __restrict__ as) {
    __shared__ float part[S];
    const int l = threadIdx.x & 63, wv = S > 1 ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6) : 0, b = blockIdx.x * S + wv, t = blockIdx.y;
    const float v = value(x[(size_t) t * ld + b * 64 + l]);
    float mx = wave_max(fabsf(v));
    if constexpr (S > 1) {
        if (l == 0) part[wv] = mx;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < S; ++i) mx = fmaxf(mx, part[i]);
    }
    put_block(v, mx, l, b, t, K, aq, as);
}

// the RMS norm of fp32 rows, x * rsqrt(mean(x^2) + eps) * w, as int8 rows with a step per 256 values: a row a block, its waves side by side
__global__ void __launch_bounds__(256) norm_quant_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, int64_t K, uint8_t* __restrict__ aq, float* __restrict__ as) {
    __shared__ float part[2][4];
    const int t = blockIdx.x, l = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), nb = (int) (K / 64);
    const float* r = x + (size_t) t * K;
    float s = 0.f;
    for (int b = wv; b < nb; b += 4) { const float v = r[b * 64 + l]; s += v * v; }
    s = wave_sum(s);
    if (l == 0) part[1][wv] = s;
    __syncthreads();
    s = part[1][0] + part[1][1] + part[1][2] + part[1][3];
    const float inv = 1.f / sqrtf(s / (float) K + eps);
    for (int b = wv, i = 0; b < nb; b += 4, i ^= 1) {   // the largest values change sides, so that one barrier a round is enough
        const float v = r[b * 64 + l] * inv * w[b * 64 + l], mx = wave_max(fabsf(v));
        if (l == 0) part[i][wv] = mx;
        __syncthreads();
        put_block(v, fmaxf(fmaxf(part[i][0], part[i][1]), fmaxf(part[i][2], part[i][3])), l, b, t, K, aq, as);
    }
}

// planes (nvfp4_planes.hpp) to the layout of the loop, a matrix of the same size: 64 rows a tile, codes [tile][K / 32][64][16 bytes], scales
// [tile][K / 128][64][8 bytes]. A group whose scale is 0 gets codes 0, since the loop reads every scale as a normal number.
// A tile's codes, and two tiles' scales, take the bytes that the same rows have in the planes: the call gives copies of both for some
// rows, a multiple of 128, and where these rows' tiles go.
__global__ void __launch_bounds__(64) relayout_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int64_t K, uint8_t* __restrict__ dst, uint8_t* __restrict__ dst_s) {
    const int l = threadIdx.x;
    const int64_t tile = blockIdx.x, r = tile * 64 + l;
    for (int64_t u = blockIdx.y; u < K / kUnit; u += gridDim.y) {
        uint32_t sc[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t g = u * 8 + j;
            const uint32_t b = scales[((r / 128) * (K / 64) + g / 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)];
            sc[j >> 2] |= b << (8 * (j & 3));
        }
        const u32x4* in = reinterpret_cast<const u32x4*>(codes + r * (K / 2) + u * 64);
        u32x4* out = reinterpret_cast<u32x4*>(dst + (size_t) (tile * (K / 32) + u * 4) * 1024) + l;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u32x4 c = in[i];
            const uint32_t w = sc[i >> 1] >> (16 * (i & 1));
            if (!(w & 0xff)) c.x = c.y = 0;
            if (!(w & 0xff00)) c.z = c.w = 0;
            out[i * 64] = c;
        }
        uint32_t* os = reinterpret_cast<uint32_t*>(dst_s + (size_t) (tile * (K / kUnit) + u) * 512) + 2 * l;
        os[0] = sc[0];
        os[1] = sc[1];
    }
}

// The largest scale of a row's every 256 values, [tile][K / 256][64], of a matrix in tiles: what the prompt kernel rescales against
__global__ void __launch_bounds__(64) top_scale_kernel(const uint8_t* __restrict__ sp, int64_t K, uint8_t* __restrict__ top) {
    const int l = threadIdx.x;
    const int64_t tile = blockIdx.x;
    for (int64_t j = blockIdx.y; j < K / 256; j += gridDim.y) {
        uint32_t mx = 1;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t* s = reinterpret_cast<const uint32_t*>(sp + (size_t) (tile * (K / kUnit) + j * 2 + u) * 512) + 2 * l;
#pragma unroll
            for (int i = 0; i < 8; ++i) mx = max(mx, (s[i >> 2] >> (8 * (i & 3))) & 0xffu);
        }
        top[(size_t) (tile * (K / 256) + j) * 64 + l] = (uint8_t) mx;
    }
}

// BF16 rows to int8 tiles (gen_nvfp4_v20.py, I8Loop), every 64 values of a row with their own step
__global__ void __launch_bounds__(256) relayout_i8_kernel(const uint16_t* __restrict__ src, int64_t K, uint8_t* __restrict__ dst, float* __restrict__ dst_s) {
    const int l = threadIdx.x & 63, wv = threadIdx.x >> 6, at = wv * 64 + l;   // a block: a row's 256 values
    const int64_t r = blockIdx.x, tile = r / 64, row = r & 63, k0 = (int64_t) blockIdx.y * 256;
    const float v = bf16f(src[r * K + k0 + at]), mx = wave_max(fabsf(v)), inv = mx > 0.f ? 127.f / mx : 0.f;
    const int64_t k = k0 + at, u = k / kUnit, i = k % 16;   // value i of 16: its word and byte
    dst[(size_t) (tile * (K / kUnit) + u) * 8192 + (size_t) ((k % kUnit) / 16) * 1024 + row * 16 + (i / 8) * 8 + (i & 1) * 4 + ((i % 8) >> 1)] = (uint8_t) (int8_t) (int) __builtin_rintf(v * inv);
    if (l == 0) dst_s[(size_t) (tile * (K / kUnit) + u) * 128 + row * 2 + (k % kUnit) / 64] = mx * (64.f / 127.f);   // the activations' steps are over 64
}

enum class Epi { Store, Add, AddBf16, SwiGLU };
struct Args {
    const uint8_t* w[3];
    const uint8_t* sp[3];     // the scales
    const uint8_t* top[2];    // prompt: the largest scales
    const float* scale[3];
    float* y[3];
    uint16_t* y16[3];
    int64_t ld_y[3];
    int tile0[4];             // a matrix's first tile
    int n, T, epi;
    int64_t K;
    const uint8_t* aq;
    const float* as;
    uint16_t* h16;            // SwiGLU: the rows as bf16, and as int8 with their steps
    uint8_t* hq;
    float* hs;
    int64_t rows;             // SwiGLU: rows of a matrix
};

// ---- prompt chunks (PromptLoop in gen_nvfp4_v20.py)
// A block is a tile of 64 weight rows (NM 2: of gate, then of up) and 16 MR tokens, MR a wave. A token's sums run over K in the same order
// whatever the chunk's length and MR.
template <int NM, int SPS, int MR>
__global__ void __launch_bounds__(1024) prompt_kernel(const Args a) {
    typedef PromptLoop<SPS, MR> L;
    constexpr bool HOLD = NM == 2 && MR == 16;            // half of the gates in shared memory, for want of registers
    constexpr int HR = NM == 1 ? 1 : HOLD ? MR / 2 : MR;
    __shared__ __align__(16) uint32_t sm[2][32][64][2];   // the decoded weights
    __shared__ float held[HOLD ? 16 : 1][HOLD ? HR : 1][64];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lt = blockIdx.y, t0 = (blockIdx.x * 16 + wv) * MR, live = min(MR, a.T - t0), units = (int) (a.K / kUnit);
    const uint8_t* aq = a.aq + (size_t) (t0 / kTok) * units * kActUnit + (t0 % kTok) * 8;
    const float* as = a.as + (size_t) (t0 / kTok) * units * 16 + t0 % kTok;
    const unsigned rd = (unsigned) (uintptr_t) &sm[0][0][0][0] + lane * 8, wr = rd + wv * 1024;
    const int64_t r = (int64_t) lt * 64 + lane;
    float gate[HR];
#pragma clang loop unroll(disable)
    for (int m = 0; m < NM; ++m) {
        const uint8_t* w = a.w[m] + ((size_t) lt * units + (wv >> 3)) * 4096 + ((wv >> 1) & 3) * 1024 + (wv & 1) * 8;
        const uint8_t* sp = a.sp[m] + ((size_t) lt * units + (wv >> 3)) * 512 + (wv & 7);
        const uint8_t* top = a.top[m] + (size_t) lt * (units >> 1) * 64;
        if (live <= 0) L::idle(w, sp, top, units >> 1, lane, rd, wr);
        else {
            const float sc = a.scale[m] ? *a.scale[m] : 1.f;
            const typename L::Y y = L::run(w, sp, top, aq, as, (unsigned) units * kActUnit, (unsigned) units * 64, units >> 1, lane, rd, wr);
            // The rows' addresses are made from here on. Hoisted out of the loop, they would take registers the assembly needs, and a
            // vector register must never spill: the assembly overwrites s[96:99], where the compiler keeps the scratch buffer.
            int row0 = t0;
            asm volatile("" : "+s"(row0));
            if (NM == 2 && m == 0) {
#pragma unroll
                for (int t = 0; t < MR; ++t) {
                    const float g = y[t] * sc, h = g / (1.f + expf(-g));
                    if (t < HR) gate[t] = h;
                    else if constexpr (HOLD) held[wv][t - HR][lane] = h;
                }
            } else {
#pragma unroll
                for (int t = 0; t < MR; ++t) {
                    if (t >= live) break;
                    float v = y[t] * sc;
                    if constexpr (NM == 2) {
                        if (t < HR) v *= gate[t];
                        else if constexpr (HOLD) v *= held[wv][t - HR][lane];
                        if (a.y[0]) a.y[0][(size_t) (row0 + t) * a.ld_y[0] + r] = v;
                        if (a.hq) put_block(v, lane, lt, row0 + t, a.rows, a.hq, a.hs);
                    } else {
                        float* d = a.y[0] + (size_t) (row0 + t) * a.ld_y[0] + r;
                        if (a.epi == (int) Epi::Add) *d += v;
                        else *d = v;
                    }
                }
            }
        }
        __syncthreads();   // the next matrix's weights go where the others may still read
    }
}

template <bool W8, int LV, int R> struct Loop { typedef NvLoop<LV, R> T; };
template <int LV, int R> struct Loop<true, LV, R> { typedef I8Loop<LV, R> T; };

// A block is one tile of 64 rows of a matrix (NM 2: of gate and up) and eight activation rows; its waves split K in P ranges and add up
// in shared memory. Which wave does what depends on the shapes only, so a row's bits do not depend on the rows beside it.
template <int LV0, int R, int NM, int P, bool W8 = false>
__global__ void __launch_bounds__(64 * NM * P) gemm_kernel(const Args a) {
    constexpr int NW = NM * P, ML = LV0 ? LV0 : kTok;
    __shared__ float red[NW > 1 ? NW * ML * 64 : 1];
    const int lane = threadIdx.x & 63, wv = NW > 1 ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6) : 0, part = wv % P;
    const int tile = blockIdx.y, tt = blockIdx.x, t0 = tt * kTok, live = min(kTok, a.T - t0);
    int m = NM == 2 ? wv / P : 0;
    if constexpr (NM == 1) while (m + 1 < a.n && tile >= a.tile0[m + 1]) ++m;
    const int lt = tile - (NM == 1 ? a.tile0[m] : 0), units = (int) (a.K / kUnit);
    auto go = [&]<int LV>() __device__ {
        typedef typename Loop<W8, LV, R>::T L;
        constexpr size_t CB = W8 ? 8192 : 4096;   // bytes of a unit's codes for a tile
        const int ni = units / L::kUnits, i0 = part * ni / P, i1 = (part + 1) * ni / P, u0 = i0 * L::kUnits;
        const auto y = L::run(a.w[m] + ((size_t) lt * units + u0) * CB, a.sp[m] + ((size_t) lt * units + u0) * 512, a.aq + ((size_t) tt * units + u0) * kActUnit,
                              a.as + ((size_t) tt * units + u0) * 16, i1 - i0, (unsigned) lane);
        if constexpr (NW > 1) {
#pragma unroll
            for (int t = 0; t < LV; ++t) red[(wv * LV + t) * 64 + lane] = y[t];
            __syncthreads();
        }
        auto sum = [&](int mm, int t) __device__ {
            if constexpr (NW == 1) return (float) y[t];
            float s = red[(mm * P * LV + t) * 64 + lane];
#pragma unroll
            for (int p = 1; p < P; ++p) s += red[((mm * P + p) * LV + t) * 64 + lane];
            return s;
        };
        const float sc0 = a.scale[NM == 2 ? 0 : m] ? *a.scale[NM == 2 ? 0 : m] : 1.f, sc1 = NM == 2 && a.scale[1] ? *a.scale[1] : 1.f;
        const int64_t r = (int64_t) lt * 64 + lane;
        auto end = [&](int t) __device__ {
#pragma clang fp contract(off)   // the same rounding in every variant
            if constexpr (NM == 2) {
                const float g = sum(0, t) * sc0, u = sum(1, t) * sc1, h = g / (1.f + expf(-g)) * u;
                if (a.y[0]) a.y[0][(size_t) (t0 + t) * a.ld_y[0] + r] = h;
                if (a.h16) a.h16[(size_t) (t0 + t) * a.rows + r] = to_bf16(h);
                if (a.hq) put_block(h, lane, lt, t0 + t, a.rows, a.hq, a.hs);
            } else {
                const float v = sum(0, t);
                if (a.epi == (int) Epi::AddBf16) {
                    uint16_t* d = a.y16[m] + (size_t) (t0 + t) * a.ld_y[m] + r;
                    *d = to_bf16(bf16f(*d) + v * sc0);   // not __fadd_rn: HIP's is an inline a + b that still fuses
                } else {
                    float* d = a.y[m] + (size_t) (t0 + t) * a.ld_y[m] + r;
                    if (a.epi == (int) Epi::Add) *d += v * sc0;
                    else *d = v * sc0;
                }
            }
        };
        if constexpr (NW == 1) {
#pragma unroll
            for (int t = 0; t < LV; ++t) end(t);
        } else {
            for (int t = wv; t < LV; t += NW) end(t);
        }
    };
    if constexpr (LV0 > 0) go.template operator()<LV0>();
    else switch (live) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        case 4: go.template operator()<4>(); break;
        case 5: go.template operator()<5>(); break;
        case 6: go.template operator()<6>(); break;
        case 7: go.template operator()<7>(); break;
        default: go.template operator()<8>();
    }
}

typedef void (*Fn)(Args);
template <int NM, int SPS> Fn prompt_pick(int lg) {
    static const Fn f[5] = {prompt_kernel<NM, SPS, 1>, prompt_kernel<NM, SPS, 2>, prompt_kernel<NM, SPS, 4>, prompt_kernel<NM, SPS, 8>, prompt_kernel<NM, SPS, 16>};
    return f[lg];
}
template <int R, int NM, int P, bool W8 = false> Fn pick(int lv) {
    static const Fn f[9] = {gemm_kernel<0, R, NM, P, W8>, gemm_kernel<1, R, NM, P, W8>, gemm_kernel<2, R, NM, P, W8>, gemm_kernel<3, R, NM, P, W8>, gemm_kernel<4, R, NM, P, W8>,
                            gemm_kernel<5, R, NM, P, W8>, gemm_kernel<6, R, NM, P, W8>, gemm_kernel<7, R, NM, P, W8>, gemm_kernel<8, R, NM, P, W8>};
    return f[lv];
}

}  // namespace basalt::kernels::v20

// src/kernels/v20/attn_v20.cuh - attention on gfx906 (Vega 20) for heads of 128 whose keys and values stay in their cache as
// they are: no tensor cores to emulate, no copy through shared memory. A wave takes NQ queries that read the same key/value head (4, 8
// or 16) and a range of the keys, 64 keys a step, a key a lane. The queries sit in scalar registers, so a dot product with 64 keys is one
// vector instruction a word; then a lane holds two of the 128 dims and the values' weights go through scalar registers. The softmax is
// online in fp32, base 2: a query's reference moves only when a score passes the largest so far by 6, a weight below 2^-kAttnCut of it
// counts in the sum of weights alone, and 16 keys at a time are left out when that holds for all their weights. A second kernel adds the
// ranges up. Every decision is a query's own: its bits do not depend on NQ or on the queries beside it.
//
// The keys of a cache are int8 with a scale per 64 values (the queries in two int8 digits, 15 bits against their largest value) or
// fp16 (the queries fp16). gen_attn_v20.py writes the products of the queries with the keys.
#pragma once
#include "basalt/gpu/runtime.hpp"

#include <cstdint>
#include <type_traits>

namespace basalt::kernels::v20 {

#include "attn_v20_asm.inc"

#define V20_CONST __attribute__((address_space(4)))   // constant memory: a wave's uniform reads become scalar loads
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));

constexpr int kAttnKeys = 64;         // keys a step, on a fixed grid of positions
constexpr int kAttnWords = 64;        // words of a query (gen_attn_v20.py)
constexpr int kAttnWaves = 480;       // waves a launch aims at (240 run side by side)
constexpr int kAttnRanges = 24;       // ranges a row's keys are dealt to at most
constexpr float kAttnCut = 20.f;
constexpr float kAttnUp = 9.f;        // a query's reference sits this far below its largest score so far: weights of 2^-11 to 2^15, normal fp16
constexpr float kAttnLow = -1e30f;

template <int C> __device__ __forceinline__ uint32_t attn_dpp(uint32_t x) { return (uint32_t) __builtin_amdgcn_update_dpp((int) x, (int) x, C, 0xf, 0xf, true); }
__device__ __forceinline__ float attn_lane(float x, int l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(uint32_t, x), l)); }
template <class Op> __device__ __forceinline__ float attn_row(float x, Op op) {   // over a lane's 16 neighbours
    const auto d = [](float v, auto c) { return __builtin_bit_cast(float, attn_dpp<decltype(c)::value>(__builtin_bit_cast(uint32_t, v))); };
    x = op(x, d(x, std::integral_constant<int, 0xB1>{}));
    x = op(x, d(x, std::integral_constant<int, 0x4E>{}));
    x = op(x, d(x, std::integral_constant<int, 0x141>{}));
    return op(x, d(x, std::integral_constant<int, 0x140>{}));
}
__device__ __forceinline__ float attn_max(float x) {
    x = attn_row(x, [](float a, float b) { return fmaxf(a, b); });
    return fmaxf(fmaxf(attn_lane(x, 0), attn_lane(x, 16)), fmaxf(attn_lane(x, 32), attn_lane(x, 48)));
}
__device__ __forceinline__ float attn_sum(float x) {
    x = attn_row(x, [](float a, float b) { return a + b; });
    return (attn_lane(x, 0) + attn_lane(x, 16)) + (attn_lane(x, 32) + attn_lane(x, 48));
}

// Which query sits where: a unit is NQ queries of one key/value head, `heads` heads of `rows` rows
struct AttnMap {
    int n_head, group, nq, heads, rows;
    __host__ __device__ int wide() const { return n_head / heads; }                        // units side by side in a row
    __host__ __device__ int units(int n) const { return (n + rows - 1) / rows * wide(); }  // of n rows
    __host__ __device__ int unit(int row, int head) const { return row / rows * wide() + head / heads; }
    __host__ __device__ int slot(int row, int head) const { return row % rows * heads + head % heads; }
    __host__ __device__ int row0(int unit) const { return unit / wide() * rows; }
    __host__ __device__ int kv_head(int unit) const { return unit % wide() * heads / group; }
};
__host__ __device__ inline AttnMap attn_map(int n_head, int n_kv, int nq) {
    const int g = n_head / n_kv, h = nq < g ? nq : g;
    return {n_head, g, nq, h, nq / h};
}
// The fewest queries a wave that keep a launch near kAttnWaves
inline int attn_queries(int rows, int n_head, int ranges) {
    int nq = 4;
    while (nq < 16 && rows * n_head / nq * ranges > kAttnWaves) nq *= 2;
    return nq;
}

// fp32 queries [rows][n_head][128] to their units, a query a half wave; I8: two digits and the step (times `scale`, in log2 units)
template <bool I8>
__global__ void __launch_bounds__(64) attn_pack_kernel(const float* __restrict__ q, int row0, int rows, float scale, AttnMap map, uint32_t* __restrict__ words, float* __restrict__ steps) {
    const int l = threadIdx.x & 31, id = blockIdx.x * 2 + (threadIdx.x >> 5);
    const int i = min(id, rows * map.n_head - 1), row = i / map.n_head, head = i - row * map.n_head;
    const float4 v4 = reinterpret_cast<const float4*>(q + ((size_t) (row0 + row) * map.n_head + head) * 128)[l];
    const float v[4] = {v4.x, v4.y, v4.z, v4.w};
    const size_t query = (size_t) map.unit(row, head) * map.nq + map.slot(row, head);
    uint32_t* to = words + (size_t) map.unit(row, head) * (map.nq * kAttnWords) + map.slot(row, head);
    if constexpr (I8) {
        float mx = attn_row(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), [](float a, float b) { return fmaxf(a, b); });
        const float ma = fmaxf(attn_lane(mx, 0), attn_lane(mx, 16)), mb = fmaxf(attn_lane(mx, 32), attn_lane(mx, 48));
        mx = threadIdx.x < 32 ? ma : mb;
        const float inv = mx > 0.f ? 16319.f / mx : 0.f;   // high * 128 + low, high within 127 and low in -64..63
        uint32_t hi = 0, lo = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int x = (int) __builtin_rintf(v[k] * inv), h = (x + 64) >> 7;
            hi |= (uint32_t) (h & 0xff) << (8 * k);
            lo |= (uint32_t) ((x - h * 128) & 0xff) << (8 * k);
        }
        if (id >= rows * map.n_head) return;
        const int at = l / 16 * 32 + l % 16;               // a half's high digits, then its low ones
        to[at * map.nq] = hi;
        to[(at + 16) * map.nq] = lo;
        if (l == 0) steps[query] = mx / 16319.f * scale;
    } else {
        if (id >= rows * map.n_head) return;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const h2 a = {(_Float16) v[2 * p], (_Float16) v[2 * p + 1]};
            to[(l * 2 + p) * map.nq] = __builtin_bit_cast(uint32_t, a);
        }
        if (l == 0) steps[query] = scale;
    }
}

// One key/value head's cache: position p's keys at k + cell(p) * kstride, a ring of `cap` cells that the keys of a call wrap at most
// once (`turn`: the first cell's position in the turn that the first key is in)
struct AttnCache {
    const uint8_t *k, *v;             // the head's part of cell 0
    const uint8_t *ks, *vs;           // I8: its two scales (fp16)
    int64_t kstride, vstride;
    uint32_t cap, turn;
    const int32_t* tree;              // a row's key table: [0] a position, then the positions whose cells hold the keys from there on
};

// Keys [lo[r], hi[r]) of row r, the steps ta..tb of the grid. po: [NQ][128] sums of a unit's queries, `gap` floats from one query to the
// next; pm likewise their references and sums of weights.
template <bool I8, int NQ, int NR>
__device__ __forceinline__ void attn_range(const uint32_t* q, const float* steps, const AttnCache& c, const int (&lo)[NR], const int (&hi)[NR], int ta, int tb, float* __restrict__ po,
                                           float2* __restrict__ pm, int gap) {
    constexpr int G = NQ / NR;
    const int lane = threadIdx.x;
    const uint32_t low = lane < 32 ? 0xffffffffu : 0u;
    const int first = lo[0], last = hi[NR - 1] - 1;   // the rows are in order, so these are all rows' ends
    float out[NQ][2], Z[NQ], M[NQ], step[NQ];         // M and step are the same in all lanes
#pragma unroll
    for (int i = 0; i < NQ; ++i) out[i][0] = out[i][1] = Z[i] = 0.f, M[i] = kAttnLow, step[i] = ((const V20_CONST float*) steps)[i];
    const uint32_t w0 = c.tree ? (uint32_t) ((const V20_CONST int32_t*) c.tree)[0] : 0xffffffffu;
    for (int t = ta; t < tb; ++t) {
        const int key0 = t * kAttnKeys, key = key0 + lane;
        uint32_t p = (uint32_t) min(max(key, first), last);
        if ((uint32_t) key0 + kAttnKeys > w0) p = p >= w0 ? (uint32_t) c.tree[1 + (p - w0)] : p;
        p -= c.turn;
        const uint32_t cell = min(p, p - c.cap);
        const int64_t kc = (int64_t) cell * c.kstride;
        uint32_t vs = 0;
        if constexpr (I8) vs = *reinterpret_cast<const uint32_t*>(c.vs + (int64_t) cell * c.vstride);
        float s[NQ];
        {
            typename AttnDots<I8, NQ>::S x;
            if constexpr (I8) x = AttnDots<true, NQ>::run(q, c.k + kc, c.ks + kc);
            else x = AttnDots<false, NQ>::run(q, c.k + kc);
#pragma unroll
            for (int i = 0; i < NQ; ++i) s[i] = x[i] * step[i];
        }
        if (key0 < lo[NR - 1] || key0 + kAttnKeys > hi[0]) {
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const bool in = key >= lo[r] && key < hi[r];
#pragma unroll
                for (int g = 0; g < G; ++g) s[r * G + g] = in ? s[r * G + g] : -__builtin_inff();
            }
        }
        float d[NQ], best = -__builtin_inff();
#pragma unroll
        for (int i = 0; i < NQ; ++i) d[i] = s[i] - M[i], best = fmaxf(best, d[i]);
        if (__builtin_amdgcn_fcmpf(best, kAttnUp + 6.f, 2) != 0) {   // in some lane a score is above the largest so far by more than 6
            best = -__builtin_inff();
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const float top = attn_max(s[i]), ref = top - M[i] > kAttnUp + 6.f ? top - kAttnUp : M[i], f = __builtin_amdgcn_exp2f(M[i] - ref);
                out[i][0] *= f, out[i][1] *= f, Z[i] *= f;
                M[i] = ref, d[i] = s[i] - ref;
                best = fmaxf(best, d[i]);
            }
        }
        uint32_t pk[NQ];
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            const float pr = __builtin_amdgcn_exp2f(d[i]);
            Z[i] += pr;
            const uint32_t hp = d[i] > kAttnUp - kAttnCut ? (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) pr) : 0u;
            pk[i] = hp | attn_dpp<0xB1>(hp) << 16;   // an even lane has its key's weight and the next one's
        }
        const uint64_t live = __builtin_amdgcn_fcmpf(best, kAttnUp - kAttnCut, 2);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (((live >> (b * 16)) & 0xffff) == 0) continue;
            uint32_t x[16];                       // the 16 keys' values of this lane's two dims
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t* v = c.v + (int64_t) __builtin_amdgcn_readlane(cell, b * 16 + i) * c.vstride;
                x[i] = I8 ? (uint32_t) reinterpret_cast<const uint16_t*>(v)[lane] : reinterpret_cast<const uint32_t*>(v)[lane];
            }
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                h2 va, vb;                            // dims 2 lane and 2 lane + 1 of the two keys
                if constexpr (I8) {
                    const uint32_t w = (x[i] | x[i + 1] << 16) ^ 0x80808080u;
                    const uint32_t y0 = __builtin_amdgcn_readlane(vs, b * 16 + i), y1 = __builtin_amdgcn_readlane(vs, b * 16 + i + 1);
                    const uint32_t f0 = (y0 & 0xffffu) | y1 << 16, f1 = y0 >> 16 | (y1 & 0xffff0000u);   // the scales of dims 0..63 and 64..127
                    const h2 f = __builtin_bit_cast(h2, (f0 & low) | (f1 & ~low)), bias = {(_Float16) 1152.f, (_Float16) 1152.f};
                    va = (__builtin_bit_cast(h2, (w & 0x00ff00ffu) | 0x64006400u) - bias) * f;   // 0x6400: 1024, so 1024 + 128 + the value
                    vb = (__builtin_bit_cast(h2, ((w >> 8) & 0x00ff00ffu) | 0x64006400u) - bias) * f;
                } else {
                    va = __builtin_bit_cast(h2, (x[i] & 0xffffu) | x[i + 1] << 16);
                    vb = __builtin_bit_cast(h2, x[i] >> 16 | (x[i + 1] & 0xffff0000u));
                }
#pragma unroll
                for (int m = 0; m < NQ; ++m) {
                    const h2 w = __builtin_bit_cast(h2, __builtin_amdgcn_readlane(pk[m], b * 16 + i));
                    out[m][0] = __builtin_amdgcn_fdot2(w, va, out[m][0], false);
                    out[m][1] = __builtin_amdgcn_fdot2(w, vb, out[m][1], false);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        reinterpret_cast<float2*>(po + (size_t) i * gap)[lane] = make_float2(out[i][0], out[i][1]);
        const float z = attn_sum(Z[i]);
        if (lane == 0) *reinterpret_cast<float2*>(reinterpret_cast<float*>(pm) + (size_t) i * (gap / 64)) = make_float2(M[i], z);
    }
}

// A row's ranges: the steps its keys [lo, hi) touch, dealt to at most `most` waves
struct AttnSplit {
    int t0, nt, ns;
    __host__ __device__ int begin(int i) const { return t0 + (int) ((int64_t) i * nt / ns); }
};
__host__ __device__ __forceinline__ AttnSplit attn_split(int lo, int hi, int most) {
    AttnSplit s;
    s.t0 = lo / kAttnKeys;
    s.nt = (hi - 1) / kAttnKeys - s.t0 + 1;
    s.ns = s.nt < most ? s.nt : most;
    return s;
}

// A query's ranges added up: this lane's two dims of its output. part [ranges][128], ml [ranges][2]
__device__ __forceinline__ float2 attn_merge(const float* __restrict__ part, const float* __restrict__ ml, int ns) {
    const int lane = threadIdx.x;
    const V20_CONST float* m = (const V20_CONST float*) ml;
    float mx = kAttnLow, z = 0.f, a = 0.f, b = 0.f;
    for (int i = 0; i < ns; ++i) mx = fmaxf(mx, m[2 * i]);
    for (int i = 0; i < ns; ++i) {
        const float2 v = reinterpret_cast<const float2*>(part + (size_t) i * 128)[lane];
        const float w = __builtin_amdgcn_exp2f(m[2 * i] - mx);
        z += w * m[2 * i + 1], a += w * v.x, b += w * v.y;
    }
    return make_float2(a / z, b / z);
}

}  // namespace basalt::kernels::v20

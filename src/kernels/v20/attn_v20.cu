// src/kernels/v20/attn_v20.cu - a drafter's window attention on gfx906 (attn_v20.cuh): heads of 128 over an fp16 cache, the rows of a
// block seeing the same last key. A wave takes four rows of the four query heads of a key/value head.
#include "attn_v20.cuh"

#include "basalt/kernels/attn_v20.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::kernels::v20 {
namespace {

struct Seg {                          // a segment as the kernels take it
    const uint8_t *k, *v;
    int64_t stride;
    uint32_t cap;
    int pos0, T, hi, window, min_pos, causal, block;
    const int32_t* pos_dev;
    __device__ __forceinline__ void range(int row, int& lo, int& end) const {
        const int p0 = pos_dev ? *(const V20_CONST int32_t*) pos_dev : pos0;
        end = causal ? p0 + row + 1 : pos_dev ? p0 + T : hi;
        lo = max(min_pos, p0 + (block ? 0 : row) - window + 1);
    }
};

// Where a segment's queries, partial sums and the rest lie in the scratch
struct Parts {
    float *part, *ml, *steps;
    uint32_t* words;
    int most;                         // ranges a row's keys are dealt to
};

template <int NQ, int NR>
__global__ void __launch_bounds__(64) window_kernel(Seg g, AttnMap map, Parts p) {
    const int unit = blockIdx.y, kvh = map.kv_head(unit), r0 = map.row0(unit);
    int lo[NR], hi[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) g.range(min(r0 + r, g.T - 1), lo[r], hi[r]);
    const AttnSplit s = attn_split(lo[0], hi[NR - 1], p.most);
    const int i = blockIdx.x;
    if (i >= s.ns) return;
    AttnCache c;
    c.k = g.k + (int64_t) kvh * 256, c.v = g.v + (int64_t) kvh * 256, c.ks = c.vs = nullptr;
    c.kstride = c.vstride = g.stride;
    c.cap = g.cap, c.turn = (uint32_t) lo[0] / g.cap * g.cap, c.tree = nullptr;
    const size_t to = (size_t) unit * NQ * p.most + i;
    attn_range<false, NQ, NR>(p.words + (size_t) unit * (NQ * kAttnWords), p.steps + (size_t) unit * NQ, c, lo, hi, s.begin(i), s.begin(i + 1), p.part + to * 128,
                              reinterpret_cast<float2*>(p.ml + to * 2), p.most * 128);
}

__global__ void __launch_bounds__(64) window_out_kernel(Seg g, AttnMap map, Parts p, float* __restrict__ out, uint16_t* __restrict__ out16) {
    const int i = blockIdx.x, row = i / map.n_head, head = i - row * map.n_head, lane = threadIdx.x;
    const int r0 = row / map.rows * map.rows;
    int lo, hi, x;
    g.range(r0, lo, x), g.range(min(r0 + map.rows - 1, g.T - 1), x, hi);
    const size_t at = ((size_t) map.unit(row, head) * map.nq + map.slot(row, head)) * p.most;
    const float2 o = attn_merge(p.part + at * 128, p.ml + at * 2, attn_split(lo, hi, p.most).ns);
    if (out) reinterpret_cast<float2*>(out + (size_t) i * 128)[lane] = o;
    if (out16) reinterpret_cast<uint32_t*>(out16 + (size_t) i * 128)[lane] = (uint32_t) bf16_from_f32(o.x) | (uint32_t) bf16_from_f32(o.y) << 16;
}

void launch(const float* q, const Seg& g, const AttnMap& map, const Parts& p, int row0, float scale, float* out, uint16_t* out16, cudaStream_t s) {
    const unsigned queries = (unsigned) (g.T * map.n_head);
    const size_t at = (size_t) row0 * map.n_head * 128;
    const dim3 grid((unsigned) p.most, (unsigned) map.units(g.T));
    attn_pack_kernel<false><<<(queries + 1) / 2, 64, 0, s>>>(q, row0, g.T, scale, map, p.words, p.steps);
    if (map.nq == 4) window_kernel<4, 1><<<grid, 64, 0, s>>>(g, map, p);
    else if (map.nq == 8 && map.rows == 1) window_kernel<8, 1><<<grid, 64, 0, s>>>(g, map, p);
    else if (map.nq == 8) window_kernel<8, 2><<<grid, 64, 0, s>>>(g, map, p);
    else if (map.rows == 1) window_kernel<16, 1><<<grid, 64, 0, s>>>(g, map, p);
    else if (map.rows == 2) window_kernel<16, 2><<<grid, 64, 0, s>>>(g, map, p);
    else window_kernel<16, 4><<<grid, 64, 0, s>>>(g, map, p);
    window_out_kernel<<<queries, 64, 0, s>>>(g, map, p, out ? out + at : nullptr, out16 ? out16 + at : nullptr);
}

}  // namespace

bool window_attn(const float* q, int n_head, int n_kv, int head_dim, const GqaWindowSeg* segs, int n_seg, float* scratch, size_t scratch_floats, float* out, uint16_t* out16,
                 void* stream) {
    if (head_dim != 128 || n_kv < 1 || n_head % n_kv) return false;
    const int group = n_head / n_kv;
    if (group != 4 && group != 8 && group != 16) return false;
    AttnMap map[kWindowSegsMax];
    int most[kWindowSegsMax];
    for (int k = 0; k < n_seg; ++k) {
        const GqaWindowSeg& g = segs[k];
        if (g.q8.k || g.q8.k8v5 || g.cap > INT32_MAX / 2 || g.pos0 + g.T > INT32_MAX / 2 || g.hi > INT32_MAX / 2 || g.window > g.cap) return false;
        // a segment's shape from its rows and the keys it can have, whatever the other segments are
        const int64_t keys = g.pos_dev ? g.window + g.T : std::min<int64_t>(g.hi, g.window + g.T);
        const int steps = (int) ((keys + kAttnKeys - 1) / kAttnKeys) + 1;
        const int nq = attn_queries(g.T, n_head, std::min(steps, kAttnRanges / 2));
        map[k] = attn_map(n_head, n_kv, nq);
        most[k] = std::clamp(kAttnWaves / map[k].units(g.T), 1, std::min(kAttnRanges, steps));
        const size_t queries = (size_t) map[k].units(g.T) * nq;
        while (most[k] > 1 && queries * ((size_t) most[k] * 130 + 1 + kAttnWords) > scratch_floats) --most[k];
        if (queries * ((size_t) most[k] * 130 + 1 + kAttnWords) > scratch_floats) return false;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const float scale = 1.4426950408889634f / std::sqrt((float) head_dim);
    int row0 = 0;
    for (int k = 0; k < n_seg; ++k) {   // one after the other through the same scratch
        const GqaWindowSeg& w = segs[k];
        Seg g;
        g.k = reinterpret_cast<const uint8_t*>(w.k_cache), g.v = reinterpret_cast<const uint8_t*>(w.v_cache);
        g.stride = w.q8.cs ? w.q8.cs : (int64_t) n_kv * 256;
        g.cap = (uint32_t) w.cap, g.pos0 = (int) w.pos0, g.T = w.T, g.hi = (int) w.hi, g.window = (int) w.window, g.min_pos = (int) w.min_pos;
        g.causal = w.causal ? 1 : 0, g.block = w.block && !w.causal ? 1 : 0, g.pos_dev = w.pos_dev;
        const size_t queries = (size_t) map[k].units(w.T) * map[k].nq;
        Parts p;
        p.most = most[k], p.part = scratch, p.ml = p.part + queries * most[k] * 128, p.steps = p.ml + queries * most[k] * 2;
        p.words = reinterpret_cast<uint32_t*>(p.steps + queries);
        launch(q, g, map[k], p, row0, scale, out, out16, s);
        row0 += w.T;
    }
    return true;
}

}  // namespace basalt::kernels::v20

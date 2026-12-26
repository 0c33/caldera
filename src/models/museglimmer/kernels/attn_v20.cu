// src/models/museglimmer/kernels/attn_v20.cu - the decode and the prompt attention on gfx906 (kernels/v20/attn_v20.cuh): a wave takes
// one row's 16 query heads (or 8, or 4) of a key/value head and a range of the row's keys, so a row's bits do not depend on the other
// rows of its call.
#include "kernels/v20/attn_v20.cuh"

#include "attn_split.cuh"

#include "basalt/kernels/bf16_bits.hpp"

#include <algorithm>
#include <type_traits>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
namespace v20 = basalt::kernels::v20;

struct OneKv {                        // every row of the call takes the same cache
    SegKv c;
    __device__ __forceinline__ const SegKv& of(int) const { return c; }
};
struct ManyKv {
    KvSegs s;
    __device__ __forceinline__ const SegKv& of(int row) const { return s.c[bk::seg_of(s.at, row)]; }
};

constexpr int kPromptRanges = 4;      // of a prompt row's keys: a chunk has 512 waves a range, which keep every SIMD busy

struct Rows {
    const int32_t* pos;               // the rows' positions; null: p0 + row
    int p0, window;
    __device__ __forceinline__ void keys(int row, int& lo, int& hi) const {
        const int p = pos ? ((const V20_CONST int32_t*) pos)[row] : p0 + row;
        lo = window > 0 ? max(0, p - window + 1) : 0;
        hi = p + 1;
    }
};

// RG: the ranges a row's keys are dealt to at most
template <bool I8, int NQ, int RG, class Kv>
__global__ void __launch_bounds__(64) range_kernel(Kv kv, v20::AttnMap map, int n_kv, Rows rows, const int32_t* tree, const uint32_t* __restrict__ words,
                                                   const float* __restrict__ steps, float* __restrict__ part, float* __restrict__ ml) {
    const int unit = blockIdx.y, row = map.row0(unit), kvh = map.kv_head(unit), i = blockIdx.x;
    int lo[1], hi[1];
    rows.keys(row, lo[0], hi[0]);
    const v20::AttnSplit s = v20::attn_split(lo[0], hi[0], RG);
    if (i >= s.ns) return;
    const SegKv& c = kv.of(row);
    const int64_t cell = kv_cell_bytes(I8 ? KvType::I8 : KvType::F16, n_kv, 128);
    v20::AttnCache a;
    a.kstride = c.cs ? c.cs : cell, a.vstride = c.vcs ? c.vcs : cell;
    const int64_t at = (int64_t) kvh * 128 * (I8 ? 1 : 2), sc = (int64_t) n_kv * 128 + (int64_t) kvh * 4;
    a.k = static_cast<const uint8_t*>(c.k) + at, a.v = static_cast<const uint8_t*>(c.v) + at;
    a.ks = static_cast<const uint8_t*>(c.k) + sc, a.vs = static_cast<const uint8_t*>(c.v) + sc;
    a.cap = (uint32_t) c.cap, a.turn = (uint32_t) lo[0] / a.cap * a.cap;
    a.tree = tree ? tree + (size_t) row * kTreeSlots : nullptr;
    const size_t to = (size_t) unit * NQ * RG + i;   // a unit is NQ heads of a row side by side: the queries in order
    v20::attn_range<I8, NQ, 1>(words + (size_t) unit * (NQ * v20::kAttnWords), steps + (size_t) unit * NQ, a, lo, hi, s.begin(i), s.begin(i + 1), part + to * 128,
                               reinterpret_cast<float2*>(ml + to * 2), RG * 128);
}

// The ranges added up, times the gate: X bf16 or fp32
template <int RG, class X>
__global__ void __launch_bounds__(64) gated_kernel(const float* __restrict__ part, const float* __restrict__ ml, Rows rows, const float* __restrict__ gate, int64_t ld_gate,
                                                   int n_head, X* __restrict__ out) {
    const int i = blockIdx.x, row = i / n_head, head = i - row * n_head, lane = threadIdx.x;
    int lo, hi;
    rows.keys(row, lo, hi);
    const size_t at = (size_t) i * RG;
    const float2 g = reinterpret_cast<const float2*>(gate + (size_t) row * ld_gate + (size_t) head * 128)[lane];
    const float2 o = v20::attn_merge(part + at * 128, ml + at * 2, v20::attn_split(lo, hi, RG).ns);
    const float x = o.x * (1.0f / (1.0f + expf(-g.x))), y = o.y * (1.0f / (1.0f + expf(-g.y)));
    if constexpr (sizeof(X) == 2) reinterpret_cast<uint32_t*>(out + (size_t) i * 128)[lane] = (uint32_t) bk::bf16_from_f32(x) | (uint32_t) bk::bf16_from_f32(y) << 16;
    else reinterpret_cast<float2*>(out + (size_t) i * 128)[lane] = make_float2(x, y);
}

constexpr size_t scratch_floats(int ranges) { return (size_t) ranges * 130 + 1 + v20::kAttnWords; }   // a query's
static_assert(scratch_floats(v20::kAttnRanges) <= (size_t) kMaxChunks * (kHeadDim + 2), "attn_scratch_floats holds it");

struct Job {
    const float* q;
    Rows at;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    const int32_t* tree;
    float* scratch;
    int rows, most;                   // most: the ranges launched
    cudaStream_t s;
};
template <bool I8, int NQ, int RG, class X, class Kv>
void launch(const Job& j, const Kv& kv, X* out) {
    const v20::AttnMap map = v20::attn_map(j.sh.n_head, j.sh.n_kv, NQ);
    const size_t queries = (size_t) j.rows * j.sh.n_head;
    float* part = j.scratch;
    float* ml = part + queries * RG * 128;
    float* steps = ml + queries * RG * 2;
    uint32_t* words = reinterpret_cast<uint32_t*>(steps + queries);
    v20::attn_pack_kernel<I8><<<(unsigned) (queries + 1) / 2, 64, 0, j.s>>>(j.q, 0, j.rows, 1.4426950408889634f, map, words, steps);
    range_kernel<I8, NQ, RG, Kv><<<dim3((unsigned) j.most, (unsigned) map.units(j.rows)), 64, 0, j.s>>>(kv, map, j.sh.n_kv, j.at, j.tree, words, steps, part, ml);
    gated_kernel<RG, X><<<(unsigned) queries, 64, 0, j.s>>>(part, ml, j.at, j.gate, j.ld_gate, j.sh.n_head, out);
}
// keys: the most that a row reads
template <int RG, class X, class Kv>
void launch(Job j, const Kv& kv, KvType type, int64_t keys, X* out) {
    j.most = (int) std::min<int64_t>(RG, (keys + v20::kAttnKeys - 1) / v20::kAttnKeys + 1);
    const int nq = v20::attn_queries(j.rows, j.sh.n_head, j.most);
    const auto run = [&](auto i8) {
        constexpr bool I8 = decltype(i8)::value;
        if (nq == 4) launch<I8, 4, RG>(j, kv, out);
        else if (nq == 8) launch<I8, 8, RG>(j, kv, out);
        else launch<I8, 16, RG>(j, kv, out);
    };
    if (type == KvType::I8) run(std::true_type{});
    else run(std::false_type{});
}
bool takes(const LayerShape& sh, KvType type) { return sh.hd == 128 && sh.n_head == sh.n_kv * 16 && (type == KvType::I8 || type == KvType::F16); }

}  // namespace

bool attn_decode_v20(const Attn& a, int rows, void* stream) {
    if (a.stq_suh || !takes(a.sh, a.kv_type)) return false;
    const Job j{a.q, {a.pos, 0, a.sh.window}, a.gate, a.ld_gate, a.sh, a.tree, a.scratch, rows, 0, (cudaStream_t) stream};
    const int64_t keys = a.sh.window > 0 && a.max_keys > a.sh.window ? a.sh.window : a.max_keys;
    uint16_t* out = static_cast<uint16_t*>(a.act);
    if (a.kv.at.n > 0) launch<v20::kAttnRanges>(j, ManyKv{a.kv}, a.kv_type, keys, out);
    else launch<v20::kAttnRanges>(j, OneKv{a.kv.c[0]}, a.kv_type, keys, out);
    return true;
}

size_t attn_prompt_scratch_floats(int rows, int n_head) { return (size_t) rows * n_head * scratch_floats(kPromptRanges); }
bool attn_prompt_v20(const AttnPrompt& a, int rows, void* stream) {
    if (!a.scratch || !takes(a.sh, a.kv_type)) return false;
    const Job j{a.q, {nullptr, (int) a.pos0, a.sh.window}, a.gate, a.ld_gate, a.sh, nullptr, a.scratch, rows, 0, (cudaStream_t) stream};
    const int64_t end = a.pos0 + rows;
    launch<kPromptRanges>(j, OneKv{a.kv}, a.kv_type, a.sh.window > 0 && end > a.sh.window ? a.sh.window : end, a.out);
    return true;
}

}  // namespace basalt::models::museglimmer

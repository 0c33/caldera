// src/kernels/v20/nvfp4_v20.cu - NVFP4 x int8 products on gfx906 (nvfp4_v20.hpp): which matrices are in tiles, and the launches.
#include "basalt/kernels/nvfp4_v20.hpp"

#include "basalt/gpu/runtime.hpp"
#include "nvfp4_v20.cuh"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace basalt::kernels::v20 {
namespace {

struct Tiled {
    int64_t rows, K;
    bool i8;
    uint8_t* top;   // NVFP4: the prompt kernel's largest scales
};
struct Left {   // the int8 rows a SwiGLU left in a workspace, of the bf16 rows it wrote to `act`
    const void* act;
    int64_t K;
    int T;
};
std::mutex mu;
std::unordered_map<const void*, Tiled> tiles_of;
std::unordered_map<const void*, Left> left_in;
std::unordered_set<const void*> coarse;   // int8 rows whose steps are the same over 256 values

void check(const char* what) {
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("nvfp4 v20: ") + what + ": " + hipGetErrorString(e));
}
[[noreturn]] void refuse(const char* what) { throw std::invalid_argument(std::string("nvfp4 v20: ") + what); }

// The ranges of K a block's waves share out, from the shapes alone (a row's sums must not depend on the rows beside it): enough waves
// to keep the memory busy, few enough that each still has a long run.
int slices(int64_t tiles, int64_t K, bool swiglu) {
    const int most = (int) std::min<int64_t>(8, K / (2 * kUnit));
    if (swiglu) return std::min(2, most);
    for (const int p : {1, 2, 4})
        if (tiles * p >= 540) return std::min(p, most);
    return most >= 8 ? 8 : most >= 4 ? 4 : most >= 2 ? 2 : 1;
}

Fn variant(int P, bool swiglu, int lv, bool i8) {
    if (i8) return P == 4 ? pick<8, 1, 4, true>(lv) : pick<8, 1, 8, true>(lv);
    switch (P) {
        case 1: return swiglu ? pick<4, 2, 1>(lv) : pick<4, 1, 1>(lv);
        case 2: return swiglu ? pick<4, 2, 2>(lv) : pick<4, 1, 2>(lv);
        case 4: return pick<4, 1, 4>(lv);
        case 8: return pick<4, 1, 8>(lv);
    }
    refuse("no kernel for this split of K");
}

// `act8` now holds rows with a step per 64 values, or per 256
void steps_are(const void* act8, bool per256) {
    std::lock_guard<std::mutex> lock(mu);
    if (per256) coarse.insert(act8);
    else coarse.erase(act8);
}
bool steps_per256(const void* act8) {
    std::lock_guard<std::mutex> lock(mu);
    return coarse.count(act8) != 0;
}

template <int S, class X> void quantize_rows(const X* x, int64_t ld, int64_t K, int T, void* act8, void* stream) {
    if (T <= 0) return;
    uint8_t* q = static_cast<uint8_t*>(act8);
    hipLaunchKernelGGL((quant_kernel<X, S>), dim3((unsigned) (K / (64 * S)), (unsigned) T), dim3(64 * S), 0, (hipStream_t) stream, x, ld, K, q,
                       reinterpret_cast<float*>(q + act8_bytes(T, K)));
    check("quantize");
    steps_are(act8, S == 4);
}

}  // namespace

std::size_t act_bytes(int64_t T, int64_t K) { return rows_bytes((int) T, K); }

static Tiled entry(const void* w) {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = tiles_of.find(w);
    return it == tiles_of.end() ? Tiled{} : it->second;
}
int64_t tiled(const void* w) { return entry(w).rows; }

void forget(const void* w) {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = tiles_of.find(w);
    if (it == tiles_of.end()) return;
    if (it->second.top) (void) hipFree(it->second.top);
    tiles_of.erase(it);
}

void tile_nvfp4(const uint8_t* cw, int64_t rows, int64_t K) {
    if (!cw || tiled(cw)) return;
    if (rows % 128 || K % (2 * kUnit)) refuse("a matrix that does not fill whole tiles");
    uint8_t* w = const_cast<uint8_t*>(cw);
    const int64_t row_b = K / 2 + K / 16, step = std::min(rows, std::max<int64_t>(128, ((int64_t) 64 << 20) / row_b / 128 * 128));
    uint8_t* tmp = nullptr;
    if (hipMalloc(&tmp, (size_t) (step * row_b)) != hipSuccess) throw std::runtime_error("nvfp4 v20: no memory for a matrix's copy");
    for (int64_t r0 = 0; r0 < rows; r0 += step) {   // these rows' codes, then their scales
        const int64_t n = std::min(step, rows - r0);
        uint8_t *codes = w + r0 * (K / 2), *scales = w + rows * (K / 2) + r0 * (K / 16);
        (void) hipMemcpyAsync(tmp, codes, (size_t) (n * (K / 2)), hipMemcpyDeviceToDevice, nullptr);
        (void) hipMemcpyAsync(tmp + n * (K / 2), scales, (size_t) (n * (K / 16)), hipMemcpyDeviceToDevice, nullptr);
        hipLaunchKernelGGL(relayout_kernel, dim3((unsigned) (n / 64), (unsigned) std::min<int64_t>(K / kUnit, 16)), dim3(64), 0, nullptr, tmp,
                           tmp + n * (K / 2), K, codes, scales);
    }
    uint8_t* top = nullptr;
    if (hipMalloc(&top, (size_t) (rows * (K / 256))) != hipSuccess) throw std::runtime_error("nvfp4 v20: no memory for a matrix's largest scales");
    hipLaunchKernelGGL(top_scale_kernel, dim3((unsigned) (rows / 64), (unsigned) std::min<int64_t>(K / 256, 8)), dim3(64), 0, nullptr, w + rows * (K / 2), K, top);
    (void) hipDeviceSynchronize();
    (void) hipFree(tmp);
    check("tile_nvfp4");
    std::lock_guard<std::mutex> lock(mu);
    tiles_of[cw] = {rows, K, false, top};
}

void tile_bf16(const uint16_t* cw, int64_t rows, int64_t K) {
    if (!cw || tiled(cw)) return;
    if (rows % kTile || K % (2 * kUnit)) return;   // stays as it is, on window_gemm's path
    uint16_t* w = const_cast<uint16_t*>(cw);
    uint16_t* tmp = nullptr;
    if (hipMalloc(&tmp, (size_t) (rows * K * 2)) != hipSuccess) throw std::runtime_error("nvfp4 v20: no memory for a matrix's copy");
    (void) hipMemcpyAsync(tmp, w, (size_t) (rows * K * 2), hipMemcpyDeviceToDevice, nullptr);
    uint8_t* q = reinterpret_cast<uint8_t*>(w);
    hipLaunchKernelGGL(relayout_i8_kernel, dim3((unsigned) rows, (unsigned) (K / 256)), dim3(256), 0, nullptr, tmp, K, q, reinterpret_cast<float*>(q + rows * K));
    (void) hipDeviceSynchronize();
    (void) hipFree(tmp);
    check("tile_bf16");
    std::lock_guard<std::mutex> lock(mu);
    tiles_of[cw] = {rows, K, true, nullptr};
}

void quantize(const uint16_t* x, int64_t ld_x, int64_t K, int T, void* act8, void* stream) { quantize_rows<1>(x, ld_x, K, T, act8, stream); }
void quantize(const float* x, int64_t ld_x, int64_t K, int T, void* act8, void* stream) { quantize_rows<1>(x, ld_x, K, T, act8, stream); }

void gemm(const wgemm::Call& c, const void* act8, int T, void* h8, void* stream) {
    if (T <= 0) return;
    const bool swiglu = c.epi == wgemm::Epilogue::SwiGLU;
    if (c.n < 1 || c.n > wgemm::kMaxMatrices || (swiglu && (c.n != 2 || c.m[1].rows != c.m[0].rows))) refuse("matrices");
    const bool i8 = c.fmt == wgemm::Format::Bf16;
    if (i8 && (swiglu || c.K < 1024)) refuse("a SwiGLU pair of int8 matrices, or a narrow one");
    Args a{};
    int t0 = 0;
    for (int i = 0; i < c.n; ++i) {
        const wgemm::Matrix& m = c.m[i];
        const Tiled all = entry(m.w);
        if (all.rows < m.rows || all.K != c.K || m.rows % kTile || all.i8 != i8) refuse("a matrix that is not in tiles");
        a.w[i] = m.w;
        a.sp[i] = m.w + all.rows * (i8 ? c.K : c.K / 2);
        a.scale[i] = m.scale;
        a.y[i] = m.y;
        a.y16[i] = m.y16;
        a.ld_y[i] = m.ld_y;
        a.tile0[i] = t0;
        if (!swiglu || i == 0) t0 += (int) (m.rows / kTile);
    }
    for (int i = swiglu ? 1 : c.n; i < 4; ++i) a.tile0[i] = t0;
    a.n = swiglu ? 1 : c.n;
    a.T = T;
    a.epi = (int) (swiglu ? Epi::SwiGLU : c.epi == wgemm::Epilogue::Add ? Epi::Add : c.epi == wgemm::Epilogue::AddBf16 ? Epi::AddBf16 : Epi::Store);
    a.K = c.K;
    a.aq = static_cast<const uint8_t*>(act8);
    a.as = reinterpret_cast<const float*>(a.aq + act8_bytes(T, c.K));
    a.rows = c.m[0].rows;
    a.h16 = static_cast<uint16_t*>(c.act_out);
    a.hq = static_cast<uint8_t*>(h8);
    if (h8) a.hs = reinterpret_cast<float*>(a.hq + act8_bytes(T, a.rows));
    const int P = i8 ? (c.K >= 2048 ? 8 : 4) : slices(t0, c.K, swiglu), groups = (T + kTok - 1) / kTok;
    hipLaunchKernelGGL((variant(P, swiglu, T <= kTok ? T : T % kTok == 0 ? kTok : 0, i8)), dim3((unsigned) groups, (unsigned) t0),
                       dim3((unsigned) (kTile * P * (swiglu ? 2 : 1))), 0, (hipStream_t) stream, a);
    check("gemm");
}

std::size_t workspace_floats(const wgemm::Call& c) {
    return (act_bytes(wgemm::kRows, c.K) + (c.epi == wgemm::Epilogue::SwiGLU ? act_bytes(wgemm::kRows, c.m[0].rows) : 0) + 3) / 4;
}

void gemm(const wgemm::Call& c, const void* act, int T, const wgemm::Workspace& ws, void* stream) {
    if (T <= 0) return;
    const bool out8 = c.epi == wgemm::Epilogue::SwiGLU && c.act_out;
    const size_t need = act_bytes(T, c.K), more = out8 ? act_bytes(T, c.m[0].rows) : 0;
    uint8_t* const at = reinterpret_cast<uint8_t*>(ws.partial);
    // the int8 rows that the SwiGLU before left sit behind its own activations
    uint8_t* act8 = at;
    bool have = false;
    {
        std::lock_guard<std::mutex> lock(mu);
        const auto it = left_in.find(at);
        if (it != left_in.end()) {
            have = it->second.act == act && it->second.K == c.K && it->second.T == T && !out8;
            left_in.erase(it);
        }
    }
    const size_t end = ws.partial_floats * 4 / 64 * 64;
    if (have) act8 = at + end - need;
    else {
        if (need + more > end) refuse("workspace too small");
        quantize_rows<1>(static_cast<const uint16_t*>(act), c.K, c.K, T, act8, stream);
    }
    gemm(c, act8, T, out8 ? at + end - more : nullptr, stream);
    if (out8) {
        std::lock_guard<std::mutex> lock(mu);
        left_in[at] = {c.act_out, c.m[0].rows, T};
    }
}

}  // namespace basalt::kernels::v20

namespace basalt::prefill::int8_dense {

namespace v20 = basalt::kernels::v20;
namespace wg = basalt::kernels::wgemm;

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float*, void* stream) {
    v20::quantize_rows<4>(x, ld, cols, (int) rows, act, stream);
}
void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float*, float* xn, void* stream) {
    if (rows <= 0) return;
    if (xn) throw std::invalid_argument("nvfp4 v20: the normed rows are not kept");
    uint8_t* q = static_cast<uint8_t*>(act);
    hipLaunchKernelGGL(v20::norm_quant_kernel, dim3((unsigned) rows), dim3(256), 0, (hipStream_t) stream, x, w, eps, cols, q,
                       reinterpret_cast<float*>(q + v20::act8_bytes((int) rows, cols)));
    v20::check("rms_norm_quantize");
    v20::steps_are(act, true);
}
void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float*, void* act, float* gs, void* stream) {
    rms_norm_quantize(x, w, eps, rows, cols, act, gs, nullptr, stream);
}
// The prompt kernel's launch: c's one product, or its SwiGLU
static void chunk(const wg::Call& c, const void* act8, int T, void* h8, void* stream) {
    if (T <= 0) return;
    const bool swiglu = c.epi == wg::Epilogue::SwiGLU;
    v20::Args a{};
    for (int i = 0; i < c.n; ++i) {
        const v20::Tiled all = v20::entry(c.m[i].w);
        if (all.rows < c.m[i].rows || all.K != c.K || c.m[i].rows % v20::kTile || !all.top) v20::refuse("a prompt product of a matrix that is not in tiles");
        a.w[i] = c.m[i].w, a.sp[i] = c.m[i].w + all.rows * (c.K / 2), a.top[i] = all.top;
        a.scale[i] = c.m[i].scale, a.y[i] = c.m[i].y, a.ld_y[i] = c.m[i].ld_y;
    }
    a.T = T, a.K = c.K, a.rows = c.m[0].rows;
    a.epi = (int) (c.epi == wg::Epilogue::Add ? v20::Epi::Add : v20::Epi::Store);
    a.aq = static_cast<const uint8_t*>(act8);
    a.as = reinterpret_cast<const float*>(a.aq + v20::act8_bytes(T, c.K));
    a.hq = static_cast<uint8_t*>(h8);
    if (h8) a.hs = reinterpret_cast<float*>(a.hq + v20::act8_bytes(T, a.rows));
    const bool per256 = v20::steps_per256(act8);
    int lg = 0;   // tokens a wave: 1 << lg
    while (lg < 4 && T > 16 << lg) ++lg;
    const dim3 grid((unsigned) ((T + (16 << lg) - 1) / (16 << lg)), (unsigned) (a.rows / v20::kTile));
    const v20::Fn f = swiglu ? (per256 ? v20::prompt_pick<2, 1>(lg) : v20::prompt_pick<2, 4>(lg)) : (per256 ? v20::prompt_pick<1, 1>(lg) : v20::prompt_pick<1, 4>(lg));
    hipLaunchKernelGGL(f, grid, dim3(1024), 0, (hipStream_t) stream, a);
    v20::check("a prompt product");
    if (h8) v20::steps_are(h8, false);
}

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float*, int64_t tokens, float* dst, int64_t ld,
             bool add, void* stream) {
    wg::Call c;
    c.fmt = wg::Format::Nvfp4, c.K = K, c.epi = add ? wg::Epilogue::Add : wg::Epilogue::Store;
    c.m[0] = {static_cast<const uint8_t*>(w), rows, w_scale, dst, ld};
    chunk(c, act, (int) tokens, nullptr, stream);
}
void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K, const void* act,
                            const float*, int64_t tokens, const float*, void* out, float*, void* stream) {
    wg::Call c;
    c.fmt = wg::Format::Nvfp4, c.K = K, c.n = 2, c.epi = wg::Epilogue::SwiGLU;
    c.m[0] = {static_cast<const uint8_t*>(w_gate), rows, s_gate, nullptr, rows};
    c.m[1] = {static_cast<const uint8_t*>(w_up), rows, s_up, nullptr, rows};
    chunk(c, act, (int) tokens, out, stream);
}

}  // namespace basalt::prefill::int8_dense

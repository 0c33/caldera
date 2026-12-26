// tests/models/museglimmer/attn_v20_test.cpp - the attention written for gfx906 against a reference in double over what the caches
// hold: the model's (32 query heads over 2 key/value heads of 128, int8 and fp16 caches, global and sliding-window layers, a ring that
// wraps, a tree's key tables; decode windows and prompt chunks) and a drafter's (8 key/value heads, fp16, every row up to the block's
// last key). A row's bits must be the same alone and in any window or chunk. --bench [text]: times instead, of the cases whose name
// has the text, a prompt chunk's next to the generic kernel's. Exits 77 without a GPU.
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;

namespace {

int g_failures = 0;
std::string g_only;   // --bench <text>: the cases whose name has it
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { ck(cudaMalloc(&p, n * sizeof(T))); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    std::vector<T> host() const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
float bf16(uint16_t b) {
    const uint32_t w = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}
template <class F> void over_threads(int n, F f) {
    std::vector<std::thread> t;
    const int k = std::min(n, 14);
    for (int i = 0; i < k; ++i) t.emplace_back([&, i] { for (int j = i; j < n; j += k) f(j); });
    for (auto& x : t) x.join();
}

// Keys that a query meets like a model's: a direction of their own plus noise, so that a few scores stand out
struct Values {
    std::vector<float> k, v;          // [cells][n_kv][128], as the cache holds them
    std::vector<uint8_t> kc, vc;      // the cache
    int64_t stride;
};
Values fill(int64_t cells, int n_kv, mg::KvType type, int64_t stride, unsigned seed) {
    Values c;
    const size_t n = (size_t) cells * n_kv * 128;
    c.k.resize(n), c.v.resize(n), c.stride = stride;
    c.kc.assign((size_t) (cells * stride), 0), c.vc = c.kc;
    over_threads(14, [&](int t) {
        std::mt19937 rng(seed * 77 + t);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int64_t cell = t; cell < cells; cell += 14)
            for (int w = 0; w < 2; ++w)
                for (int h = 0; h < n_kv; ++h) {
                    float* x = &(w ? c.v : c.k)[(size_t) (cell * n_kv + h) * 128];
                    uint8_t* to = (w ? c.vc : c.kc).data() + cell * stride;
                    float mx[2] = {0.f, 0.f};
                    for (int i = 0; i < 128; ++i) x[i] = nd(rng) * (w ? 1.f : .09f) * (i == 7 ? 4.f : 1.f), mx[i / 64] = std::max(mx[i / 64], std::fabs(x[i]));
                    for (int i = 0; i < 128; ++i) {
                        if (type == mg::KvType::F16) {
                            const __half s = __float2half_rn(x[i]);
                            std::memcpy(to + (h * 128 + i) * 2, &s, 2);
                            x[i] = __half2float(s);
                        } else {
                            const __half s = __float2half_rn(mx[i / 64] / 127.f);
                            std::memcpy(to + n_kv * 128 + h * 4 + i / 64 * 2, &s, 2);
                            const int code = std::clamp((int) std::lrint(x[i] / __half2float(s)), -127, 127);
                            to[h * 128 + i] = (uint8_t) (int8_t) code;
                            x[i] = (float) code * __half2float(s);
                        }
                    }
                }
    });
    return c;
}
std::vector<float> queries(int rows, int n_head, float size, unsigned seed) {
    std::vector<float> q((size_t) rows * n_head * 128);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = nd(rng) * size * (i % 128 == 31 ? 5.f : 1.f);
    return q;
}

struct Err {
    double rel, max;
};
// out[row][head][128] against the reference; cell(row, key) is the cell of a row's key, factor(row, head, i) what the output is times
template <class Cell, class Lo, class Hi, class Factor>
Err against(const std::vector<float>& out, const std::vector<float>& q, const Values& c, int rows, int n_head, int n_kv, double scale, Cell cell, Lo lo, Hi hi, Factor factor) {
    std::vector<double> es((size_t) rows * n_head), rs(es.size()), mx(es.size());
    over_threads(rows * n_head, [&](int at) {
        const int r = at / n_head, h = at % n_head, kh = h / (n_head / n_kv);
        const float* qr = &q[(size_t) at * 128];
        const int64_t a = lo(r), b = hi(r);
        std::vector<double> s((size_t) (b - a));
        double m = -1e300, l = 0;
        for (int64_t j = a; j < b; ++j) {
            const float* k = &c.k[(size_t) (cell(r, j) * n_kv + kh) * 128];
            double d = 0;
            for (int i = 0; i < 128; ++i) d += (double) qr[i] * k[i];
            m = std::max(m, s[(size_t) (j - a)] = d * scale);
        }
        for (double& x : s) l += x = std::exp(x - m);
        std::vector<double> o(128, 0.0);
        for (int64_t j = a; j < b; ++j) {
            const float* v = &c.v[(size_t) (cell(r, j) * n_kv + kh) * 128];
            for (int i = 0; i < 128; ++i) o[(size_t) i] += s[(size_t) (j - a)] * v[i];
        }
        for (int i = 0; i < 128; ++i) {
            const double want = o[(size_t) i] / l * factor(r, h, i), e = std::fabs(want - out[(size_t) at * 128 + i]);
            es[(size_t) at] += e * e, rs[(size_t) at] += want * want, mx[(size_t) at] = std::max(mx[(size_t) at], e);
        }
    });
    double e = 0, r = 0, m = 0;
    for (size_t i = 0; i < es.size(); ++i) e += es[i], r += rs[i], m = std::max(m, mx[i]);
    return {std::sqrt(e / r), m};
}

template <class F> double micros(F f, int reps) {   // a call's time once a run of them is under way
    f();
    ck(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    ck(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// The model's attention: `rows` rows from position pos0
void model(const char* name, mg::KvType type, int window, int64_t cap, int64_t pos0, int rows, float size, bool tree, bool bench, int64_t apart = 0) {
    if (std::string(name).find(g_only) == std::string::npos) return;
    constexpr int H = 32, KV = 2;
    const int64_t stride = apart ? apart : mg::kv_cell_bytes(type, KV, 128);
    const Values c = fill(cap, KV, type, stride, (unsigned) (window + rows));
    const std::vector<float> q = queries(rows, H, size, 5), gate = queries(rows, H, 1.f, 9);
    std::vector<int32_t> pos((size_t) rows), table((size_t) rows * mg::kTreeSlots, 0);
    // a tree of the rows: 0 - 1 - 2 ..., where every third row starts over from row 0
    std::vector<int> parent((size_t) rows, -1), depth((size_t) rows, 0);
    for (int r = 1; r < rows; ++r) parent[(size_t) r] = tree && r % 3 == 0 ? 0 : r - 1, depth[(size_t) r] = depth[(size_t) parent[(size_t) r]] + 1;
    for (int r = 0; r < rows; ++r) {
        pos[(size_t) r] = (int32_t) (pos0 + depth[(size_t) r]);
        int32_t* t = &table[(size_t) r * mg::kTreeSlots];
        t[0] = (int32_t) pos0;
        for (int a = r; a >= 0; a = parent[(size_t) a]) t[1 + depth[(size_t) a]] = (int32_t) (pos0 + a);
    }
    Dev<uint8_t> k(c.kc), v(c.vc);
    Dev<float> dq(q), dg(gate), scratch(mg::attn_scratch_floats(rows, H, 128));
    Dev<int32_t> dp(pos), dt(table);
    Dev<uint16_t> act((size_t) rows * H * 128);
    mg::Attn a;
    a.q = dq.p, a.pos = dp.p, a.gate = dg.p, a.ld_gate = H * 128;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.hd = 128, a.sh.rot = 0, a.sh.window = window;
    a.kv_type = type, a.kv.c[0].k = k.p, a.kv.c[0].v = v.p, a.kv.c[0].cap = cap, a.kv.c[0].cs = a.kv.c[0].vcs = stride;
    a.max_keys = window > 0 ? window : pos0 + rows, a.scratch = scratch.p, a.act = act.p, a.tree = tree ? dt.p : nullptr;
    if (bench) {
        std::printf("%-44s %7.1f us\n", name, micros([&] { mg::attn_decode(a, rows, nullptr); }, 1500));
        return;
    }
    mg::attn_decode(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<uint16_t> bits = act.host();
    std::vector<float> out(bits.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = bf16(bits[i]);
    const Err e = against(
        out, q, c, rows, H, KV, 1.0, [&](int r, int64_t key) { return (key >= pos0 ? (int64_t) table[(size_t) r * mg::kTreeSlots + 1 + (size_t) (key - pos0)] : key) % cap; },
        [&](int r) { return window ? std::max<int64_t>(0, pos[(size_t) r] - window + 1) : 0; }, [&](int r) { return (int64_t) pos[(size_t) r] + 1; },
        [&](int r, int h, int i) { return 1.0 / (1.0 + std::exp(-(double) gate[((size_t) r * H + h) * 128 + i])); });
    std::printf("%s: relative rms %.3g, largest %.3g\n", name, e.rel, e.max);
    check(e.rel < 2.5e-3 && e.max < 2e-2, name);   // a bf16 output alone is about 1.6e-3 rms off, and up to 2^-9
    // each row alone
    bool same = true;
    for (int r = 0; r < rows; ++r) {
        mg::Attn one = a;
        one.q = dq.p + (size_t) r * H * 128, one.gate = dg.p + (size_t) r * H * 128, one.pos = dp.p + r, one.tree = tree ? dt.p + (size_t) r * mg::kTreeSlots : nullptr;
        mg::attn_decode(one, 1, nullptr);
        ck(cudaDeviceSynchronize());
        const std::vector<uint16_t> b = act.host();
        same &= std::equal(b.begin(), b.begin() + H * 128, bits.begin() + (long) r * H * 128);
    }
    check(same, std::string(name) + ": a row's bits alone");
}

// A prompt chunk of `rows` rows from position pos0
void chunk(const char* name, mg::KvType type, int window, int64_t cap, int64_t pos0, int rows, float size, bool bench) {
    if (std::string(name).find(g_only) == std::string::npos) return;
    constexpr int H = 32, KV = 2;
    const int64_t stride = mg::kv_cell_bytes(type, KV, 128);
    const Values c = fill(cap, KV, type, stride, (unsigned) (window + rows));
    const std::vector<float> q = queries(rows, H, size, 5), gate = queries(rows, H, 1.f, 9);
    Dev<uint8_t> k(c.kc), v(c.vc);
    Dev<float> dq(q), dg(gate), scratch(mg::attn_prompt_scratch_floats(rows, H)), out((size_t) rows * H * 128);
    mg::AttnPrompt a;
    a.q = dq.p, a.pos0 = pos0, a.gate = dg.p, a.ld_gate = H * 128, a.out = out.p, a.scratch = scratch.p;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.hd = 128, a.sh.rot = 0, a.sh.window = window;
    a.kv_type = type, a.kv.k = k.p, a.kv.v = v.p, a.kv.cap = cap, a.kv.cs = a.kv.vcs = stride;
    if (bench) {
        const double own = micros([&] { mg::attn_prompt(a, rows, nullptr); }, 40);
        a.scratch = nullptr;
        std::printf("%-44s %7.1f us, generic %7.1f us\n", name, own, micros([&] { mg::attn_prompt(a, rows, nullptr); }, 40));
        return;
    }
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<float> got = out.host();
    const Err e = against(
        got, q, c, rows, H, KV, 1.0, [&](int, int64_t key) { return key % cap; }, [&](int r) { return window ? std::max<int64_t>(0, pos0 + r - window + 1) : 0; },
        [&](int r) { return pos0 + r + 1; }, [&](int r, int h, int i) { return 1.0 / (1.0 + std::exp(-(double) gate[((size_t) r * H + h) * 128 + i])); });
    std::printf("%s: relative rms %.3g, largest %.3g\n", name, e.rel, e.max);
    check(e.rel < 1e-3 && e.max < 1e-2, name);
    // the same rows read in pieces
    bool same = true;
    for (const int n : {1, 5, 14, 15, 16, 29, 30, 64, 100}) {
        const int r = (n * 37) % rows, m = std::min(n, rows - r);
        mg::AttnPrompt part = a;
        part.q = dq.p + (size_t) r * H * 128, part.gate = dg.p + (size_t) r * H * 128, part.pos0 = pos0 + r;
        ck(cudaMemset(out.p, 0xff, out.n * 4));
        mg::attn_prompt(part, m, nullptr);
        ck(cudaDeviceSynchronize());
        const std::vector<float> b = out.host();
        same &= std::memcmp(b.data(), got.data() + (size_t) r * H * 128, (size_t) m * H * 128 * 4) == 0;
        for (size_t i = (size_t) m * H * 128; i < b.size(); ++i) same &= std::isnan(b[i]);
    }
    check(same, std::string(name) + ": the bits of rows read in pieces, nothing written past them");
}

// A drafter's block of T rows from pos0, `segs` conversations of the same length (their rows in turn)
void drafter(const char* name, int window, int64_t cap, int64_t pos0, int T, int segs, float size, bool bench) {
    if (std::string(name).find(g_only) == std::string::npos) return;
    constexpr int H = 32, KV = 8;
    const Values c = fill(cap, KV, mg::KvType::F16, KV * 256, 3);
    const int rows = T * segs;
    const std::vector<float> q = queries(rows, H, size, 5);
    Dev<uint8_t> k(c.kc), v(c.vc);
    Dev<float> dq(q), scratch(bk::gqa_decode_scratch_floats(cap, rows, H, 128)), out((size_t) rows * H * 128);
    std::vector<bk::GqaWindowSeg> g((size_t) segs);
    for (bk::GqaWindowSeg& s : g) s.k_cache = (const uint16_t*) k.p, s.v_cache = (const uint16_t*) v.p, s.pos0 = pos0, s.T = T, s.hi = pos0 + T, s.window = window, s.cap = cap;
    const auto run = [&](bool wide) { bk::gqa_window_attn_segs(dq.p, H, KV, 128, g.data(), segs, scratch.p, cap, out.p, nullptr, wide); };
    if (bench) {
        std::printf("%-44s %7.1f us\n", name, micros([&] { run(true); }, 1500));
        return;
    }
    run(true);
    ck(cudaDeviceSynchronize());
    const auto err = [&] {
        return against(out.host(), q, c, rows, H, KV, 1.0 / std::sqrt(128.0), [&](int, int64_t key) { return key % cap; }, [&](int r) { return std::max<int64_t>(0, pos0 + r % T - window + 1); },
                       [&](int) { return pos0 + T; }, [](int, int, int) { return 1.0; });
    };
    const Err e = err();
    std::printf("%s: relative rms %.3g, largest %.3g\n", name, e.rel, e.max);
    check(e.rel < 1e-3 && e.max < 1e-2, name);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (argc > 2) g_only = argv[2];
    using T = mg::KvType;
    // queries of size 1: scores with a standard deviation of about 1.2; 3: sharp ones, where few keys hold most of the weight
    if (bench) {
        for (const int rows : {1, 3, 5, 8, 16}) {
            const std::string r = std::to_string(rows) + (rows > 1 ? " rows" : " row");
            for (const int64_t p : {200, 1200, 4200}) model(("int8, global, " + r + " at " + std::to_string(p)).c_str(), T::I8, 0, p + 32, p, rows, 3.f, false, true, 6912);
            model(("int8, window 2048, " + r).c_str(), T::I8, 2048, 4128, 5000, rows, 3.f, false, true, 6912);
        }
        for (const int rows : {5, 32, 128, 256}) {
            const std::string r = "prompt, int8, " + std::to_string(rows) + " rows, ";
            for (const int64_t p : {0, 1024, 6912}) chunk((r + "global at " + std::to_string(p)).c_str(), T::I8, 0, p + 288, p, rows, 3.f, true);
            chunk((r + "window 2048").c_str(), T::I8, 2048, 3072, 5120, rows, 3.f, true);
        }
        for (const int t : {5, 8, 16}) {
            drafter(("drafter, " + std::to_string(t) + " rows at 200").c_str(), 2048, 2112, 200, t, 1, 20.f, true);
            drafter(("drafter, " + std::to_string(t) + " rows at 5000").c_str(), 2048, 2112, 5000, t, 1, 20.f, true);
        }
        return 0;
    }
    model("int8, global, 5 rows at 0", T::I8, 0, 64, 0, 5, 1.f, false, false);
    model("int8, global, 7 rows at 60", T::I8, 0, 128, 60, 7, 3.f, false, false);
    model("int8, global, 5 rows at 4200", T::I8, 0, 4300, 4200, 5, 1.f, false, false);
    model("int8, global, 3 rows at 4200, sharp", T::I8, 0, 4300, 4200, 3, 6.f, false, false);
    model("int8, global, 9 rows of a tree at 1000", T::I8, 0, 1100, 1000, 9, 2.f, true, false);
    model("int8, window 2048, 5 rows at 5000", T::I8, 2048, 4128, 5000, 5, 2.f, false, false, 6912);
    model("int8, window 2048, 6 rows where the ring wraps", T::I8, 2048, 2112, 4221, 6, 2.f, false, false);
    model("int8, window 2048, 8 rows of a tree, wrapping", T::I8, 2048, 2176, 4348, 8, 2.f, true, false);
    model("fp16, global, 4 rows at 700", T::F16, 0, 800, 700, 4, 2.f, false, false);
    model("fp16, window 2048, 5 rows at 5000", T::F16, 2048, 4128, 5000, 5, 2.f, false, false);
    chunk("prompt, int8, global, 256 rows at 0", T::I8, 0, 288, 0, 256, 2.f, false);
    chunk("prompt, int8, global, 150 rows at 3000", T::I8, 0, 3168, 3000, 150, 1.f, false);
    chunk("prompt, int8, window 2048, 256 rows at 1920", T::I8, 2048, 3072, 1920, 256, 2.f, false);
    chunk("prompt, int8, window 2048, 256 rows where the ring wraps", T::I8, 2048, 3072, 6100, 256, 4.f, false);
    chunk("prompt, fp16, window 2048, 70 rows at 5120", T::F16, 2048, 3072, 5120, 70, 2.f, false);
    drafter("drafter, 16 rows at 0", 2048, 2112, 0, 16, 1, 10.f, false);
    drafter("drafter, 5 rows at 300", 2048, 2112, 300, 5, 1, 30.f, false);
    drafter("drafter, 16 rows at 5000", 2048, 2112, 5000, 16, 1, 10.f, false);
    drafter("drafter, 16 rows where the ring wraps", 2048, 2112, 4215, 16, 1, 20.f, false);
    drafter("drafter, 7 rows of 3 conversations", 2048, 2112, 2500, 7, 3, 20.f, false);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}

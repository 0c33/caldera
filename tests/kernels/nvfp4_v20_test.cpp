// tests/kernels/nvfp4_v20_test.cpp - the NVFP4 products of Vega 20 (nvfp4_v20.hpp) against double-precision sums on the host.
//   nvfp4_v20_test            the checks: a decode window's products and a prompt chunk's, every epilogue, the int8 rows, a row's bits
//                             whatever the number of rows, nothing written past them
//   nvfp4_v20_test --bench    times over the shapes of a 30B dense model's layer
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/nvfp4_v20.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace v20 = basalt::kernels::v20;
namespace wg = basalt::kernels::wgemm;
namespace i8d = basalt::prefill::int8_dense;
namespace pl = basalt::kernels::nvfp4p;

static void ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::printf("%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}
#define OK(x) ok((x), #x)
static std::mt19937 rng(7);
static int fails = 0;
static void say(const char* what, double e, double most) {
    std::printf("  %-60s %.3g%s\n", what, e, e <= most ? "" : "   FAIL");
    fails += !(e <= most);
}
static float e2m1(unsigned n) {
    static const float m[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return n & 8 ? -m[n & 7] : m[n & 7];
}
static float ue4m3(unsigned b) { return b >> 3 ? std::ldexp(1.f + (float) (b & 7) / 8.f, (int) (b >> 3) - 7) : std::ldexp((float) (b & 7) / 8.f, -6); }
static float bf16(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
template <class T> static T* dev(size_t n) { T* p = nullptr; OK(hipMalloc(&p, n * sizeof(T))); return p; }
template <class T> static T* up(const std::vector<T>& h) { T* p = dev<T>(h.size()); OK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    OK(hipDeviceSynchronize());
    OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

struct Matrix {
    int64_t rows, K;
    std::vector<uint8_t> h;   // the planes
    uint8_t* d;
    float* scale;
    double scale_at(int64_t r, int64_t k) const { return ue4m3(h[pl::scale_offset(rows, K) + (size_t) pl::scale_index(r, k / 16, K)]); }
    double code(int64_t r, int64_t k) const {
        const uint8_t c = h[(size_t) (r * (K / 2) + k / 2)];
        return (double) e2m1(k & 1 ? c >> 4 : c & 15);
    }
    double at(int64_t r, int64_t k) const { return code(r, k) * scale_at(r, k); }
    double at32(int64_t r, int64_t k) const { return code(r, k) * std::floor(scale_at(r, k) * 32 + .5) / 32; }   // as a window's kernel rounds the scale
    void release() { v20::forget(d); OK(hipFree(d)); OK(hipFree(scale)); }
};
constexpr float kScale = 0.03f;
// `wide`: scales over UE4M3's whole range and a few zeros, else a trained matrix's few octaves
static Matrix matrix(int64_t rows, int64_t K, bool wide) {
    Matrix m{rows, K, std::vector<uint8_t>(pl::bytes(rows, K)), nullptr, nullptr};
    const size_t so = pl::scale_offset(rows, K);
    for (size_t i = 0; i < so; ++i) m.h[i] = (uint8_t) rng();
    for (size_t i = so; i < m.h.size(); ++i) m.h[i] = (uint8_t) (wide ? rng() % 0x7f : 80 + rng() % 47);
    if (wide) for (int i = 0; i < 50; ++i) m.h[so + rng() % (m.h.size() - so)] = 0;
    m.d = up(m.h);
    m.scale = up(std::vector<float>{kScale});
    v20::tile_nvfp4(m.d, rows, K);
    return m;
}
static std::vector<float> rows_of(int T, int64_t K) {   // rows of very different sizes with a few large values
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) (T * K));
    for (int t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) x[(size_t) (t * K + k)] = bf16(to_bf16(std::ldexp(nd(rng), (3 * t) % 20 - 10) * (k % 97 == 5 ? 8.f : 1.f)));
    return x;
}
// the values the int8 rows stand for
static std::vector<double> int8_rows(const void* act8, int T, int64_t K) {
    const size_t all = v20::act_bytes(T, K);
    const auto h = down(static_cast<const uint8_t*>(act8), all);
    const size_t words = (size_t) ((T + 15) / 16 * 2 * (K / 128)) * 1024;
    const float* st = reinterpret_cast<const float*>(h.data() + words);
    std::vector<double> x((size_t) (T * K));
    for (int t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) {
            const size_t u = (size_t) ((t / 8) * (K / 128) + k / 128);
            const int64_t b = k % 128 / 64, l = k % 64;
            x[(size_t) (t * K + k)] = (double) (int8_t) h[u * 1024 + (size_t) ((b * 8 + l / 8) * 64 + (t % 8) * 8 + (l & 1) * 4 + (l / 2 & 3))] * st[u * 16 + (size_t) (b * 8 + t % 8)] * 64.;
        }
    return x;
}
static double rms_error(const std::vector<double>& a, const std::vector<float>& x, int T, int64_t K) {
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        double n = 0, d = 0;
        for (int64_t k = 0; k < K; ++k) { const double v = x[(size_t) (t * K + k)], e = a[(size_t) (t * K + k)] - v; n += e * e, d += v * v; }
        worst = std::max(worst, std::sqrt(n / d));
    }
    return worst;
}
// a row's rms error over what rounding to 127 steps of every `block` values' largest one gives (step / sqrt(12))
static double over_noise(const std::vector<double>& a, const std::vector<float>& x, int T, int64_t K, int block) {
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        double n = 0, d = 0;
        for (int64_t b = 0; b < K; b += block) {
            double mx = 0;
            for (int64_t k = b; k < b + block; ++k) { const double v = x[(size_t) (t * K + k)], e = a[(size_t) (t * K + k)] - v; n += e * e, mx = std::max(mx, std::fabs(v)); }
            d += block * mx * mx / (127. * 127 * 12);
        }
        worst = std::max(worst, std::sqrt(n / d));
    }
    return worst;
}
static void say_rows(const char* what, const std::vector<double>& a, const std::vector<float>& x, int T, int64_t K, int block) {
    char s[160];
    std::snprintf(s, sizeof s, "%s: %.2f%% rms, over the steps' noise", what, 100 * rms_error(a, x, T, K));
    say(s, over_noise(a, x, T, K, block), 1.25);
}
// the largest |y - W a| over Σ|w a| of sampled rows; `rounded`: with the scales rounded to 1/32
static double product_error(const Matrix& m, const std::vector<double>& a, const float* y, int T, int salt, bool rounded = false) {
    double worst = 0;
    const int64_t step = std::max<int64_t>(1, m.rows / 61), ts = std::max(1, T / 23);
    for (int t = 0; t < T; t += (int) ts)
        for (int64_t r = (t * 7 + salt) % step; r < m.rows; r += step) {
            double s = 0, n = 0;
            for (int64_t k = 0; k < m.K; ++k) { const double p = (rounded ? m.at32(r, k) : m.at(r, k)) * a[(size_t) (t * m.K + k)]; s += p, n += std::fabs(p); }
            worst = std::max(worst, std::fabs(y[(size_t) t * m.rows + r] - s * kScale) / (n * kScale));
        }
    return worst;
}
static double top_of(const Matrix& m, int64_t r, int64_t k) {   // the largest scale of k's 256 values, which one int8 step is 6 / 127 of
    double top = std::ldexp(1., -9);
    for (int64_t j = k / 256 * 256; j < k / 256 * 256 + 256; j += 16) top = std::max(top, m.scale_at(r, j));
    return top;
}
// a chunk's products: the largest error over the noise of int8 weights, sqrt(sum of (step a)^2 / 12)
static double int8_error(const Matrix& m, const std::vector<double>& a, const float* y, int T, int salt) {
    double worst = 0;
    const int64_t step = std::max<int64_t>(1, m.rows / 61), ts = std::max(1, T / 23);
    for (int t = 0; t < T; t += (int) ts)
        for (int64_t r = (t * 7 + salt) % step; r < m.rows; r += step) {
            double s = 0, n = 0;
            for (int64_t b = 0; b < m.K; b += 256) {
                const double st = top_of(m, r, b) * 6 / 127;
                for (int64_t k = b; k < b + 256; ++k) { const double v = a[(size_t) (t * m.K + k)]; s += m.at(r, k) * v, n += st * st * v * v / 12; }
            }
            worst = std::max(worst, std::fabs(y[(size_t) t * m.rows + r] / kScale - s) / std::sqrt(n));
        }
    return worst;
}
static double silu(double g) { return g / (1. + std::exp(-g)); }

static void check(int64_t rows, int64_t K, int T, bool wide) {
    std::printf("%lld x %lld, %d rows%s\n", (long long) rows, (long long) K, T, wide ? ", scales over the whole range" : "");
    Matrix g = matrix(rows, K, wide), u = matrix(rows, K, wide);
    const auto x = rows_of(T, K);
    std::vector<uint16_t> x16(x.size());
    std::transform(x.begin(), x.end(), x16.begin(), to_bf16);
    const float* dx = up(x);
    const uint16_t* dx16 = up(x16);
    const size_t n = (size_t) T * rows, ab = v20::act_bytes(T, K), hb = v20::act_bytes(T, rows);
    uint8_t *act = dev<uint8_t>(ab), *act2 = dev<uint8_t>(ab), *h8 = dev<uint8_t>(hb);
    v20::quantize(dx, K, K, T, act, nullptr);
    v20::quantize(dx16, K, K, T, act2, nullptr);
    const auto q = down(act, ab);
    const size_t words = (size_t) (T / 8 * (K / 128)) * 1024;   // whole tiles: a partial one has rows nobody writes
    say("fp32 and bf16 rows: bytes that differ", std::memcmp(q.data(), down(act2, ab).data(), words) != 0, 0);
    const auto a = int8_rows(act, T, K);
    say_rows("int8 rows", a, x, T, K, 64);
    float* y = dev<float>(2 * n);
    const auto call = [&](wg::Epilogue e) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4, c.K = K, c.n = 2, c.epi = e;
        c.m[0] = {g.d, rows, g.scale, y, rows};
        c.m[1] = {u.d, rows, u.scale, e == wg::Epilogue::SwiGLU ? nullptr : y + n, rows};
        return c;
    };
    // a window's products
    OK(hipMemset(y, 0xff, 2 * n * 4));
    v20::gemm(call(wg::Epilogue::Store), act, T, nullptr, nullptr);
    const auto h = down(y, 2 * n);
    say("window: products against the exact sums, scales to 1/32", std::max(product_error(g, a, h.data(), T, 0, true), product_error(u, a, h.data() + n, T, 1, true)), 2e-7);
    say("window: products against the exact sums", std::max(product_error(g, a, h.data(), T, 0), product_error(u, a, h.data() + n, T, 1)), wide ? 2e-4 : 2e-7);
    int differ = 0, past = 0;
    for (int t1 = 1; t1 <= std::min(T, 24); ++t1) {
        uint8_t* part = dev<uint8_t>(v20::act_bytes(t1, K));
        v20::quantize(dx, K, K, t1, part, nullptr);
        OK(hipMemset(y, 0xff, 2 * n * 4));
        v20::gemm(call(wg::Epilogue::Store), part, t1, nullptr, nullptr);
        const auto z = down(y, 2 * n);
        for (int i = 0; i < 2; ++i) {
            differ += std::memcmp(&z[i * n], &h[i * n], (size_t) t1 * rows * 4) != 0;
            for (size_t j = (size_t) t1 * rows; j < n; ++j) past += !std::isnan(z[i * n + j]);
        }
        OK(hipFree(part));
    }
    say("window: shorter windows whose rows differ", differ, 0);
    say("window: values written past the rows", past, 0);
    OK(hipMemcpy(y, std::vector<float>(2 * n, .5f).data(), 2 * n * 4, hipMemcpyHostToDevice));
    v20::gemm(call(wg::Epilogue::Add), act, T, nullptr, nullptr);
    double e = 0;
    const auto za = down(y, 2 * n);
    for (size_t i = 0; i < 2 * n; ++i) e = std::max(e, std::fabs(za[i] - (.5 + h[i])) / (1. + std::fabs(h[i])));
    say("window: Add", e, 1e-6);
    std::vector<uint16_t> b(2 * n);
    std::normal_distribution<float> nd;
    for (auto& v : b) v = to_bf16(nd(rng));
    uint16_t* d16 = up(b);
    auto c16 = call(wg::Epilogue::AddBf16);
    c16.m[0].y16 = d16, c16.m[1].y16 = d16 + n;
    v20::gemm(c16, act, T, nullptr, nullptr);
    const auto zb = down(d16, 2 * n);
    int steps = 0;
    for (size_t i = 0; i < 2 * n; ++i) steps = std::max(steps, std::abs((int) zb[i] - (int) to_bf16(bf16(b[i]) + h[i])));
    say("window: AddBf16, steps off", steps, 0);
    // SwiGLU, its bf16 and int8 rows
    uint16_t* h16 = dev<uint16_t>(n);
    auto cs = call(wg::Epilogue::SwiGLU);
    cs.act_out = h16;
    const auto swiglu_checks = [&](const char* what, const std::vector<float>& ga, bool rows16) {
        const auto z = down(y, n);
        double worst = 0;
        for (int t = 0; t < T; ++t) {   // over the sizes of the token's gate and up rows: a value near 0 is a difference of large sums
            double sg = 0, su = 0;
            for (int64_t r = 0; r < rows; ++r) sg += std::pow(ga[(size_t) (t * rows + r)], 2), su += std::pow(ga[(size_t) (t * rows + r) + n], 2);
            sg = std::sqrt(sg / (double) rows), su = std::sqrt(su / (double) rows);
            for (int64_t r = 0; r < rows; ++r) {
                const size_t i = (size_t) (t * rows + r);
                worst = std::max(worst, std::fabs(z[i] - silu(ga[i]) * ga[i + n]) / ((std::fabs(ga[i]) + sg) * (std::fabs(ga[i + n]) + su)));
            }
        }
        std::printf("  %s:\n", what);
        say("  SwiGLU against the formula", worst, 2e-6);
        if (rows16) {
            const auto z16 = down(h16, n);
            int bad = 0;
            for (size_t i = 0; i < n; ++i) bad += z16[i] != to_bf16(z[i]);
            say("  its bf16 rows that differ", bad, 0);
        }
        const auto ha = int8_rows(h8, T, rows);
        say_rows("  its int8 rows", ha, z, T, rows, 64);
    };
    v20::gemm(cs, act, T, h8, nullptr);
    swiglu_checks("window", h, true);
    // a chunk's products: first its weights, one at a time
    {
        const int T1 = 256;
        std::vector<float> one((size_t) (T1 * K), 0.f);
        for (int t = 0; t < T1; ++t) one[(size_t) (t * K + (t * 7919 + t / 3) % K)] = 1.f;
        const float* d1 = up(one);
        uint8_t* a1 = dev<uint8_t>(v20::act_bytes(T1, K));
        float* y1 = dev<float>((size_t) T1 * rows);
        for (const bool fine : {false, true}) {
            if (fine) v20::quantize(d1, K, K, T1, a1, nullptr);
            else i8d::quantize(d1, T1, K, K, a1, nullptr, nullptr);
            i8d::product(g.d, g.scale, rows, K, a1, nullptr, T1, y1, rows, false, nullptr);
            const auto w1 = down(y1, (size_t) T1 * rows);
            double worst = 0;
            for (int t = 0; t < T1; ++t) {
                const int64_t k = (t * 7919 + t / 3) % K;
                for (int64_t r = 0; r < rows; ++r) {
                    worst = std::max(worst, std::fabs(w1[(size_t) (t * rows + r)] / kScale - g.at(r, k)) / (top_of(g, r, k) * 6 / 127));
                }
            }
            say(fine ? "chunk: weights' errors in int8 steps, steps per 64" : "chunk: weights' errors in int8 steps, steps per 256", worst, 0.53);
        }
        for (const void* f : {(const void*) d1, (const void*) a1, (const void*) y1}) OK(hipFree((void*) f));
    }
    OK(hipMemset(y, 0xff, 2 * n * 4));
    i8d::product(g.d, g.scale, rows, K, act, nullptr, T, y, rows, false, nullptr);
    i8d::product(u.d, u.scale, rows, K, act, nullptr, T, y + n, rows, false, nullptr);
    const auto p = down(y, 2 * n);
    say("chunk: products' errors over the noise of int8 weights", std::max(int8_error(g, a, p.data(), T, 0), int8_error(u, a, p.data() + n, T, 1)), 5.5);
    // the first t1 rows alone, for every number of rows a wave takes: the bits they have in the chunk
    differ = past = 0;
    for (const bool fine : {true, false}) {
        uint8_t *part = dev<uint8_t>(v20::act_bytes(T, K)), *h1 = dev<uint8_t>(v20::act_bytes(T, rows));
        const auto read = [&](int t1, std::vector<float>& z, std::vector<double>& zh) {
            if (fine) v20::quantize(dx, K, K, t1, part, nullptr);
            else i8d::quantize(dx, t1, K, K, part, nullptr, nullptr);
            OK(hipMemset(y, 0xff, 2 * n * 4));
            i8d::product(g.d, g.scale, rows, K, part, nullptr, t1, y, rows, false, nullptr);
            i8d::swiglu_quantize_static(g.d, u.d, g.scale, u.scale, rows, K, part, nullptr, t1, nullptr, h1, nullptr, nullptr);
            z = down(y, n);
            zh = int8_rows(h1, t1, rows);
        };
        std::vector<float> all, z;
        std::vector<double> all_h, zh;
        read(T, all, all_h);
        if (fine) differ += std::memcmp(all.data(), p.data(), n * 4) != 0;
        for (const int t1 : {1, 2, 7, 8, 16, 17, 32, 33, 64, 65, 128, 129, 256, T - 1}) {
            if (t1 < 1 || t1 >= T) continue;
            read(t1, z, zh);
            differ += std::memcmp(z.data(), all.data(), (size_t) t1 * rows * 4) != 0;
            differ += std::memcmp(zh.data(), all_h.data(), (size_t) t1 * rows * 8) != 0;
            for (size_t j = (size_t) t1 * rows; j < n; ++j) past += !std::isnan(z[j]);
        }
        OK(hipFree(part)), OK(hipFree(h1));
    }
    say("chunk: shorter chunks whose rows differ", differ, 0);
    say("chunk: values written past the rows", past, 0);
    i8d::swiglu_quantize_static(g.d, u.d, g.scale, u.scale, rows, K, act, nullptr, T, nullptr, h8, nullptr, nullptr);
    {   // the chunk's h only leaves as int8 rows
        const auto ha = int8_rows(h8, T, rows);
        std::vector<float> want(n);
        for (size_t i = 0; i < n; ++i) want[i] = (float) (silu(p[i]) * p[i + n]);
        say_rows("chunk: SwiGLU's int8 rows", ha, want, T, rows, 64);
    }
    // the RMS norm into int8 rows
    std::vector<float> nw((size_t) K);
    for (auto& v : nw) v = 1.f + .3f * nd(rng);
    const float* dn = up(nw);
    i8d::rms_norm_quantize(dx, dn, 1e-6f, T, K, act2, nullptr, nullptr, nullptr);
    std::vector<float> want(x.size());
    for (int t = 0; t < T; ++t) {
        double s = 0;
        for (int64_t k = 0; k < K; ++k) s += (double) x[(size_t) (t * K + k)] * x[(size_t) (t * K + k)];
        const double inv = 1. / std::sqrt(s / (double) K + 1e-6);
        for (int64_t k = 0; k < K; ++k) want[(size_t) (t * K + k)] = (float) (x[(size_t) (t * K + k)] * inv * nw[(size_t) k]);
    }
    say_rows("RMS norm's int8 rows", int8_rows(act2, T, K), want, T, K, 256);
    for (const void* f : {(const void*) dx, (const void*) dx16, (const void*) act, (const void*) act2, (const void*) h8, (const void*) y, (const void*) d16, (const void*) h16, (const void*) dn}) OK(hipFree((void*) f));
    g.release(), u.release();
}

// A BF16 matrix as int8
static void check_int8(int64_t rows, int64_t K, int T) {
    std::printf("BF16 matrix as int8, %lld x %lld, %d rows\n", (long long) rows, (long long) K, T);
    std::normal_distribution<float> nd;
    std::vector<uint16_t> w((size_t) (rows * K));
    for (auto& v : w) v = to_bf16(nd(rng) * .02f);
    uint16_t* d = up(w);
    v20::tile_bf16(d, rows, K);
    const auto x = rows_of(T, K);
    const float* dx = up(x);
    uint8_t* act = dev<uint8_t>(v20::act_bytes(T, K));
    v20::quantize(dx, K, K, T, act, nullptr);
    const auto a = int8_rows(act, T, K);
    float* y = dev<float>((size_t) T * rows);
    wg::Call c;
    c.fmt = wg::Format::Bf16, c.K = K;
    c.m[0] = {(const uint8_t*) d, rows, nullptr, y, rows};
    v20::gemm(c, act, T, nullptr, nullptr);
    const auto z = down(y, (size_t) T * rows);
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int64_t r = t % 5; r < rows; r += 5) {
            double s = 0, n = 0;
            for (int64_t k = 0; k < K; ++k) { const double p = (double) bf16(w[(size_t) (r * K + k)]) * a[(size_t) (t * K + k)]; s += p, n += std::fabs(p); }
            worst = std::max(worst, std::fabs(z[(size_t) t * rows + r] - s) / n);
        }
    say("products against the exact sums (int8 weights)", worst, 2e-3);
    v20::forget(d);
    for (const void* f : {(const void*) d, (const void*) dx, (const void*) act, (const void*) y}) OK(hipFree((void*) f));
}

static void bench() {
    struct Shape { const char* name; int64_t rows, K; bool swiglu; };
    for (const Shape& s : {Shape{"gate + up", 19968, 6656, true}, Shape{"down", 6656, 19968, false}, Shape{"q gate k v", 8704, 6656, false}, Shape{"o", 6656, 4096, false}}) {
        std::vector<Matrix> ms;
        for (int i = 0; i < 6; ++i) ms.push_back(matrix(s.rows, s.K, false));
        std::printf("%-11s", s.name);
        for (const int run : {1, 3, 5, 8, 16, -5, -16, -32, -64, -128, -256}) {   // rows of a window, and (negative) of a chunk
            const int T = std::abs(run);
            const bool window = run > 0;
            uint8_t *act = dev<uint8_t>(v20::act_bytes(T, s.K)), *h8 = dev<uint8_t>(v20::act_bytes(T, s.rows));
            float* y = dev<float>((size_t) T * s.rows);
            if (window || s.K == 19968) v20::quantize(up(rows_of(T, s.K)), s.K, s.K, T, act, nullptr);   // a chunk's SwiGLU leaves steps per 64
            else i8d::quantize(up(rows_of(T, s.K)), T, s.K, s.K, act, nullptr, nullptr);
            const int nm = s.swiglu ? 2 : 1;
            const auto pass = [&] {
                for (int i = 0; i + nm <= 6; i += nm) {
                    wg::Call c;
                    c.fmt = wg::Format::Nvfp4, c.K = s.K, c.n = nm, c.epi = s.swiglu ? wg::Epilogue::SwiGLU : wg::Epilogue::Store;
                    for (int j = 0; j < nm; ++j) c.m[j] = {ms[(size_t) (i + j)].d, s.rows, ms[(size_t) (i + j)].scale, j == 0 && !s.swiglu ? y : nullptr, s.rows};
                    if (window) v20::gemm(c, act, T, s.swiglu ? h8 : nullptr, nullptr);
                    else if (s.swiglu) i8d::swiglu_quantize_static(c.m[0].w, c.m[1].w, c.m[0].scale, c.m[1].scale, s.rows, s.K, act, nullptr, T, nullptr, h8, nullptr, nullptr);
                    else i8d::product(c.m[0].w, c.m[0].scale, s.rows, s.K, act, nullptr, T, y, s.rows, false, nullptr);
                }
                return 6 / nm;
            };
            pass();
            OK(hipDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            double us = 0;
            int n = 0;
            while (us < 1.2e5) {
                n += pass();
                OK(hipDeviceSynchronize());
                us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            }
            std::printf(" | %s%d: %.1f us", window ? "" : "chunk ", T, us / n);
            if (T >= 128) std::printf(" %5.2f TMAC/s", (double) T * s.rows * s.K * nm / (us / n) / 1e6);
            std::fflush(stdout);
            OK(hipFree(act)), OK(hipFree(h8)), OK(hipFree(y));
        }
        std::printf("\n");
        for (auto& m : ms) m.release();
    }
}

int main(int argc, char** argv) {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n == 0) return 77;
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) return bench(), 0;
    check(1024, 2560, 19, true);
    check(512, 19968, 11, false);
    check(1280, 6656, 150, false);
    check(256, 2048, 300, false);
    check(256, 1024, 5, true);
    check_int8(1664, 6656, 9);
    check_int8(256, 1024, 16);
    std::printf(fails ? "%d checks FAILED\n" : "all checks passed\n", fails);
    return fails != 0;
}

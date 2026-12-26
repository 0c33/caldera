// include/basalt/kernels/nvfp4_v20.hpp - NVFP4 products on Vega 20 (gfx906: MI50, MI60, Radeon VII), builds for that card alone
// (BASALT_V20). It has no matrix instructions, but 4-byte dot products (v_dot4_i32_i8) and 1 TB/s of memory, so
//   a matrix of NVFP4 planes (nvfp4_planes.hpp) is reordered once, in place, into tiles of 64 rows, a row a lane (tile_nvfp4);
//   a product rounds its activations to int8 against the largest of every 64 values (W4A8);
//   the inner loop is written out (src/kernels/v20/gen_nvfp4_v20.py, which describes the layouts).
// window_gemm.hpp's products and the Muse Glimmer prompt path take these for every matrix that was tiled.
#pragma once

#include "basalt/kernels/window_gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::v20 {

/// Reorders a matrix of planes in place, through a temporary buffer of at most 64 MiB on the current device, and remembers it
/// (tiled). Rows a multiple of 128, K of 128. Synchronous. A matrix that is tiled already is left alone.
void tile_nvfp4(const uint8_t* w, int64_t rows, int64_t K);
/// A BF16 matrix [rows][K] rounded to int8 (every 64 values of a row with their own step) in tiles, in place in its first half and
/// a bit: for matrices whose products only shape drafts. One that does not fill whole tiles stays as it is.
void tile_bf16(const uint16_t* w, int64_t rows, int64_t K);
/// The rows of the tiled matrix that starts at `w`, or 0.
int64_t tiled(const void* w);
/// Forgets the tiled matrix at `w`, before its memory is freed.
void forget(const void* w);

/// Bytes of T rows of K values as int8 with their steps, T rounded up to whole tiles of 8.
std::size_t act_bytes(int64_t T, int64_t K);
/// BF16 or FP32 rows (row t at x + t * ld_x) as int8 rows.
void quantize(const uint16_t* x, int64_t ld_x, int64_t K, int T, void* act8, void* stream);
void quantize(const float* x, int64_t ld_x, int64_t K, int T, void* act8, void* stream);

/// c's products of tiled matrices against T int8 rows. SwiGLU: with `h8` (act_bytes(T, rows)) h also as int8 rows.
void gemm(const wgemm::Call& c, const void* act8, int T, void* h8, void* stream);
/// The same from BF16 rows, their int8 rows in the workspace. A product of the rows that the SwiGLU before it on the same workspace
/// wrote takes the int8 rows of that call.
void gemm(const wgemm::Call& c, const void* act, int T, const wgemm::Workspace& ws, void* stream);
/// The floats of a workspace that hold kRows int8 rows of c's activations, and of its SwiGLU's output.
std::size_t workspace_floats(const wgemm::Call& c);

}  // namespace basalt::kernels::v20

/// The prompt path's products (prefill/fp4_dense.hpp's functions of the same names) with int8 activations. `gs` and the static
/// activation scales are not read: every 64 values have their own step.
namespace basalt::prefill::int8_dense {

inline std::size_t act_bytes(int64_t rows, int64_t cols) { return kernels::v20::act_bytes(rows, cols); }
void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream);
void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream);
void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float* input_scale,
                              void* act, float* gs, void* stream);
void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
             int64_t tokens, float* dst, int64_t ld, bool add, void* stream);
void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale, void* out,
                            float* out_gs, void* stream);

}  // namespace basalt::prefill::int8_dense

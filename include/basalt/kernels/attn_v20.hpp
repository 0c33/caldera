// include/basalt/kernels/attn_v20.hpp - decode attention written for gfx906 (Vega 20, src/kernels/v20/attn_v20.cuh), which has no matrix
// cores: the entry points of the generic kernels hand it the shapes it takes.
#pragma once

#include "basalt/kernels/gqa_attn.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::v20 {

/// gqa_window_attn_segs with `wide` for heads of 128 over fp16 caches: false (and nothing launched) when it does not take the call, or
/// `scratch` (of `scratch_floats`) is too small for it.
bool window_attn(const float* q, int n_head, int n_kv, int head_dim, const GqaWindowSeg* segs, int n_seg, float* scratch, size_t scratch_floats, float* out, uint16_t* out16,
                 void* stream);

}  // namespace basalt::kernels::v20

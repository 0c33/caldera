// include/basalt/core/cuda_cc.hpp - the GPU target architecture this build's kernels are compiled for.
//
// On CUDA: 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip.
// On HIP: targets the RDNA architectures listed in BASALT_HIP_ARCHES (e.g. gfx1201;gfx1101).
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

#ifndef BASALT_HIP_ARCHES_STR
#define BASALT_HIP_ARCHES_STR "gfx1201;gfx1101"
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 120 or 121 on CUDA
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

#if defined(BASALT_BACKEND_HIP)
/// Whether this build holds kernels for gfx906 (Vega 20: MI50, MI60, Radeon VII), which HIP reports as 9.0.
inline constexpr bool hip_built_for_gfx906() {
    for (const char* p = BASALT_HIP_ARCHES_STR; *p; ++p)
        if (p[0] == 'g' && p[1] == 'f' && p[2] == 'x' && p[3] == '9' && p[4] == '0' && p[5] == '6') return true;
    return false;
}
/// Whether a card of compute capability major.minor runs this build's main kernels (Vega 20 = 9.0 in a gfx906 build, RDNA 2 = 10.3+,
/// RDNA 3 = 11.x, RDNA 4 = 12.x).
inline constexpr bool cuda_cc_is_ours(int major, int minor) {
    if (major == 9) return minor == 0 && hip_built_for_gfx906();
    return major >= 11 || (major == 10 && minor >= 3);
}

/// "gfx1201;gfx1101", for messages.
inline std::string cuda_cc_name() { return BASALT_HIP_ARCHES_STR; }
/// "RDNA3/RDNA4 (gfx1201;gfx1101)", for messages.
inline std::string cuda_cc_dotted() { return std::string("AMD (") + BASALT_HIP_ARCHES_STR + ")"; }
#else
/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// "sm_120" / "sm_121", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0" / "12.1", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }
#endif

}  // namespace basalt::core

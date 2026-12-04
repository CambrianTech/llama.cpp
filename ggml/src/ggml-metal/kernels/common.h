#pragma once

#include "ggml-metal-impl.h"

#include <metal_stdlib>

#ifdef GGML_METAL_HAS_TENSOR
#include <metal_tensor>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define SWAP(x, y) { auto tmp = (x); (x) = (y); (y) = tmp; }

#define PAD2(x, n) (((x) + (n) - 1) & ~((n) - 1))

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

#define N_SIMDWIDTH 32 // the lanes of a (virtual) simdgroup every kernel is written for: see ggml_vlane

// VIRTUAL SIMDGROUP. The kernels are written for 32-lane simdgroups, but the compiler picks the hardware
// width per pipeline: 32 on Apple GPUs, 8, 16 or 32 on Intel GPUs (per kernel, by register pressure),
// 64 on AMD GCN. A ggml_vlane is a thread's lane in a 32-lane VIRTUAL simdgroup laid over the hardware
// one: the 32 consecutive threads of the threadgroup (Metal forms hardware simdgroups from consecutive
// thread_index_in_threadgroup values). It converts to the lane number, so lane arithmetic is unchanged,
// and the vsimd_* functions below are the simd_* functions over the virtual simdgroup:
//   - hardware width 32: the native function, nothing else;
//   - wider (64): the native function restricted to the thread's 32-lane half;
//   - narrower (8, 16): each hardware simdgroup reduces its lanes and the partials meet in threadgroup
//     memory (GGML_METAL_VSIMD_TG, sized by the encoder for pipelines narrower than 32). These calls
//     contain threadgroup barriers, so on such a pipeline every thread of the threadgroup must make
//     the same vsimd_* calls (keep them out of branches that only some simdgroups take).
struct ggml_vlane {
    ushort lane;    // 0..31
    ushort group;   // the virtual simdgroup's index in the threadgroup
    ushort tid;     // thread_index_in_threadgroup
    ushort hw_w;    // the pipeline's hardware simdgroup width
    threadgroup float * scratch;

    operator ushort() const { return lane; }
};

// the kernel arguments a virtual simdgroup is built from; a kernel declares these in place of
// [[thread_index_in_simdgroup]] / [[simdgroup_index_in_threadgroup]] and builds its lane with GGML_VLANE
#define GGML_VSIMD_ARGS GGML_VSIMD_ARGS_T(ushort)
#define GGML_VSIMD_ARGS_T(T) \
    T ggml_vs_tid [[thread_index_in_threadgroup]], \
    T ggml_vs_w   [[threads_per_simdgroup]], \
    threadgroup float * ggml_vs_scratch [[threadgroup(GGML_METAL_VSIMD_TG)]]

// a kernel that already takes its [[thread_index_in_threadgroup]] (as `tid`) uses these instead, with
// GGML_VSIMD_ARGS_TID(type) matching the type of its other thread-position arguments
#define GGML_VSIMD_ARGS_TID(T) \
    T ggml_vs_w [[threads_per_simdgroup]], \
    threadgroup float * ggml_vs_scratch [[threadgroup(GGML_METAL_VSIMD_TG)]]

#define GGML_VLANE_OF(tid) (ggml_vlane { (ushort)((tid) % N_SIMDWIDTH), (ushort)((tid) / N_SIMDWIDTH), (ushort)(tid), (ushort) ggml_vs_w, ggml_vs_scratch })
#define GGML_VLANE GGML_VLANE_OF(ggml_vs_tid)

// the hardware lane at the start of this thread's 32-lane half of a wider hardware simdgroup
static inline ushort vsimd_hw_base(ggml_vlane v) {
    return (v.tid % v.hw_w) & ~(ushort)(N_SIMDWIDTH - 1);
}

// The scratch holds one 32-bit slot per thread; a scalar of up to 32 bits travels through it at its own
// type (a 16-bit scalar uses the low half of its slot). Vectors go component by component.

// the value virtual lane `src` (0..31) of this thread's virtual simdgroup holds, through threadgroup
// memory (a pipeline narrower than 32 lanes)
template<typename T>
static inline T vsimd_exchange(ggml_vlane v, T x, ushort src) {
    threadgroup T * slots = (threadgroup T *) v.scratch;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    slots[v.tid*(4/sizeof(T))] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return slots[(v.group*N_SIMDWIDTH + src)*(4/sizeof(T))];
}

// a reduction over the virtual simdgroup with `op`: native at width 32, within the thread's 32-lane half
// on wider hardware, and across the hardware simdgroups through threadgroup memory on narrower hardware
// `identity` is the value an absent hardware simdgroup contributes: a threadgroup smaller than 32 threads
// leaves part of its virtual simdgroup's hardware simdgroups absent
template<typename T, typename Op, typename Native>
static inline T vsimd_reduce(ggml_vlane v, T x, T identity, Op op, Native native) {
    if (v.hw_w == N_SIMDWIDTH) {
        return native(x);
    }
    if (v.hw_w > N_SIMDWIDTH) {
        // one native reduction per 32-lane segment of the wider hardware simdgroup, the other segments
        // contributing the identity: inactive lanes (a threadgroup narrower than the hardware simdgroup)
        // never contribute, which a shuffle tree over the segment could not guarantee
        const ushort seg = (v.tid % v.hw_w) / N_SIMDWIDTH;
        T mine = identity;
        for (ushort k = 0; k < v.hw_w / N_SIMDWIDTH; ++k) {
            const T r = native(seg == k ? x : identity);
            if (seg == k) {
                mine = r;
            }
        }
        return mine;
    }
    const T part = native(x);
    threadgroup T * slots = (threadgroup T *) v.scratch;
    const ushort stride = 4/sizeof(T);
    const ushort n = N_SIMDWIDTH / v.hw_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v.lane == 0) { // the virtual simdgroup's first thread exists whenever any of its threads does
        for (ushort k = 0; k < n; ++k) {
            slots[(v.group*n + k)*stride] = identity;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v.tid % v.hw_w == 0) {
        slots[(v.tid / v.hw_w)*stride] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T total = slots[(v.group*n)*stride];
    for (ushort k = 1; k < n; ++k) {
        total = op(total, slots[(v.group*n + k)*stride]);
    }
    return total;
}

template<typename T> static inline T vsimd_sum(ggml_vlane v, T x) {
    return vsimd_reduce(v, x, T(0), [](T a, T b) { return a + b; }, [](T a) { return simd_sum(a); });
}
template<typename T> static inline T vsimd_max(ggml_vlane v, T x) {
    return vsimd_reduce(v, x, numeric_limits<T>::lowest(), [](T a, T b) { return max(a, b); }, [](T a) { return simd_max(a); });
}
template<typename T> static inline T vsimd_min(ggml_vlane v, T x) {
    return vsimd_reduce(v, x, numeric_limits<T>::max(), [](T a, T b) { return min(a, b); }, [](T a) { return simd_min(a); });
}

// the value of virtual lane `src` (0..31)
template<typename T> static inline T vsimd_shuffle(ggml_vlane v, T x, ushort src) {
    if (v.hw_w == N_SIMDWIDTH) {
        return simd_shuffle(x, src);
    }
    if (v.hw_w > N_SIMDWIDTH) {
        return simd_shuffle(x, (ushort)(vsimd_hw_base(v) + src));
    }
    return vsimd_exchange(v, x, src);
}

// virtual lane lane+delta, or this lane's own value past the virtual simdgroup's end
template<typename T> static inline T vsimd_shuffle_down(ggml_vlane v, T x, ushort delta) {
    if (v.hw_w == N_SIMDWIDTH) {
        return simd_shuffle_down(x, delta);
    }
    return vsimd_shuffle(v, x, v.lane + delta < N_SIMDWIDTH ? (ushort)(v.lane + delta) : v.lane);
}

// virtual lane lane-delta, or this lane's own value before the virtual simdgroup's start
template<typename T> static inline T vsimd_shuffle_up(ggml_vlane v, T x, ushort delta) {
    if (v.hw_w == N_SIMDWIDTH) {
        return simd_shuffle_up(x, delta);
    }
    return vsimd_shuffle(v, x, v.lane >= delta ? (ushort)(v.lane - delta) : v.lane);
}

// virtual lane lane^mask (mask below 32)
template<typename T> static inline T vsimd_shuffle_xor(ggml_vlane v, T x, ushort mask) {
    if (v.hw_w >= N_SIMDWIDTH) {
        return simd_shuffle_xor(x, mask); // a mask below 32 stays in the thread's 32-lane half
    }
    return vsimd_exchange(v, x, (ushort)(v.lane ^ mask));
}

// the sum over the lanes before (exclusive) or up to (inclusive) this one in the virtual simdgroup
template<typename T> static inline T vsimd_prefix_inclusive_sum(ggml_vlane v, T x) {
    if (v.hw_w == N_SIMDWIDTH) {
        return simd_prefix_inclusive_sum(x);
    }
    for (ushort d = 1; d < N_SIMDWIDTH; d <<= 1) {
        const T y = vsimd_shuffle_up(v, x, d);
        if (v.lane >= d) {
            x += y;
        }
    }
    return x;
}
template<typename T> static inline T vsimd_prefix_exclusive_sum(ggml_vlane v, T x) {
    return vsimd_prefix_inclusive_sum(v, x) - x;
}

// the virtual lanes for which `b` holds, as a 32-bit mask (bit i = virtual lane i)
static inline uint vsimd_ballot(ggml_vlane v, bool b) {
    if (v.hw_w == N_SIMDWIDTH) {
        return (uint) (simd_vote::vote_t) simd_ballot(b);
    }
    if (v.hw_w > N_SIMDWIDTH) {
        return (uint) ((simd_vote::vote_t) simd_ballot(b) >> vsimd_hw_base(v));
    }
    threadgroup uint * slots = (threadgroup uint *) v.scratch;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    slots[v.tid] = b ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = 0;
    for (ushort i = 0; i < N_SIMDWIDTH; ++i) {
        mask |= slots[v.group*N_SIMDWIDTH + i] << i;
    }
    return mask;
}

// vectors: component by component
#define GGML_VSIMD_VECTOR(F) \
    template<typename T, int N> static inline vec<T, N> F(ggml_vlane v, vec<T, N> x) { \
        vec<T, N> r; for (int i = 0; i < N; ++i) { r[i] = F(v, x[i]); } return r; }
GGML_VSIMD_VECTOR(vsimd_sum)
GGML_VSIMD_VECTOR(vsimd_max)
GGML_VSIMD_VECTOR(vsimd_min)
#undef GGML_VSIMD_VECTOR

#define GGML_VSIMD_VECTOR_LANE(F) \
    template<typename T, int N> static inline vec<T, N> F(ggml_vlane v, vec<T, N> x, ushort k) { \
        vec<T, N> r; for (int i = 0; i < N; ++i) { r[i] = F(v, x[i], k); } return r; }
GGML_VSIMD_VECTOR_LANE(vsimd_shuffle)
GGML_VSIMD_VECTOR_LANE(vsimd_shuffle_down)
GGML_VSIMD_VECTOR_LANE(vsimd_shuffle_up)
GGML_VSIMD_VECTOR_LANE(vsimd_shuffle_xor)
#undef GGML_VSIMD_VECTOR_LANE

// a barrier over the virtual simdgroup: a simdgroup barrier when one hardware simdgroup holds it, a
// threadgroup barrier when it spans several
static inline void vsimd_barrier(ggml_vlane v, mem_flags flags = mem_flags::mem_threadgroup) {
    if (v.hw_w >= N_SIMDWIDTH) {
        simdgroup_barrier(flags);
    } else {
        threadgroup_barrier(flags);
    }
}

// ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
//
// cmd:
//   .../usr/bin/metal -dM -E -c                             ggml/src/ggml-metal/kernels/<src>.metal
//   .../usr/bin/metal -dM -E -c -target air64-apple-ios14.0 ggml/src/ggml-metal/kernels/<src>.metal
//
#if __METAL_VERSION__ < 310 && defined(GGML_METAL_HAS_BF16)
#undef GGML_METAL_HAS_BF16
#endif

#if defined(GGML_METAL_HAS_BF16)
typedef matrix<bfloat, 4, 4> bfloat4x4;
typedef matrix<bfloat, 2, 4> bfloat2x4;
#endif

constexpr constant static float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// E2M1 values, shared by MXFP4 and NVFP4
constexpr constant static float kvalues_mxfp4_f[16] = {
    0, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

static inline int best_index_int8(int n, constant float * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static inline float e8m0_to_fp32(uint8_t x) {
    uint32_t bits;

    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    return as_type<float>(bits);
}

<<<<<<< HEAD
// UE4M3 (unsigned E4M3, bias 7): the scale of one 16-value NVFP4 sub-block. The CPU decoder
// (ggml_ue4m3_to_fp32) halves it because its e2m1 table is doubled; kvalues_mxfp4_f holds the true
// e2m1 values, so this returns the undoubled scale and the products match the CPU exactly.
static inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    return e == 0 ? ldexp((float) m, -9) : ldexp(1.0f + (float) m / 8.0f, e - 7);
=======
// UE4M3: unsigned, 4 exponent bits with bias 7, 3 mantissa bits - the NVFP4 sub-block scale
static inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0x7F) {
        return 0.0f;
    }

    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;

    return e == 0 ? m*(1.0f/512.0f) : as_type<float>((uint32_t) (((e + 120) << 23) | (m << 20)));
>>>>>>> upstream/master
}

static inline float dot(float x, float y) {
    return x*y;
}

static inline float sum(float x) {
    return x;
}

static inline float sum(float4 x) {
    return x[0] + x[1] + x[2] + x[3];
}

enum ggml_sort_order {
    GGML_SORT_ORDER_ASC,
    GGML_SORT_ORDER_DESC,
};

constant float GELU_COEF_A     = 0.044715f;
constant float GELU_QUICK_COEF = -1.702f;
constant float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
constant float SQRT_2_INV      = 0.70710678118654752440084436210484f;

// based on Abramowitz and Stegun formula 7.1.26 or similar Hastings' approximation
// ref: https://www.johndcook.com/blog/python_erf/
constant float p_erf  = 0.3275911f;
constant float a1_erf = 0.254829592f;
constant float a2_erf = -0.284496736f;
constant float a3_erf = 1.421413741f;
constant float a4_erf = -1.453152027f;
constant float a5_erf = 1.061405429f;

template<typename T>
inline T erf_approx(T x) {
    T sign_x = sign(x);
    x = fabs(x);
    T t = 1.0f / (1.0f + p_erf * x);
    T y = 1.0f - (((((a5_erf * t + a4_erf) * t) + a3_erf) * t + a2_erf) * t + a1_erf) * t * exp(-x * x);
    return sign_x * y;
}

template <typename T> struct value_type;
template <> struct value_type<float4x4> { typedef float type; };
template <> struct value_type<half4x4>  { typedef half  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type<bfloat4x4> { typedef bfloat type; };
#endif

template <typename T> struct value_type_4x4;
template <> struct value_type_4x4<float>  { typedef float4x4 type; };
template <> struct value_type_4x4<half>   { typedef half4x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_4x4<bfloat> { typedef bfloat4x4 type; };
#endif

template <typename T> struct value_type_2x4;
template <> struct value_type_2x4<float>  { typedef float2x4 type; };
template <> struct value_type_2x4<half>   { typedef half2x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_2x4<bfloat> { typedef bfloat2x4 type; };
#endif

template <typename T> struct value_type_8x8;
template <> struct value_type_8x8<float>  { typedef simdgroup_float8x8 type; };
template <> struct value_type_8x8<half>   { typedef simdgroup_half8x8  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_8x8<bfloat> { typedef simdgroup_bfloat8x8 type; };
#endif

template <typename T> struct value_type_4;
template <> struct value_type_4<float>  { typedef float4 type; };
template <> struct value_type_4<half>   { typedef half4  type; };
template <> struct value_type_4<int32_t> { typedef int4 type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_4<bfloat> { typedef bfloat4 type; };
#endif

template <typename T> struct value_type_2;
template <> struct value_type_2<float>  { typedef float2 type; };
template <> struct value_type_2<half>   { typedef half2  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_2<bfloat> { typedef bfloat2 type; };
#endif

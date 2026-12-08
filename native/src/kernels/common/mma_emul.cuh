// Turing (sm_75) warp-shuffle emulation of sm_80+ tensor-core MMA.
// Fragment register layouts follow the PTX ISA definitions for
//   mma.m16n8k32.{s8,u8}x{s8}  -> m16n8k32
//   mma.m16n8k64.{s4}x{s4}     -> m16n8k64
//   mma.m16n8k16.{f16,bf16}    -> m16n8k16
// so kernels written against the hardware layout stay correct.
//
// Layout recap (lane = tid&31, g = lane>>2, t4 = lane&3):
//   D (16x8 s32/f32): d0=(g,2t4) d1=(g,2t4+1) d2=(g+8,2t4) d3=(g+8,2t4+1)
//   m16n8k32 A: a0=(g,k=4t4..) a1=(g+8,..) a2=(g,k=16+4t4..) a3=(g+8,..)
//   m16n8k32 B: b0=(k=4t4..,col=g) b1=(k=16+4t4..,col=g)
//   m16n8k64 A: a0=(g,k=8t4..) a1=(g+8,..) a2=(g,k=32+8t4..) a3=(g+8,..)
//   m16n8k64 B: b0=(k=8t4..,col=g) b1=(k=32+8t4..,col=g)
//   m16n8k16 A: a0=(g,k=2t4,2t4+1) a1=(g+8,..) a2=(g,k=2t4+8,..) a3=(g+8,..)
//   m16n8k16 B: b0=(k=2t4,2t4+1,col=g) b1=(k=2t4+8,..,col=g)
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace h3::mma_emul {

__device__ __forceinline__ int s8_at(std::uint32_t w, int i) { return int(std::int8_t((w >> (8 * i)) & 0xFFu)); }
__device__ __forceinline__ int u8_at(std::uint32_t w, int i) { return int((w >> (8 * i)) & 0xFFu); }
__device__ __forceinline__ int s4_at(std::uint32_t w, int i) {
  const int n = int((w >> (4 * i)) & 0xFu);
  return n >= 8 ? n - 16 : n;
}

// ---------------------------------------------------------------------------
// Native Turing (sm_75) tensor-core forms, lifted from the verified
// ninfer sm75_mma.cuh (m16n8k32.s8 -> 4x m8n8k16.s8, m16n8k16.f16 -> 2x
// m16n8k8.f16). Integer accumulation is exact, so results are identical.
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma_s8_k16(int& c0, int& c1, unsigned a, unsigned b, bool sat) {
  if (sat) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  } else {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  }
}
__device__ __forceinline__ void mma_u8_k16(int& c0, int& c1, unsigned a, unsigned b, bool sat) {
  if (sat) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  } else {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  }
}
__device__ __forceinline__ void mma_f16_k8(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                           unsigned a1, unsigned b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(b0));
}
// INT4: m16n8k64.s4 == 4x native m8n8k32.s4 (exact integer accumulation).
__device__ __forceinline__ void mma_s4_k32(int& c0, int& c1, unsigned a, unsigned b) {
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
#endif

__device__ __forceinline__ std::int32_t sat_i32(std::int64_t v) {
  if (v > 2147483647LL) return 2147483647;
  if (v < -2147483648LL) return -2147483648;
  return std::int32_t(v);
}

// ---- m16n8k32 : A s8/u8, B s8 --------------------------------------------
template <bool UnsignedA, bool Sat>
__device__ __forceinline__ void mma_s8_m16n8k32(std::int32_t (&d)[4], const std::uint32_t (&a)[4],
                                                std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  if constexpr (!UnsignedA) {
    // 4x native m8n8k16.s8 == m16n8k32.s8 (exact integer accumulation).
    mma_s8_k16(d[0], d[1], a[0], b0, Sat);
    mma_s8_k16(d[0], d[1], a[2], b1, Sat);
    mma_s8_k16(d[2], d[3], a[1], b0, Sat);
    mma_s8_k16(d[2], d[3], a[3], b1, Sat);
    return;
  } else {
    // 4x native m8n8k16.u8 x s8 (P*V softmax path).
    mma_u8_k16(d[0], d[1], a[0], b0, Sat);
    mma_u8_k16(d[0], d[1], a[2], b1, Sat);
    mma_u8_k16(d[2], d[3], a[1], b0, Sat);
    mma_u8_k16(d[2], d[3], a[3], b1, Sat);
    return;
  }
#endif
  const int lane = int(threadIdx.x) & 31, g = lane >> 2, t4 = lane & 3;
  const int rows[4] = {g, g, g + 8, g + 8};
  const int cols[4] = {2 * t4, 2 * t4 + 1, 2 * t4, 2 * t4 + 1};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int row = rows[e], col = cols[e];
    std::int32_t s = 0;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) {
      const int oA = ((row & 7) << 2) | ((k & 15) >> 2);
      const int oB = (col << 2) | ((k & 15) >> 2);
      const std::uint32_t wa0 = __shfl_sync(0xffffffffu, a[0], oA);
      const std::uint32_t wa1 = __shfl_sync(0xffffffffu, a[1], oA);
      const std::uint32_t wa2 = __shfl_sync(0xffffffffu, a[2], oA);
      const std::uint32_t wa3 = __shfl_sync(0xffffffffu, a[3], oA);
      const std::uint32_t wb = __shfl_sync(0xffffffffu, (k < 16 ? b0 : b1), oB);
      const int rA = (k < 16 ? 0 : 2) + (row < 8 ? 0 : 1);
      const std::uint32_t wa = rA == 0 ? wa0 : rA == 1 ? wa1 : rA == 2 ? wa2 : wa3;
      const int av = UnsignedA ? u8_at(wa, k & 3) : s8_at(wa, k & 3);
      s += av * s8_at(wb, k & 3);
    }
    d[e] = Sat ? sat_i32(std::int64_t(d[e]) + s) : std::int32_t(std::int64_t(d[e]) + s);
  }
}

// ---- m16n8k64 : A s4, B s4 -----------------------------------------------
__device__ __forceinline__ void mma_s4_m16n8k64(std::int32_t (&d)[4], const std::uint32_t (&a)[4],
                                                std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  mma_s4_k32(d[0], d[1], a[0], b0);
  mma_s4_k32(d[0], d[1], a[2], b1);
  mma_s4_k32(d[2], d[3], a[1], b0);
  mma_s4_k32(d[2], d[3], a[3], b1);
  return;
#endif
  const int lane = int(threadIdx.x) & 31, g = lane >> 2, t4 = lane & 3;
  const int rows[4] = {g, g, g + 8, g + 8};
  const int cols[4] = {2 * t4, 2 * t4 + 1, 2 * t4, 2 * t4 + 1};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int row = rows[e], col = cols[e];
    std::int32_t s = 0;
#pragma unroll 1
    for (int k = 0; k < 64; ++k) {
      const int oA = ((row & 7) << 2) | ((k & 31) >> 3);
      const int oB = (col << 2) | ((k & 31) >> 3);
      const std::uint32_t wa0 = __shfl_sync(0xffffffffu, a[0], oA);
      const std::uint32_t wa1 = __shfl_sync(0xffffffffu, a[1], oA);
      const std::uint32_t wa2 = __shfl_sync(0xffffffffu, a[2], oA);
      const std::uint32_t wa3 = __shfl_sync(0xffffffffu, a[3], oA);
      const std::uint32_t wb = __shfl_sync(0xffffffffu, (k < 32 ? b0 : b1), oB);
      const int rA = (k < 32 ? 0 : 2) + (row < 8 ? 0 : 1);
      const std::uint32_t wa = rA == 0 ? wa0 : rA == 1 ? wa1 : rA == 2 ? wa2 : wa3;
      s += s4_at(wa, k & 7) * s4_at(wb, k & 7);
    }
    d[e] = sat_i32(std::int64_t(d[e]) + s);
  }
}

// ---- m16n8k16 : A f16/bf16, B f16/bf16, D f32 ----------------------------
template <bool Bf16>
__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], const std::uint32_t (&a)[4],
                                                 std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  if constexpr (!Bf16) {
    // 2x native m16n8k8.f16 == m16n8k16.f16.
    mma_f16_k8(d[0], d[1], d[2], d[3], a[0], a[1], b0);
    mma_f16_k8(d[0], d[1], d[2], d[3], a[2], a[3], b1);
    return;
  }
#endif
  const int lane = int(threadIdx.x) & 31, g = lane >> 2, t4 = lane & 3;
  const int rows[4] = {g, g, g + 8, g + 8};
  const int cols[4] = {2 * t4, 2 * t4 + 1, 2 * t4, 2 * t4 + 1};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int row = rows[e], col = cols[e];
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
      const int oA = ((row & 7) << 2) | ((k & 7) >> 1);
      const int oB = (col << 2) | ((k & 7) >> 1);
      const std::uint32_t wa0 = __shfl_sync(0xffffffffu, a[0], oA);
      const std::uint32_t wa1 = __shfl_sync(0xffffffffu, a[1], oA);
      const std::uint32_t wa2 = __shfl_sync(0xffffffffu, a[2], oA);
      const std::uint32_t wa3 = __shfl_sync(0xffffffffu, a[3], oA);
      const std::uint32_t wb = __shfl_sync(0xffffffffu, (k < 8 ? b0 : b1), oB);
      const int rA = (k < 8 ? 0 : 2) + (row < 8 ? 0 : 1);
      const std::uint32_t wa = rA == 0 ? wa0 : rA == 1 ? wa1 : rA == 2 ? wa2 : wa3;
      float av, bv;
      if constexpr (Bf16) {
        av = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&wa)[k & 1]);
        bv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&wb)[k & 1]);
      } else {
        av = __half2float(reinterpret_cast<const __half*>(&wa)[k & 1]);
        bv = __half2float(reinterpret_cast<const __half*>(&wb)[k & 1]);
      }
      s += av * bv;
    }
    d[e] += s;
  }
}

}  // namespace h3::mma_emul

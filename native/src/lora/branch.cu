#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/norm/find_mod.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::lora {
namespace {

constexpr int kSwigluStrip = 1536;
constexpr int kPlainStrip = 4096;
constexpr int kNormThreads = 256, kWarp = 32, kVec = 8, kMaxNormVecs = 24;
constexpr int kMaxBatchedFactors = 4;
using linear::int4::detail::device_supports_pdl;

__device__ __forceinline__ void load_f8(const float* p, float (&v)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p));
  const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <bool HasResidual>
__global__ void __launch_bounds__(kNormThreads, 1)
    norm_slice_kernel(uint4* __restrict__ h, const uint4* __restrict__ res_y, const float* __restrict__ res_gate,
                      const uint4* __restrict__ weight, float eps, const float* __restrict__ shift,
                      const float* __restrict__ scale, int stride, const norm::Range* __restrict__ ranges,
                      int range_count, const std::int32_t* __restrict__ row_mod, int row_begin, int row_count,
                      int width, uint4* __restrict__ out) {
  const int vectors = width / kVec, lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, warps = (gridDim.x * blockDim.x) >> 5;
  for (int local = warp; local < row_count; local += warps) {
    const int row = row_begin + local;
    int mod = 0;
    if (lane == 0) mod = norm::find_mod(ranges, range_count, row_mod, row);
    mod = __shfl_sync(0xffffffffu, mod, 0);
    const std::size_t mod_off = std::size_t(mod) * stride;
    uint4 held[kMaxNormVecs];
    float sum_sq = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxNormVecs; ++i) {
      const int v = lane + i * kWarp;
      if (v >= vectors) continue;
      const std::size_t h_idx = std::size_t(row) * vectors + v;
      held[i] = h[h_idx];
      float a[8];
      linear::unpack_bf16(held[i], a);
      if constexpr (HasResidual) {
        float yv[8], gv[8];
        linear::unpack_bf16(res_y[h_idx], yv);
        load_f8(res_gate + mod_off + v * kVec, gv);
#pragma unroll
        for (int k = 0; k < kVec; ++k) a[k] = fmaf(yv[k], gv[k], a[k]);
        held[i] = detail::pack8_bf16(a);
        h[h_idx] = held[i];
        linear::unpack_bf16(held[i], a);
      }
#pragma unroll
      for (int k = 0; k < kVec; ++k) sum_sq = fmaf(a[k], a[k], sum_sq);
    }
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    const float inv = rsqrtf(sum_sq / float(width) + eps);
#pragma unroll
    for (int i = 0; i < kMaxNormVecs; ++i) {
      const int v = lane + i * kWarp;
      if (v >= vectors) continue;
      float a[8], g[8], sh[8], sc[8], res[8];
      linear::unpack_bf16(held[i], a);
      linear::unpack_bf16(weight[v], g);
      load_f8(shift + mod_off + v * kVec, sh);
      load_f8(scale + mod_off + v * kVec, sc);
#pragma unroll
      for (int k = 0; k < kVec; ++k) res[k] = fmaf(a[k] * inv * g[k], 1.f + sc[k], sh[k]);
      out[std::size_t(local) * vectors + v] = detail::pack8_bf16(res);
    }
  }
}

__global__ void __launch_bounds__(256)
    gate_slice_kernel(uint4* __restrict__ h, const uint4* __restrict__ delta, const float* __restrict__ gate,
                      int stride, const norm::Range* __restrict__ ranges, int range_count,
                      const std::int32_t* __restrict__ row_mod, int row_begin, int row_count, int width) {
  const std::size_t vecs = std::size_t(width) >> 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(row_count) * vecs) return;
  const int row = row_begin + int(idx / vecs), vcol = int(idx % vecs);
  const std::size_t h_idx = std::size_t(row) * vecs + vcol;
  float hv[8], dv[8], gv[8];
  linear::unpack_bf16(h[h_idx], hv);
  linear::unpack_bf16(delta[idx], dv);
  load_f8(gate + std::size_t(norm::find_mod(ranges, range_count, row_mod, row)) * stride + vcol * 8, gv);
#pragma unroll
  for (int j = 0; j < 8; ++j) hv[j] = fmaf(dv[j], gv[j], hv[j]);
  h[h_idx] = detail::pack8_bf16(hv);
}

__global__ void __launch_bounds__(256)
    swiglu_strip_kernel(const __nv_bfloat16* __restrict__ fc1, int row_begin, int row_count, int cols,
                        __nv_bfloat16* __restrict__ out) {
  const std::size_t vecs = std::size_t(cols) / 8;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(row_count) * vecs) return;
  float v[8];
  linear::read_input8(linear::Input::swiglu, fc1, row_begin + int(idx / vecs), int((idx % vecs) * 8), cols, v);
  reinterpret_cast<uint4*>(out)[idx] = detail::pack8_bf16(v);
}

__global__ void __launch_bounds__(256)
    rank1_dot_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a,
                     __nv_bfloat16* __restrict__ mid, int rows, int cols) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= rows) return;
  const auto* xr = reinterpret_cast<const uint4*>(x + std::size_t(warp) * cols);
  const auto* ar = reinterpret_cast<const uint4*>(a);
  float sum = 0.f;
  for (int v = lane; v < (cols >> 3); v += 32) {
    float xv[8], av[8];
    linear::unpack_bf16(xr[v], xv);
    linear::unpack_bf16(ar[v], av);
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(xv[j], av[j], sum);
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, mask);
  if (lane == 0) mid[warp] = __float2bfloat16_rn(sum);
}

template <bool Accum, bool Gated>
__global__ void __launch_bounds__(256)
    rank1_outer_kernel(const __nv_bfloat16* __restrict__ mid, const __nv_bfloat16* __restrict__ b,
                       uint4* __restrict__ dst, const float* __restrict__ gate, int stride,
                       const norm::Range* __restrict__ ranges, int range_count,
                       const std::int32_t* __restrict__ row_mod, int row_begin, int rows, int out_rows, int row_offset,
                       int ldy, float scale) {
  const std::size_t vecs = std::size_t(out_rows) >> 3;
  const std::size_t dst_vecs = std::size_t(ldy) >> 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * vecs) return;
  const int local = int(idx / vecs), vcol = int(idx % vecs);
  const int vcol_dst = (row_offset >> 3) + vcol;
  const float m_sc = __bfloat162float(mid[local]) * scale;
  float bv[8], yv[8];
  linear::unpack_bf16(__ldg(reinterpret_cast<const uint4*>(b) + vcol), bv);
  const std::size_t dst_idx = Gated ? (std::size_t(row_begin + local) * dst_vecs + vcol_dst)
                                    : (std::size_t(local) * dst_vecs + vcol_dst);
  if constexpr (Gated) {
    float gv[8];
    linear::unpack_bf16(l2::ld_kv<l2::Evict::first>(dst + dst_idx, l2::policy<l2::Evict::first>()), yv);
    load_f8(gate + std::size_t(norm::find_mod(ranges, range_count, row_mod, row_begin + local)) * stride +
                vcol_dst * 8,
            gv);
#pragma unroll
    for (int j = 0; j < 8; ++j) yv[j] = fmaf(m_sc * bv[j], gv[j], yv[j]);
  } else if constexpr (Accum) {
    linear::unpack_bf16(l2::ld_kv<l2::Evict::first>(dst + dst_idx, l2::policy<l2::Evict::first>()), yv);
#pragma unroll
    for (int j = 0; j < 8; ++j) yv[j] = fmaf(m_sc, bv[j], yv[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) yv[j] = m_sc * bv[j];
  }
  const uint4 out_u = detail::pack8_bf16(yv);
  l2::store_f32x4_cs(reinterpret_cast<float*>(dst + dst_idx), *reinterpret_cast<const float4*>(&out_u));
}

__global__ void __launch_bounds__(256)
    small_gemm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                           __nv_bfloat16* __restrict__ y, int m, int n, int k, std::int64_t ldx, std::int64_t ldy,
                           float alpha, float beta) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(m) * n) return;
  const int row = int(idx / std::size_t(n)), col = int(idx % std::size_t(n));
  const __nv_bfloat16 *xr = x + std::size_t(row) * ldx, *wr = w + std::size_t(col) * k;
  float acc = 0.f;
  for (int i = 0; i < k; ++i) acc = fmaf(__bfloat162float(xr[i]), __bfloat162float(wr[i]), acc);
  float val = alpha * acc;
  __nv_bfloat16& dst = y[std::size_t(row) * ldy + col];
  if (beta != 0.f) val += beta * __bfloat162float(dst);
  dst = __float2bfloat16_rn(val);
}

// A whole stage may share FP16 operands only when every fragment would take the exact MMA path.
template <std::size_t X, std::size_t W>
__device__ __forceinline__ bool stage_half(std::uint8_t (&x)[X], std::uint8_t (&w)[W]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
  constexpr int stride = 256 * sizeof(uint4);
  static_assert(X % stride == 0 && W % stride == 0);
  using mma_emul::bf16x2_exact_in_fp16;
  using mma_emul::bf16x2_to_half2;
  auto word = [&](int i) -> uint4& {
    auto* p = i < X / stride ? x + i * stride : w + (i - X / stride) * stride;
    return reinterpret_cast<uint4*>(p)[threadIdx.x];
  };
  uint4 v[(X + W) / stride];
  bool exact = true;
#pragma unroll
  for (int i = 0; i < (X + W) / stride; ++i) {
    v[i] = word(i);
    exact &= bf16x2_exact_in_fp16(v[i].x) & bf16x2_exact_in_fp16(v[i].y) &
             bf16x2_exact_in_fp16(v[i].z) & bf16x2_exact_in_fp16(v[i].w);
  }
  if (!__syncthreads_and(exact)) return false;
#pragma unroll
  for (int i = 0; i < (X + W) / stride; ++i)
    word(i) = make_uint4(bf16x2_to_half2(v[i].x), bf16x2_to_half2(v[i].y),
                         bf16x2_to_half2(v[i].z), bf16x2_to_half2(v[i].w));
  __syncthreads();
  return true;
#else
  return false;
#endif
}

// Convert a whole stage to FP16 operands, rescaling each operand by a power of two first so
// that every exponent lands in the range FP16 represents exactly. A BF16 value is exact in FP16
// when it is zero or its biased exponent is in [110, 142]; a few tiny values in a stage used to
// force the scalar fallback for the entire tile. Scaling X by 2^px and W by 2^pw multiplies
// every product by 2^(px+pw), which the caller folds back into the accumulator with another
// exact power of two. Returns false (leaving the stage untouched) when an operand is non-finite
// or its exponent range is wider than FP16's exact range.
__device__ __forceinline__ float pow2_scale(int e) {
  return __uint_as_float(std::uint32_t(e + 127) << 23);
}
template <std::size_t X, std::size_t W>
__device__ __forceinline__ bool stage_half_scaled(std::uint8_t (&x)[X], std::uint8_t (&w)[W], int& scale_out,
                                                   std::uint8_t* scratch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
  constexpr int stride = 256 * sizeof(uint4);
  static_assert(X % stride == 0 && W % stride == 0);
  using mma_emul::bf16x2_to_half2;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  auto word = [&](int i) -> uint4& {
    auto* p = i < int(X / stride) ? x + i * stride : w + (i - int(X / stride)) * stride;
    return reinterpret_cast<uint4*>(p)[tid];
  };
  uint4 v[(X + W) / stride];
  int mnx = 255, mxx = 0, mna = 255, mxa = 0;
  bool bad = false;
#pragma unroll
  for (int i = 0; i < int((X + W) / stride); ++i) {
    v[i] = word(i);
    const std::uint32_t words[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const std::uint32_t hv = (words[j] >> (16 * h)) & 0xffffu;
        const int ex = int((hv >> 7) & 0xffu);
        if (ex == 255 || (ex == 0 && (hv & 0x7fu) != 0)) bad = true;
        if (ex == 0 || ex == 255) continue;
        if (i < int(X / stride)) {
          mnx = min(mnx, ex);
          mxx = max(mxx, ex);
        } else {
          mna = min(mna, ex);
          mxa = max(mxa, ex);
        }
      }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    mnx = min(mnx, __shfl_xor_sync(0xffffffffu, mnx, o));
    mxx = max(mxx, __shfl_xor_sync(0xffffffffu, mxx, o));
    mna = min(mna, __shfl_xor_sync(0xffffffffu, mna, o));
    mxa = max(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
    bad |= __shfl_xor_sync(0xffffffffu, bad ? 1 : 0, o) != 0;
  }
  // The caller's next stage buffer is free scratch on sm_75 (the prefetched registers are only
  // stored after this tile's compute), and the down kernel already uses the full 48 KiB of static
  // shared memory, so the reduction cannot have its own arrays.
  int* red = reinterpret_cast<int*>(scratch);
  int* red_bad = red + 32;
  int* chosen = red_bad + 8;
  if (lane == 0) {
    red[warp] = mnx;
    red[8 + warp] = mxx;
    red[16 + warp] = mna;
    red[24 + warp] = mxa;
    red_bad[warp] = bad ? 1 : 0;
  }
  __syncthreads();
  if (tid == 0) {
    int gmnx = 255, gmxx = 0, gmna = 255, gmxa = 0, gbad = 0;
    for (int i = 0; i < 8; ++i) {
      gmnx = min(gmnx, red[i]);
      gmxx = max(gmxx, red[8 + i]);
      gmna = min(gmna, red[16 + i]);
      gmxa = max(gmxa, red[24 + i]);
      gbad |= red_bad[i];
    }
    auto pick = [](int mn, int mx, int& p) {
      if (mx - mn > 32) return false;
      p = mn < 110 ? 110 - mn : (mx > 142 ? 142 - mx : 0);
      return mn != 255;
    };
    int px = 0, pw = 0;
    const bool okx = gmxx == 0 || pick(gmnx, gmxx, px);
    const bool okw = gmxa == 0 || pick(gmna, gmxa, pw);
    chosen[0] = (okx && okw && !gbad) ? px : 0;
    chosen[1] = (okx && okw && !gbad) ? pw : 0;
    chosen[2] = (okx && okw && !gbad) ? 1 : 0;
  }
  __syncthreads();
  if (!chosen[2]) return false;
  const int px = chosen[0], pw = chosen[1];
  auto shift_pair = [](std::uint32_t pair, int p) -> std::uint32_t {
    std::uint32_t lo = pair & 0xffffu, hi = pair >> 16;
    const std::int32_t d = std::int32_t(p) << 7;
    if ((lo & 0x7fffu) != 0) lo = std::uint32_t(std::int32_t(lo) + d) & 0xffffu;
    if ((hi & 0x7fffu) != 0) hi = std::uint32_t(std::int32_t(hi) + d) & 0xffffu;
    return lo | (hi << 16);
  };
#pragma unroll
  for (int i = 0; i < int((X + W) / stride); ++i) {
    const int p = i < int(X / stride) ? px : pw;
    word(i) = make_uint4(bf16x2_to_half2(shift_pair(v[i].x, p)), bf16x2_to_half2(shift_pair(v[i].y, p)),
                         bf16x2_to_half2(shift_pair(v[i].z, p)), bf16x2_to_half2(shift_pair(v[i].w, p)));
  }
  __syncthreads();
  scale_out = px + pw;
  return true;
#else
  (void)x;
  (void)w;
  (void)scale_out;
  return false;
#endif
}

template <bool Half>
__device__ __forceinline__ void product(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
  if constexpr (Half) {
    const unsigned a[4] = {a0, a1, a2, a3};
    mma_emul::mma_f16_m16n8k16<false>(d, a, b0, b1);
  } else {
    linear::int4::detail::mma_bf16_m16n8k16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1);
  }
}

struct DownArgs {
  const __nv_bfloat16* x;
  const __nv_bfloat16* a[kMaxBatchedFactors];
  __nv_bfloat16* dst[kMaxBatchedFactors];
  float scale[kMaxBatchedFactors];
  int rank[kMaxBatchedFactors];
  int r_off[kMaxBatchedFactors];
  int count;
  int M;
  int K;
  int R_tot;
  bool packed_mid;
  float beta;
};

template <bool IsSwiGLU, int MaxN, bool Wide = false>
__global__ void __launch_bounds__(256, MaxN <= 64 ? 3 : 2)
    lora_down_multi_kernel(DownArgs args) {
  using namespace linear::int4::detail;
  constexpr int kBM = 64, kBK = 64, kNPerWarp = MaxN / 2, kN8 = kNPerWarp / 8;
  const int bm = int(blockIdx.x) * kBM;
  const int col_base = Wide ? int(blockIdx.y) * MaxN : 0;
  if (bm >= args.M) return;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int gid = lane >> 2, t4 = lane & 3;
  const int num_k = (args.K + kBK - 1) / kBK;

  __shared__ alignas(128) std::uint8_t sX[2][kBM * kBK * 2];
  __shared__ alignas(128) std::uint8_t sA[2][MaxN * kBK * 2];

  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

  auto load_x_stage = [&](int kt, int st) {
    const int k0 = kt * kBK;
    if constexpr (!IsSwiGLU) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
        const int gr = bm + r, gc = k0 + c * 8;
        const bool pred = (gr < args.M) && (gc < args.K);
        if (pred)
          l2::cp_async16<l2::Evict::first>(sX[st] + swizzle128_offset(r, c),
                                           args.x + std::size_t(gr) * args.K + gc, pf);
        else
          cp_async_cg_16(sX[st] + swizzle128_offset(r, c), args.x, false);
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
        const int gr = bm + r, gc = k0 + c * 8;
        uint4 vo = make_uint4(0, 0, 0, 0);
        if (gr < args.M && gc < args.K) {
          const std::size_t base = std::size_t(gr) * (std::size_t(args.K) * 2) + gc;
          float gv[8], uv[8];
          linear::unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(args.x + base, pf), gv);
          linear::unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(args.x + base + args.K, pf), uv);
#pragma unroll
          for (int j = 0; j < 8; ++j) gv[j] = __fdividef(gv[j], 1.f + __expf(-gv[j])) * uv[j];
          vo = detail::pack8_bf16(gv);
        }
        *reinterpret_cast<uint4*>(sX[st] + swizzle128_offset(r, c)) = vo;
      }
    }
  };

  auto load_a_stage = [&](int kt, int st) {
    const int k0 = kt * kBK;
    constexpr int kIters = (MaxN * 8) / 256;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
      const int gc = k0 + c * 8;
      const __nv_bfloat16* ap = nullptr;
      int lr = 0;
      if (col_base + r < args.R_tot && gc < args.K) {
        if constexpr (Wide) {
          ap = args.a[0]; lr = col_base + r;
        } else if (args.count <= 1 || r < args.r_off[1]) {
          ap = args.a[0]; lr = r;
        } else if (args.count <= 2 || r < args.r_off[2]) {
          ap = args.a[1]; lr = r - args.r_off[1];
        } else if (args.count <= 3 || r < args.r_off[3]) {
          ap = args.a[2]; lr = r - args.r_off[2];
        } else {
          ap = args.a[3]; lr = r - args.r_off[3];
        }
      }
      if (ap)
        l2::cp_async16<l2::Evict::last>(sA[st] + swizzle128_offset(r, c), ap + std::size_t(lr) * args.K + gc, pl);
      else
        cp_async_cg_16(sA[st] + swizzle128_offset(r, c), args.a[0], false);
    }
  };

  // sm_75 has no cp.async, so loading the next stage at the top of the loop stalls every thread
  // before the current tile's compute. Load the next stage into registers there and store it to
  // shared memory after the compute instead.
  uint4 pf_x[2];
  uint4 pf_a[(MaxN * 8) / 256];
  auto load_x_regs = [&](int kt) {
    const int k0 = kt * kBK;
    if constexpr (!IsSwiGLU) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
        const int gr = bm + r, gc = k0 + c * 8;
        pf_x[it] = (gr < args.M && gc < args.K)
                       ? *reinterpret_cast<const uint4*>(args.x + std::size_t(gr) * args.K + gc)
                       : make_uint4(0, 0, 0, 0);
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
        const int gr = bm + r, gc = k0 + c * 8;
        uint4 vo = make_uint4(0, 0, 0, 0);
        if (gr < args.M && gc < args.K) {
          const std::size_t base = std::size_t(gr) * (std::size_t(args.K) * 2) + gc;
          float gv[8], uv[8];
          linear::unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(args.x + base, pf), gv);
          linear::unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(args.x + base + args.K, pf), uv);
#pragma unroll
          for (int j = 0; j < 8; ++j) gv[j] = __fdividef(gv[j], 1.f + __expf(-gv[j])) * uv[j];
          vo = detail::pack8_bf16(gv);
        }
        pf_x[it] = vo;
      }
    }
  };
  auto store_x_stage = [&](int st) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
      *reinterpret_cast<uint4*>(sX[st] + swizzle128_offset(r, c)) = pf_x[it];
    }
  };
  auto load_a_regs = [&](int kt) {
    const int k0 = kt * kBK;
    constexpr int kIters = (MaxN * 8) / 256;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
      const int gc = k0 + c * 8;
      const __nv_bfloat16* ap = nullptr;
      int lr = 0;
      if (col_base + r < args.R_tot && gc < args.K) {
        if constexpr (Wide) {
          ap = args.a[0]; lr = col_base + r;
        } else if (args.count <= 1 || r < args.r_off[1]) {
          ap = args.a[0]; lr = r;
        } else if (args.count <= 2 || r < args.r_off[2]) {
          ap = args.a[1]; lr = r - args.r_off[1];
        } else if (args.count <= 3 || r < args.r_off[3]) {
          ap = args.a[2]; lr = r - args.r_off[2];
        } else {
          ap = args.a[3]; lr = r - args.r_off[3];
        }
      }
      pf_a[it] = ap ? *reinterpret_cast<const uint4*>(ap + std::size_t(lr) * args.K + gc) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_a_stage = [&](int st) {
    constexpr int kIters = (MaxN * 8) / 256;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
      *reinterpret_cast<uint4*>(sA[st] + swizzle128_offset(r, c)) = pf_a[it];
    }
  };

  float acc[kN8][4];
#pragma unroll
  for (int ni = 0; ni < kN8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;
  int acc_scale = 0;
  bool acc_scaled = false;

  if (num_k > 0) {
    load_x_stage(0, 0);
    load_a_stage(0, 0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
  }

  for (int kt = 0; kt < num_k; ++kt) {
    const int st = kt & 1;
    if (kt + 1 < num_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
      load_x_regs(kt + 1);
      load_a_regs(kt + 1);
#else
      load_x_stage(kt + 1, st ^ 1);
      load_a_stage(kt + 1, st ^ 1);
#endif
      cp_async_commit();
    }
    auto accumulate = [&]<bool Half>() {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sX[st] + swizzle128_offset(wm * 16 + (lane & 15), ks * 2 + (lane >> 4)));
      bool finite = Half;
      if constexpr (Wide && !Half) {
        auto both_finite = [](std::uint32_t x) {
          return (x & 0x7f80u) != 0x7f80u && (x & 0x7f800000u) != 0x7f800000u;
        };
        finite = __all_sync(0xffffffffu, both_finite(a0) && both_finite(a1) && both_finite(a2) && both_finite(a3));
      }
#pragma unroll
      for (int ni2 = 0; ni2 < kN8 / 2; ++ni2) {
        const int br = wn * kNPerWarp + ni2 * 16 + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t b00, b10, b01, b11;
        ldmatrix_x4(b00, b10, b01, b11, sA[st] + swizzle128_offset(br, ks * 2 + ((lane >> 3) & 1)));
        if constexpr (Wide) {
          // Fused QKV adapters often have block-diagonal up factors. Preserve NaN propagation for nonfinite inputs.
          if (finite && !__any_sync(0xffffffffu, (b00 | b10 | b01 | b11) & 0x7fff7fffu)) continue;
        }
        const int n0 = ni2 * 2, n1 = n0 + 1;
        product<Half>(acc[n0], a0, a1, a2, a3, b00, b10);
        product<Half>(acc[n1], a0, a1, a2, a3, b01, b11);
      }
    }
    };
    int tile_scale = 0;
    if (stage_half_scaled(sX[st], sA[st], tile_scale, sA[st ^ 1])) {
      // The accumulator holds true values * 2^acc_scale; bring it into this tile's scale first.
      if (!acc_scaled) {
        acc_scale = tile_scale;
        acc_scaled = true;
      } else if (tile_scale != acc_scale) {
        const float f = pow2_scale(tile_scale - acc_scale);
#pragma unroll
        for (int ni = 0; ni < kN8; ++ni)
          for (int c = 0; c < 4; ++c) acc[ni][c] *= f;
        acc_scale = tile_scale;
      }
      accumulate.template operator()<true>();
    } else {
      if (acc_scaled) {
        const float f = pow2_scale(-acc_scale);
#pragma unroll
        for (int ni = 0; ni < kN8; ++ni)
          for (int c = 0; c < 4; ++c) acc[ni][c] *= f;
        acc_scale = 0;
        acc_scaled = false;
      }
      accumulate.template operator()<false>();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // The compute for this tile is done, so the prefetched loads have had the whole tile to land.
    if (kt + 1 < num_k) {
      store_x_stage(st ^ 1);
      store_a_stage(st ^ 1);
    }
#endif
    if (kt + 1 < num_k) cp_async_wait<0>();
    __syncthreads();
  }

  if (acc_scaled) {
    const float f = pow2_scale(-acc_scale);
#pragma unroll
    for (int ni = 0; ni < kN8; ++ni)
      for (int c = 0; c < 4; ++c) acc[ni][c] *= f;
  }

  kernels::pdl_launch_dependents();

  const int r0 = bm + wm * 16 + gid, r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < kN8; ++ni) {
    const int c = col_base + wn * kNPerWarp + ni * 8 + t4 * 2;
    if (c >= args.R_tot) continue;
    if constexpr (Wide) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = r0 + i * 8;
        if (row >= args.M) continue;
        auto* dst = reinterpret_cast<__nv_bfloat162*>(args.dst[0] + std::size_t(row) * args.rank[0] + c);
        float x = args.scale[0] * acc[ni][2 * i], y = args.scale[0] * acc[ni][2 * i + 1];
        if (args.beta != 0.f) {
          const float2 prev = __bfloat1622float2(*dst);
          x += args.beta * prev.x;
          y += args.beta * prev.y;
        }
        *dst = __floats2bfloat162_rn(x, y);
      }
      continue;
    }
    float sc = args.scale[0];
    __nv_bfloat16* dst = args.dst[0];
    int ld = args.packed_mid ? args.R_tot : args.rank[0];
    int dc = c;
    if (args.count > 1 && c >= args.r_off[1]) {
      if (args.count <= 2 || c < args.r_off[2]) {
        sc = args.scale[1];
        if (!args.packed_mid) { dst = args.dst[1]; ld = args.rank[1]; dc = c - args.r_off[1]; }
      } else if (args.count <= 3 || c < args.r_off[3]) {
        sc = args.scale[2];
        if (!args.packed_mid) { dst = args.dst[2]; ld = args.rank[2]; dc = c - args.r_off[2]; }
      } else {
        sc = args.scale[3];
        if (!args.packed_mid) { dst = args.dst[3]; ld = args.rank[3]; dc = c - args.r_off[3]; }
      }
    }
    if (r0 < args.M)
      *reinterpret_cast<__nv_bfloat162*>(dst + std::size_t(r0) * ld + dc) =
          __floats2bfloat162_rn(acc[ni][0] * sc, acc[ni][1] * sc);
    if (r1 < args.M)
      *reinterpret_cast<__nv_bfloat162*>(dst + std::size_t(r1) * ld + dc) =
          __floats2bfloat162_rn(acc[ni][2] * sc, acc[ni][3] * sc);
  }
}

struct UpArgs {
  const __nv_bfloat16* mid;
  const __nv_bfloat16* b[kMaxBatchedFactors];
  int rank[kMaxBatchedFactors];
  int r_off[kMaxBatchedFactors];
  int count;
  int M;
  int N;
  int R_tot;
  int row_offset;
  int ldy;
  float scale;
  __nv_bfloat16* y;
  linear::Gate gate;
};

template <bool Gated>
__global__ void __launch_bounds__(256, 2)
    lora_up_epilogue_kernel(UpArgs args) {
  using namespace linear::int4::detail;
  constexpr int kBM = 128, kBN = 128, kBK = 32, kOutLD = 136;
  const int bm = int(blockIdx.y) * kBM;
  const int bn = int(blockIdx.x) * kBN;
  if (bm >= args.M || bn >= args.N) return;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int gid = lane >> 2, t4 = lane & 3;

  __shared__ union {
    struct {
      alignas(128) std::uint8_t mid[2][kBM * kBK * 2];
      alignas(128) std::uint8_t up[2][kBN * kBK * 2];
    } main;
    alignas(128) __nv_bfloat16 out[64 * kOutLD];
  } smem;

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;
  int acc_scale = 0;
  bool acc_scaled = false;

  kernels::pdl_wait();

  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

#pragma unroll 1
  for (int fi = 0; fi < args.count; ++fi) {
    const __nv_bfloat16* b_ptr = (fi == 0) ? args.b[0] : (fi == 1) ? args.b[1] : (fi == 2) ? args.b[2] : args.b[3];
    const int f_rank = (fi == 0) ? args.rank[0] : (fi == 1) ? args.rank[1] : (fi == 2) ? args.rank[2] : args.rank[3];
    const int f_off = (fi == 0) ? args.r_off[0] : (fi == 1) ? args.r_off[1] : (fi == 2) ? args.r_off[2] : args.r_off[3];
    const int num_rk = (f_rank + kBK - 1) / kBK;

    auto issue_rk = [&](int kt, int st) {
      const int rk = kt * kBK;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        const int gr = bm + r, gc = rk + c * 8;
        if (gr < args.M && gc < f_rank)
          l2::cp_async16<l2::Evict::first>(smem.main.mid[st] + swizzle64_offset(r, c),
                                           args.mid + std::size_t(gr) * args.R_tot + f_off + gc, pf);
        else
          cp_async_cg_16(smem.main.mid[st] + swizzle64_offset(r, c), args.mid, false);
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        const int gr = bn + r, gc = rk + c * 8;
        if (gr < args.N && gc < f_rank)
          l2::cp_async16<l2::Evict::last>(smem.main.up[st] + swizzle64_offset(r, c),
                                          b_ptr + std::size_t(gr) * f_rank + gc, pl);
        else
          cp_async_cg_16(smem.main.up[st] + swizzle64_offset(r, c), b_ptr, false);
      }
      cp_async_commit();
    };

    // sm_75 register prefetch for the next rank tile (see lora_down_multi_kernel).
    uint4 pf_mid[2], pf_up[2];
    auto load_rk_regs = [&](int kt) {
      const int rk = kt * kBK;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        const int gr = bm + r, gc = rk + c * 8;
        pf_mid[it] = (gr < args.M && gc < f_rank)
                         ? *reinterpret_cast<const uint4*>(args.mid + std::size_t(gr) * args.R_tot + f_off + gc)
                         : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        const int gr = bn + r, gc = rk + c * 8;
        pf_up[it] = (gr < args.N && gc < f_rank)
                        ? *reinterpret_cast<const uint4*>(b_ptr + std::size_t(gr) * f_rank + gc)
                        : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_rk_stage = [&](int st) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        *reinterpret_cast<uint4*>(smem.main.mid[st] + swizzle64_offset(r, c)) = pf_mid[it];
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        *reinterpret_cast<uint4*>(smem.main.up[st] + swizzle64_offset(r, c)) = pf_up[it];
      }
    };

    if (num_rk > 0) {
      issue_rk(0, 0);
      cp_async_wait<0>();
      __syncthreads();
    }

#pragma unroll 1
    for (int kt = 0; kt < num_rk; ++kt) {
      const int st = kt & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
      if (kt + 1 < num_rk) load_rk_regs(kt + 1);
#else
      if (kt + 1 < num_rk) issue_rk(kt + 1, st ^ 1);
#endif
      auto accumulate = [&]<bool Half>() {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi],
                      smem.main.mid[st] + swizzle64_offset(wm * 32 + mi * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          const int br = wn * 64 + ni2 * 16 + (lane & 7) + ((lane & 16) >> 1);
          std::uint32_t b00, b10, b01, b11;
          ldmatrix_x4(b00, b10, b01, b11,
                      smem.main.up[st] + swizzle64_offset(br, ks * 2 + ((lane >> 3) & 1)));
          const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            product<Half>(acc[mi][n0], a0[mi], a1[mi], a2[mi], a3[mi], b00, b10);
            product<Half>(acc[mi][n1], a0[mi], a1[mi], a2[mi], a3[mi], b01, b11);
          }
        }
      }
      };
      int tile_scale = 0;
      if (stage_half_scaled(smem.main.mid[st], smem.main.up[st], tile_scale, smem.main.up[st ^ 1])) {
        if (!acc_scaled) {
          acc_scale = tile_scale;
          acc_scaled = true;
        } else if (tile_scale != acc_scale) {
          const float f = pow2_scale(tile_scale - acc_scale);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni)
              for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= f;
          acc_scale = tile_scale;
        }
        accumulate.template operator()<true>();
      } else {
        if (acc_scaled) {
          const float f = pow2_scale(-acc_scale);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni)
              for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= f;
          acc_scale = 0;
          acc_scaled = false;
        }
        accumulate.template operator()<false>();
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
      if (kt + 1 < num_rk) store_rk_stage(st ^ 1);
#endif
      if (kt + 1 < num_rk) cp_async_wait<0>();
      __syncthreads();
    }
  }

  if (acc_scaled) {
    const float f = pow2_scale(-acc_scale);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= f;
  }

  const bool vec_aligned = (((args.row_offset | args.ldy) & 7) == 0);
  const int sub = lane >> 4, t16 = lane & 15;
  const unsigned hmask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;

#pragma unroll
  for (int half_m = 0; half_m < 2; ++half_m) {
    if ((wm >> 1) == half_m) {
      const int row_base = (wm & 1) * 32;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_base + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int c = wn * 64 + ni * 8 + t4 * 2;
          *reinterpret_cast<__nv_bfloat162*>(smem.out + r0 * kOutLD + c) =
              __floats2bfloat162_rn(acc[mi][ni][0] * args.scale, acc[mi][ni][1] * args.scale);
          *reinterpret_cast<__nv_bfloat162*>(smem.out + r1 * kOutLD + c) =
              __floats2bfloat162_rn(acc[mi][ni][2] * args.scale, acc[mi][ni][3] * args.scale);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r_loc = warp * 2 + sub + it * 16;
      const int g_row = bm + half_m * 64 + r_loc;
      const int c_loc = t16 * 8;
      const int g_col = bn + c_loc;
      int mod = 0;
      if constexpr (Gated) {
        if (t16 == 0 && g_row < args.M)
          mod = norm::find_mod(args.gate.ranges, args.gate.count, args.gate.row_mod, args.gate.begin + g_row);
        mod = __shfl_sync(hmask, mod, sub * 16);
      }
      if (g_row >= args.M || g_col >= args.N) continue;
      const int dst_col = args.row_offset + g_col;
      if (vec_aligned && g_col + 8 <= args.N) {
        const uint4 vo = *reinterpret_cast<const uint4*>(smem.out + r_loc * kOutLD + c_loc);
        if constexpr (Gated) {
          __nv_bfloat16* hp = args.gate.h + std::size_t(args.gate.begin + g_row) * args.ldy + dst_col;
          float yv[8], hv[8], gv[8];
          linear::unpack_bf16(vo, yv);
          linear::unpack_bf16(l2::ld_kv<l2::Evict::first>(hp, pf), hv);
          load_f8(args.gate.table + std::size_t(mod) * args.gate.stride + dst_col, gv);
#pragma unroll
          for (int j = 0; j < 8; ++j) hv[j] = fmaf(yv[j], gv[j], hv[j]);
          const uint4 out_u = detail::pack8_bf16(hv);
          l2::store_f32x4_cs(reinterpret_cast<float*>(hp), *reinterpret_cast<const float4*>(&out_u));
        } else {
          __nv_bfloat16* yp = args.y + std::size_t(g_row) * args.ldy + dst_col;
          float yv[8], dv[8];
          linear::unpack_bf16(l2::ld_kv<l2::Evict::first>(yp, pf), yv);
          linear::unpack_bf16(vo, dv);
#pragma unroll
          for (int j = 0; j < 8; ++j) yv[j] += dv[j];
          const uint4 out_u = detail::pack8_bf16(yv);
          l2::store_f32x4_cs(reinterpret_cast<float*>(yp), *reinterpret_cast<const float4*>(&out_u));
        }
      } else {
        const __nv_bfloat16* sp = smem.out + r_loc * kOutLD + c_loc;
        const int lim = min(8, args.N - g_col);
        for (int j = 0; j < lim; ++j) {
          const float dv = __bfloat162float(sp[j]);
          if constexpr (Gated) {
            __nv_bfloat16& dst = args.gate.h[std::size_t(args.gate.begin + g_row) * args.ldy + dst_col + j];
            const float gval = args.gate.table[std::size_t(mod) * args.gate.stride + dst_col + j];
            dst = __float2bfloat16_rn(fmaf(dv, gval, __bfloat162float(dst)));
          } else {
            __nv_bfloat16& dst = args.y[std::size_t(g_row) * args.ldy + dst_col + j];
            dst = __float2bfloat16_rn(__bfloat162float(dst) + dv);
          }
        }
      }
    }
    if (half_m == 0) __syncthreads();
  }
}

void apply_factor(const Factors& f, const __nv_bfloat16* x, int m, int cols, __nv_bfloat16* y, std::int64_t ldy,
                  float beta, const linear::Gate* gate, int gate_row, __nv_bfloat16* mid_buf, void* blas_ws,
                  cudaStream_t stream) {
  if (!f.a || !f.b) throw std::runtime_error("lora branch: null factor pointer");
  if (f.out_rows <= 0) throw std::runtime_error("lora branch: factor out_rows must be positive");
  if (f.row_offset < 0 || std::int64_t(f.row_offset) + f.out_rows > ldy)
    throw std::out_of_range("lora branch: factor row slice exceeds output width");
  if (f.rank == 1 && (cols % 8 == 0) && (f.row_offset % 8 == 0) && (f.out_rows % 8 == 0) && (ldy % 8 == 0)) {
    rank1_dot_kernel<<<blocks_for(std::size_t(m) * 32, 256), 256, 0, stream>>>(x, f.a, mid_buf, m, cols);
    CUDA_CHECK(cudaGetLastError());
    const unsigned blocks = blocks_for(std::size_t(m) * (f.out_rows >> 3), 256);
    if (gate)
      rank1_outer_kernel<true, true><<<blocks, 256, 0, stream>>>(
          mid_buf, f.b, reinterpret_cast<uint4*>(gate->h), gate->table, gate->stride, gate->ranges, gate->count,
          gate->row_mod, gate_row, m, f.out_rows, f.row_offset, int(ldy), f.scale);
    else if (beta != 0.f)
      rank1_outer_kernel<true, false><<<blocks, 256, 0, stream>>>(
          mid_buf, f.b, reinterpret_cast<uint4*>(y), nullptr, 0, nullptr, 0, nullptr, 0, m, f.out_rows, f.row_offset,
          int(ldy), f.scale);
    else
      rank1_outer_kernel<false, false><<<blocks, 256, 0, stream>>>(
          mid_buf, f.b, reinterpret_cast<uint4*>(y), nullptr, 0, nullptr, 0, nullptr, 0, m, f.out_rows, f.row_offset,
          int(ldy), f.scale);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  detail::bf16_gemm(x, f.a, mid_buf, m, f.rank, cols, cols, f.rank, 1.f, 0.f, blas_ws, detail::kBlasWsBytes, stream);
  detail::bf16_gemm(mid_buf, f.b, y + f.row_offset, m, f.out_rows, f.rank, f.rank, ldy, f.scale, beta, blas_ws,
                    detail::kBlasWsBytes, stream);
}

struct BranchLayout {
  int max_rank = 0;
  int total_rank = 0;
  int active_count = 0;
  int max_end = 0;
  int ldy = 0;
  bool any_sliced = false;
  bool all_rank1 = false;
  bool direct_gate_rank1 = false;
  bool fast_tc = false;
  bool need_delta = false;
  std::size_t per_row_elems = 0;
  std::size_t act_bytes = 0;
  std::size_t mid_bytes = 0;
};

BranchLayout plan(std::span<const Factors> factors, int rows, int cols, linear::Input input, bool gated, int out_cols) {
  BranchLayout l{};
  if (factors.empty() || rows <= 0) return l;
  bool all_r8 = (cols > 0 && cols % 8 == 0);
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    if (f.row_offset < 0 || f.out_rows <= 0) throw std::invalid_argument("lora branch: invalid factor row slice");
    l.max_rank = std::max(l.max_rank, f.rank);
    l.total_rank += f.rank;
    l.active_count++;
    l.max_end = std::max(l.max_end, f.row_offset + f.out_rows);
    if (f.rank % 8 != 0) all_r8 = false;
  }
  if (l.max_rank <= 0) return l;
  if (out_cols > 0 && l.max_end > out_cols)
    throw std::out_of_range("lora branch: factor row slice exceeds out_cols");
  l.ldy = out_cols > 0 ? out_cols : l.max_end;
  l.all_rank1 = (cols > 0 && cols % 8 == 0 && l.ldy > 0 && l.ldy % 8 == 0);
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    if (f.row_offset != 0 || f.out_rows != l.ldy) l.any_sliced = true;
    if (f.rank != 1 || (f.row_offset % 8 != 0) || (f.out_rows % 8 != 0)) l.all_rank1 = false;
  }
  l.fast_tc = all_r8 && l.active_count <= kMaxBatchedFactors && l.total_rank <= 128;
  if (l.fast_tc) {
    l.mid_bytes = round_up(std::size_t(rows) * std::size_t(l.total_rank) * sizeof(__nv_bfloat16), detail::kAlign);
    return l;
  }
  const bool is_swiglu = (input == linear::Input::swiglu);
  l.direct_gate_rank1 = (gated && l.all_rank1);
  l.need_delta = (gated && !l.direct_gate_rank1);
  l.per_row_elems = (is_swiglu ? std::size_t(cols) : 0) + (l.need_delta ? std::size_t(l.ldy) : 0);
  l.act_bytes = l.per_row_elems > 0
                    ? round_up(std::size_t(std::min(rows, kSwigluStrip)) * l.per_row_elems * sizeof(__nv_bfloat16),
                               detail::kAlign)
                    : 0;
  l.mid_bytes = round_up(std::size_t(std::min(rows, kPlainStrip)) * std::size_t(l.max_rank) * sizeof(__nv_bfloat16),
                         detail::kAlign);
  return l;
}

void run_branch_fast(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                     __nv_bfloat16* y, const linear::Gate* gate, const BranchLayout& l, __nv_bfloat16* mid,
                     cudaStream_t stream) {
  const Factors* active[kMaxBatchedFactors]{};
  int count = 0;
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    if (!f.a || !f.b) throw std::runtime_error("lora branch: null factor pointer");
    if (f.row_offset < 0 || std::int64_t(f.row_offset) + f.out_rows > l.ldy)
      throw std::out_of_range("lora branch: factor row slice exceeds output width");
    active[count++] = &f;
  }

  int group_size[kMaxBatchedFactors]{};
  for (int i = 0; i < count; ++i) {
    int g = 0;
    for (int j = 0; j < count; ++j)
      if (active[j]->row_offset == active[i]->row_offset && active[j]->out_rows == active[i]->out_rows) ++g;
    group_size[i] = g;
  }

  DownArgs dargs{};
  dargs.x = x;
  dargs.count = count;
  dargs.M = rows;
  dargs.K = cols;
  dargs.R_tot = l.total_rank;
  dargs.packed_mid = true;
  int r_off = 0;
  for (int i = 0; i < count; ++i) {
    dargs.a[i] = active[i]->a;
    dargs.dst[i] = mid;
    dargs.scale[i] = (group_size[i] > 1) ? active[i]->scale : 1.f;
    dargs.rank[i] = active[i]->rank;
    dargs.r_off[i] = r_off;
    r_off += active[i]->rank;
  }
  for (int i = count; i < kMaxBatchedFactors; ++i) dargs.r_off[i] = l.total_rank;

  const bool pdl_on = device_supports_pdl();
  const dim3 dgrid(div_up(rows, 64), 1, 1);
  const dim3 dblk(256, 1, 1);
  const bool is_swiglu = (input == linear::Input::swiglu);
  auto launch_down = [&]<bool Swiglu, int MaxN>() {
    CUDA_CHECK(kernels::pdl_launch(lora_down_multi_kernel<Swiglu, MaxN>, dgrid, dblk, 0, stream, pdl_on, dargs));
  };
  if (l.total_rank <= 64) {
    if (is_swiglu) launch_down.template operator()<true, 64>();
    else launch_down.template operator()<false, 64>();
  } else {
    if (is_swiglu) launch_down.template operator()<true, 128>();
    else launch_down.template operator()<false, 128>();
  }

  bool done[kMaxBatchedFactors]{};
  for (int i = 0; i < count; ++i) {
    if (done[i]) continue;
    UpArgs uargs{};
    uargs.mid = mid;
    uargs.M = rows;
    uargs.N = active[i]->out_rows;
    uargs.R_tot = l.total_rank;
    uargs.row_offset = active[i]->row_offset;
    uargs.ldy = l.ldy;
    uargs.scale = (group_size[i] > 1) ? 1.f : active[i]->scale;
    uargs.y = y;
    if (gate) uargs.gate = *gate;
    int gc = 0;
    for (int j = i; j < count; ++j) {
      if (active[j]->row_offset != uargs.row_offset || active[j]->out_rows != uargs.N) continue;
      done[j] = true;
      uargs.b[gc] = active[j]->b;
      uargs.rank[gc] = active[j]->rank;
      uargs.r_off[gc] = dargs.r_off[j];
      ++gc;
    }
    uargs.count = gc;
    const dim3 ugrid(div_up(uargs.N, 128), div_up(rows, 128), 1);
    const dim3 ublk(256, 1, 1);
    if (gate) CUDA_CHECK(kernels::pdl_launch(lora_up_epilogue_kernel<true>, ugrid, ublk, 0, stream, pdl_on, uargs));
    else CUDA_CHECK(kernels::pdl_launch(lora_up_epilogue_kernel<false>, ugrid, ublk, 0, stream, pdl_on, uargs));
  }
}

void run_branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                __nv_bfloat16* y, const linear::Gate* gate, void* scratch, cudaStream_t stream, int out_cols) {
  const BranchLayout l = plan(factors, rows, cols, input, gate != nullptr, out_cols);
  if (l.max_rank <= 0) return;
  if (!scratch) throw std::runtime_error("lora branch: scratch buffer is null");
  const bool is_swiglu = (input == linear::Input::swiglu);
  if (is_swiglu && cols % 8 != 0) throw std::runtime_error("lora branch: swiglu cols must be divisible by 8");

  auto* base = static_cast<std::byte*>(scratch);
  if (l.fast_tc) {
    run_branch_fast(factors, input, x, rows, cols, y, gate, l, reinterpret_cast<__nv_bfloat16*>(base), stream);
    return;
  }

  auto* act = reinterpret_cast<__nv_bfloat16*>(base);
  auto* mid = reinterpret_cast<__nv_bfloat16*>(base + l.act_bytes);
  void* blas_ws = base + l.act_bytes + l.mid_bytes;

  const bool direct_gate_rank1 = l.direct_gate_rank1;
  const bool need_delta = l.need_delta;
  const int ldy = l.ldy;
  const int strip = l.per_row_elems > 0
                        ? std::min({rows, kPlainStrip, std::max(1, int(l.act_bytes / (l.per_row_elems * sizeof(__nv_bfloat16))))})
                        : std::min(rows, kPlainStrip);

  for (int r0 = 0; r0 < rows; r0 += strip) {
    const int m = std::min(strip, rows - r0);
    const __nv_bfloat16* in = x + std::size_t(r0) * cols;
    if (is_swiglu) { swiglu_strip(x, r0, m, cols, act, stream); in = act; }
    __nv_bfloat16* delta = is_swiglu ? (act + std::size_t(m) * cols) : act;
    if (need_delta && l.any_sliced)
      CUDA_CHECK(cudaMemsetAsync(delta, 0, std::size_t(m) * std::size_t(ldy) * sizeof(__nv_bfloat16), stream));
    bool first = true;
    for (const Factors& f : factors) {
      if (f.rank <= 0 || f.scale == 0.f) continue;
      if (direct_gate_rank1)
        apply_factor(f, in, m, cols, nullptr, ldy, 1.f, gate, gate->begin + r0, mid, blas_ws, stream);
      else if (need_delta)
        apply_factor(f, in, m, cols, delta, ldy, (l.any_sliced || !first) ? 1.f : 0.f, nullptr, 0, mid, blas_ws, stream);
      else
        apply_factor(f, in, m, cols, y + std::size_t(r0) * std::size_t(ldy), ldy, 1.f, nullptr, 0, mid, blas_ws, stream);
      first = false;
    }
    if (need_delta && !first) gate_slice(*gate, delta, gate->begin + r0, m, ldy, stream);
  }
}

}

void norm_slice(const linear::Norm& norm, __nv_bfloat16* h, int row_begin, int row_count, int width,
                __nv_bfloat16* out, cudaStream_t stream) {
  if (row_count <= 0) return;
  const int grid = std::min(1024, std::max(1, div_up(row_count, kNormThreads / kWarp)));
  auto launch = [&]<bool Res>() {
    norm_slice_kernel<Res><<<grid, kNormThreads, 0, stream>>>(
        reinterpret_cast<uint4*>(h), Res ? reinterpret_cast<const uint4*>(norm.residual->y) : nullptr,
        Res ? norm.residual->gate : nullptr, reinterpret_cast<const uint4*>(norm.weight), norm.eps, norm.shift,
        norm.scale, norm.stride, norm.ranges, norm.count, norm.row_mod, row_begin, row_count, width,
        reinterpret_cast<uint4*>(out));
  };
  if (norm.residual) launch.template operator()<true>(); else launch.template operator()<false>();
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream) {
  if (row_count <= 0) return;
  swiglu_strip_kernel<<<blocks_for(std::size_t(row_count) * (std::size_t(cols) / 8), 256), 256, 0, stream>>>(
      fc1, row_begin, row_count, cols, out);
  CUDA_CHECK(cudaGetLastError());
}

void gate_slice(const linear::Gate& gate, const __nv_bfloat16* delta, int row_begin, int row_count, int width,
                cudaStream_t stream) {
  if (row_count <= 0) return;
  gate_slice_kernel<<<blocks_for(std::size_t(row_count) * (std::size_t(width) >> 3), 256), 256, 0, stream>>>(
      reinterpret_cast<uint4*>(gate.h), reinterpret_cast<const uint4*>(delta), gate.table, gate.stride, gate.ranges,
      gate.count, gate.row_mod, row_begin, row_count, width);
  CUDA_CHECK(cudaGetLastError());
}

namespace detail {

void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_bytes,
               cudaStream_t stream) {
  if (m == 0 || n == 0 || k == 0) return;
  const bool aligned16 = ((k * 2) % 16 == 0) && ((ldx * 2) % 16 == 0) && ((ldy * 2) % 16 == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(y) % 16) == 0);
  const linear::DenseGemm g{
      .w = w, .x = x, .y = y, .m = m, .n = n, .k = k,
      .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
      .ldx = ldx, .ldy = ldy, .alpha = alpha, .beta = beta,
      .min_align = aligned16 ? 16u : 2u, .workspace = ws, .workspace_bytes = ws_bytes,
  };
  constexpr int tile = 128;
  if (kernels::device_cc() == 75 && aligned16 && ldx == k && ldy <= INT_MAX && n % 2 == 0 && div_up(n, tile) <= 65535 &&
      reinterpret_cast<std::uintptr_t>(x) % 16 == 0 && reinterpret_cast<std::uintptr_t>(w) % 16 == 0) {
    DownArgs args{};
    args.x = x;
    args.a[0] = w;
    args.dst[0] = y;
    args.rank[0] = int(ldy);
    args.scale[0] = alpha;
    args.beta = beta;
    args.M = m;
    args.K = k;
    args.R_tot = n;
    lora_down_multi_kernel<false, tile, true><<<dim3(div_up(m, 64), div_up(n, tile)), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (linear::try_dense_gemm(g, stream)) return;
  perf::state().note("lora_scalar_gemm", "cublasLt heuristic missed; scalar small_gemm_bf16_kernel");
  small_gemm_bf16_kernel<<<blocks_for(std::size_t(m) * n, 256), 256, 0, stream>>>(x, w, y, m, n, k, ldx, ldy, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows, int cols, linear::Input input,
                                 bool gated, int out_cols) {
  const BranchLayout l = plan(factors, rows, cols, input, gated, out_cols);
  if (l.max_rank <= 0) return 0;
  return l.fast_tc ? l.mid_bytes : (l.act_bytes + l.mid_bytes + detail::kBlasWsBytes);
}

std::size_t down_scratch_bytes(std::span<const Factors> factors, int rows) {
  if (factors.empty() || rows <= 0) return 0;
  const std::size_t mid_bytes = detail::mid_bytes_for(factors, rows);
  return mid_bytes > 0 ? (mid_bytes + detail::kBlasWsBytes) : 0;
}

int branch_down(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                void* scratch, linear::SwiGLUBranch* out, int max_out, cudaStream_t stream) {
  if (factors.empty() || rows <= 0) return 0;
  const std::size_t total_mid = detail::mid_bytes_for(factors, rows);
  if (total_mid == 0) return 0;
  auto* base = static_cast<std::byte*>(scratch);
  void* blas_ws = base + total_mid;

  DownArgs dargs{};
  dargs.x = x;
  dargs.M = rows;
  dargs.K = cols;
  dargs.packed_mid = false;
  bool fast_down = (cols > 0 && cols % 8 == 0);
  std::size_t off = 0;
  int count = 0, r_tot = 0;
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    if (f.row_offset != 0)
      throw std::invalid_argument("lora branch_down: sliced factor (row_offset != 0) is not supported");
    if (count >= max_out) throw std::runtime_error("lora branch_down: factor count exceeds limit");
    auto* mid = reinterpret_cast<__nv_bfloat16*>(base + off);
    off += round_up(std::size_t(rows) * std::size_t(f.rank) * sizeof(__nv_bfloat16), detail::kAlign);
    out[count] = {.mid = mid, .up = f.b, .rank = f.rank};
    if (count < kMaxBatchedFactors && (f.rank % 8 == 0)) {
      dargs.a[count] = f.a;
      dargs.dst[count] = mid;
      dargs.scale[count] = f.scale;
      dargs.rank[count] = f.rank;
      dargs.r_off[count] = r_tot;
      r_tot += f.rank;
    } else {
      fast_down = false;
    }
    ++count;
  }
  if (fast_down && count > 0 && count <= kMaxBatchedFactors && r_tot <= 128) {
    dargs.count = count;
    dargs.R_tot = r_tot;
    for (int i = count; i < kMaxBatchedFactors; ++i) dargs.r_off[i] = r_tot;
    const bool pdl_on = device_supports_pdl();
    const dim3 dgrid(div_up(rows, 64), 1, 1);
    const dim3 dblk(256, 1, 1);
    if (r_tot <= 64)
      CUDA_CHECK(kernels::pdl_launch(lora_down_multi_kernel<false, 64>, dgrid, dblk, 0, stream, pdl_on, dargs));
    else
      CUDA_CHECK(kernels::pdl_launch(lora_down_multi_kernel<false, 128>, dgrid, dblk, 0, stream, pdl_on, dargs));
    return count;
  }

  int idx = 0;
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    detail::bf16_gemm(x, f.a, const_cast<__nv_bfloat16*>(out[idx].mid), rows, f.rank, cols, cols, f.rank, f.scale, 0.f,
                      blas_ws, detail::kBlasWsBytes, stream);
    ++idx;
  }
  return count;
}

void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream, int out_cols) {
  run_branch(factors, input, x, rows, cols, y, nullptr, scratch, stream, out_cols);
}

void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream, int out_cols) {
  run_branch(factors, input, x, rows, cols, nullptr, &gate, scratch, stream, out_cols);
}

}


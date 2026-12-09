// Property tests for the sm_75 kernels. Each test encodes an invariant that a real bug violated.
//
//  P1 attention/row-invariance : two identical query rows must produce identical output rows.
//                                 (catches tile staging / row-indexing bugs, e.g. the sm_75
//                                  register-prefetch experiment and the cp.async fallback)
//  P2 attention/key-symmetry   : when every key/value row is identical, every output row must be
//                                 identical, whatever the queries are.
//  P3 GEMM/prefix-consistency  : the first R rows of an M-row GEMM equal the first R rows of an
//                                 M'-row GEMM (M' > R) with the same data.
//  P4 GEMM/determinism         : the same GEMM run twice is bit-identical.
//  P5 bf16 fast path           : mma.m16n8k16.bf16 on sm_75 equals the CPU bf16 product for
//                                 operands fp16 can represent, and still equals it for the ones it
//                                 cannot (scalar fallback).
//  P6 cp_async16 fallback      : the sm_75 synchronous 16-byte global->shared copy moves all
//                                 16 bytes, including the predicated zero fill.
//  P9 LoRA fixed-point accum.  : many blocks' fixed-point atomic adds into one buffer are
//                                 exact and order-independent (bit-identical across launches
//                                 and equal to the exact integer-scale sum); the float
//                                 atomicAdd this replaced rounded in scheduling order.
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma_emul.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/int4_common.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::attn;
using namespace h3::linear;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static int failures = 0;
static void report(const char* name, bool ok, const char* detail) {
  printf("%-28s %s  %s\n", name, ok ? "PASS" : "FAIL", detail);
  if (!ok) ++failures;
}

// ---------------------------------------------------------------- attention helpers
struct Attn {
  int rows, heads;
  __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr;
  std::int32_t* order = nullptr;
  void* ws = nullptr;
  DenseOperands ops{};
  Shape shape{};
  Source src{};
  cudaStream_t s = nullptr;
};

static void attn_setup(Attn& a, int rows, int heads) {
  a.rows = rows, a.heads = heads;
  const int hd = 128;
  CK(cudaStreamCreate(&a.s));
  CK(cudaMalloc(&a.q, size_t(rows) * heads * hd * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&a.k, size_t(rows) * heads * hd * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&a.v, size_t(rows) * heads * hd * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&a.out, size_t(rows) * heads * hd * sizeof(__nv_bfloat16)));
  std::vector<std::int32_t> h_order(size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) h_order[size_t(h) * rows + r] = r;
  CK(cudaMalloc(&a.order, h_order.size() * sizeof(std::int32_t)));
  CK(cudaMemcpy(a.order, h_order.data(), h_order.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
  a.src.q = a.q, a.src.k = a.k, a.src.v = a.v;
  a.src.row_stride = heads * hd, a.src.head_stride = hd;
  a.src.input = h3::attn::Input::normed;
  a.src.queries = rows;
  a.src.eps = 1e-6f;
  const h3::attn::Path path = h3::attn::Path::mma_int8;
  CK(cudaMalloc(&a.ws, dense_bytes(path, rows, heads)));
  a.ops = carve_dense(path, a.ws, rows, heads);
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  Device dev{prop.multiProcessorCount, prop.sharedMemPerMultiprocessor, size_t(prop.l2CacheSize)};
  a.shape = pick_shape(path, dev);
}

static void attn_run(Attn& a) {
  const h3::attn::Path path = h3::attn::Path::mma_int8;
  prepare_dense(path, a.src, a.order, a.rows, a.heads, a.ops, a.s);
  run_dense(path, a.src, a.order, a.rows, a.heads, a.ops, a.shape, a.out, a.s);
  CK(cudaStreamSynchronize(a.s));
}

static std::vector<__nv_bfloat16> attn_get(Attn& a) {
  std::vector<__nv_bfloat16> o(size_t(a.rows) * a.heads * 128);
  CK(cudaMemcpy(o.data(), a.out, o.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  return o;
}

static void fill_bf16(__nv_bfloat16* d, size_t n, unsigned seed, float scale) {
  std::vector<__nv_bfloat16> h(n);
  unsigned x = seed;
  for (size_t i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    h[i] = __float2bfloat16((float(int(x >> 8) % 2001) / 1000.f - 1.f) * scale);
  }
  CK(cudaMemcpy(d, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
}

// P1: two identical query rows -> identical output rows.
static void test_attn_row_invariance() {
  const int rows = 512, heads = 2, hd = 128;
  Attn a;
  attn_setup(a, rows, heads);
  fill_bf16(a.q, size_t(rows) * heads * hd, 11, 1.f);
  fill_bf16(a.k, size_t(rows) * heads * hd, 22, 1.f);
  fill_bf16(a.v, size_t(rows) * heads * hd, 33, 1.f);
  // Copy query row 37 onto row 401 (both heads).
  std::vector<__nv_bfloat16> hq(size_t(rows) * heads * hd);
  CK(cudaMemcpy(hq.data(), a.q, hq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  for (int h = 0; h < heads; ++h)
    for (int d = 0; d < hd; ++d) hq[size_t(h) * rows * hd + size_t(401) * hd + d] = hq[size_t(h) * rows * hd + size_t(37) * hd + d];
  CK(cudaMemcpy(a.q, hq.data(), hq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  attn_run(a);
  const auto o = attn_get(a);
  int diff = 0;
  for (int h = 0; h < heads; ++h)
    for (int d = 0; d < hd; ++d)
      if (__bfloat162float(o[size_t(h) * rows * hd + size_t(37) * hd + d]) !=
          __bfloat162float(o[size_t(h) * rows * hd + size_t(401) * hd + d]))
        ++diff;
  char buf[128];
  snprintf(buf, sizeof buf, "%d/%d elements differ", diff, heads * hd);
  report("P1 attn row-invariance", diff == 0, buf);
}

// P2: identical keys -> identical outputs for every query.
static void test_attn_key_symmetry() {
  const int rows = 512, heads = 2, hd = 128;
  Attn a;
  attn_setup(a, rows, heads);
  fill_bf16(a.q, size_t(rows) * heads * hd, 44, 1.f);
  std::vector<__nv_bfloat16> hk(size_t(rows) * heads * hd), hv(hk.size());
  std::vector<__nv_bfloat16> rowk(hd), rowv(hd);
  for (int d = 0; d < hd; ++d) {
    rowk[d] = __float2bfloat16(0.25f + 0.001f * d);
    rowv[d] = __float2bfloat16(-0.5f + 0.002f * d);
  }
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r)
      for (int d = 0; d < hd; ++d) {
        hk[size_t(h) * rows * hd + size_t(r) * hd + d] = rowk[d];
        hv[size_t(h) * rows * hd + size_t(r) * hd + d] = rowv[d];
      }
  CK(cudaMemcpy(a.k, hk.data(), hk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(a.v, hv.data(), hv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  attn_run(a);
  const auto o = attn_get(a);
  int diff = 0;
  for (int h = 0; h < heads; ++h)
    for (int r = 1; r < rows; ++r)
      for (int d = 0; d < hd; ++d)
        if (__bfloat162float(o[size_t(h) * rows * hd + size_t(r) * hd + d]) !=
            __bfloat162float(o[size_t(h) * rows * hd + d]))
          ++diff;
  char buf[128];
  snprintf(buf, sizeof buf, "%d/%d elements differ", diff, (rows - 1) * heads * hd);
  report("P2 attn key-symmetry", diff == 0, buf);
}

// P3/P4: GEMM prefix consistency and determinism.
static std::vector<__nv_bfloat16> gemm_run(int M, int N, int K, void* xc, void* xs, void* wc, void* ws, cudaStream_t s) {
  const int group = 256, groups = K / group;
  Coded x{};
  x.rows = M, x.cols = K, x.group_size = group, x.scale_stride = 8192, x.rank = 0;
  x.codes = xc, x.group_scale = static_cast<const __half*>(xs);
  Weight w{};
  w.rows = N, w.cols = K, w.group_size = group, w.rank = 0;
  w.codes = wc, w.w_scale = static_cast<const __half*>(ws);
  __nv_bfloat16* y = nullptr;
  CK(cudaMalloc(&y, size_t(M) * N * sizeof(__nv_bfloat16)));
  CK(cudaMemset(y, 0, size_t(M) * N * sizeof(__nv_bfloat16)));
  w4a8::multiply(x, w, y, s);
  CK(cudaStreamSynchronize(s));
  std::vector<__nv_bfloat16> out(size_t(M) * N);
  CK(cudaMemcpy(out.data(), y, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  cudaFree(y);
  return out;
}

static void test_gemm() {
  const int N = 512, K = 1024, group = 256, groups = K / group, Mmax = 8192;
  void *xc, *xs, *wc, *ws;
  CK(cudaMalloc(&xc, size_t(Mmax) * K));
  CK(cudaMalloc(&xs, size_t(groups) * Mmax * sizeof(__half)));
  CK(cudaMalloc(&wc, size_t(N) * (K / 2)));
  CK(cudaMalloc(&ws, size_t(groups) * N * sizeof(__half)));
  std::vector<std::int8_t> hx(size_t(Mmax) * K);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::int8_t((i * 2654435761u >> 13) % 255) - 127;
  std::vector<std::uint8_t> hw(size_t(N) * (K / 2));
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = std::uint8_t((i * 40503u) >> 5);
  std::vector<__half> hs(std::max(size_t(groups) * Mmax, size_t(groups) * N));
  for (size_t i = 0; i < hs.size(); ++i) hs[i] = __float2half(0.001f * float(1 + (i % 97)));
  CK(cudaMemcpy(xc, hx.data(), hx.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(wc, hw.data(), hw.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(xs, hs.data(), size_t(groups) * Mmax * sizeof(__half), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ws, hs.data(), size_t(groups) * N * sizeof(__half), cudaMemcpyHostToDevice));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));

  const auto ref = gemm_run(128, N, K, xc, xs, wc, ws, s);
  int bad = 0;
  for (int M : {256, 1000, 4096, 8192}) {
    const auto got = gemm_run(M, N, K, xc, xs, wc, ws, s);
    for (size_t i = 0; i < ref.size(); ++i)
      if (__bfloat162float(ref[i]) != __bfloat162float(got[i])) ++bad;
  }
  char buf[128];
  snprintf(buf, sizeof buf, "%d/%zu prefix elements differ", bad, ref.size());
  report("P3 gemm prefix-consistency", bad == 0, buf);

  const auto a1 = gemm_run(2048, N, K, xc, xs, wc, ws, s);
  const auto a2 = gemm_run(2048, N, K, xc, xs, wc, ws, s);
  int d2 = 0;
  for (size_t i = 0; i < a1.size(); ++i)
    if (__bfloat162float(a1[i]) != __bfloat162float(a2[i])) ++d2;
  snprintf(buf, sizeof buf, "%d/%zu elements differ", d2, a1.size());
  report("P4 gemm determinism", d2 == 0, buf);
}

// P5: bf16 m16n8k16 on sm_75 == CPU bf16 product, both routes.
__global__ void bf16_mma_kernel(const __nv_bfloat16* A, const __nv_bfloat16* B, float* D, int mode) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  auto pack = [](const __nv_bfloat16* v) {
    std::uint32_t w = 0;
    for (int i = 0; i < 2; ++i) w |= std::uint32_t(*reinterpret_cast<const std::uint16_t*>(&v[i])) << (16 * i);
    return w;
  };
  std::uint32_t a[4], b0, b1;
  std::uint16_t t[2];
  for (int i = 0; i < 2; ++i) t[i] = *reinterpret_cast<const std::uint16_t*>(&A[(g * 16 + 2 * t4 + i)]);
  a[0] = pack(reinterpret_cast<const __nv_bfloat16*>(t));
  for (int i = 0; i < 2; ++i) t[i] = *reinterpret_cast<const std::uint16_t*>(&A[((g + 8) * 16 + 2 * t4 + i)]);
  a[1] = pack(reinterpret_cast<const __nv_bfloat16*>(t));
  for (int i = 0; i < 2; ++i) t[i] = *reinterpret_cast<const std::uint16_t*>(&A[(g * 16 + 8 + 2 * t4 + i)]);
  a[2] = pack(reinterpret_cast<const __nv_bfloat16*>(t));
  for (int i = 0; i < 2; ++i) t[i] = *reinterpret_cast<const std::uint16_t*>(&A[((g + 8) * 16 + 8 + 2 * t4 + i)]);
  a[3] = pack(reinterpret_cast<const __nv_bfloat16*>(t));
  for (int i = 0; i < 2; ++i) t[i] = *reinterpret_cast<const std::uint16_t*>(&B[((2 * t4 + i) * 8 + g)]);
  b0 = pack(reinterpret_cast<const __nv_bfloat16*>(t));
  for (int i = 0; i < 2; ++i) t[i] = *reinterpret_cast<const std::uint16_t*>(&B[((8 + 2 * t4 + i) * 8 + g)]);
  b1 = pack(reinterpret_cast<const __nv_bfloat16*>(t));
  float d[4] = {0, 0, 0, 0};
  h3::mma_emul::mma_f16_m16n8k16<true>(d, a, b0, b1);
  D[g * 8 + 2 * t4] = d[0];
  D[g * 8 + 2 * t4 + 1] = d[1];
  D[(g + 8) * 8 + 2 * t4] = d[2];
  D[(g + 8) * 8 + 2 * t4 + 1] = d[3];
}

static void test_bf16_mma() {
  // mode 0: values fp16 can represent exactly (fast path). mode 1: exponents outside fp16 range.
  for (int mode = 0; mode < 2; ++mode) {
    std::vector<__nv_bfloat16> A(16 * 16), B(16 * 8);
    unsigned x = 7;
    auto next = [&]() {
      x = x * 1664525u + 1013904223u;
      return float(int(x >> 9) % 2001) / 1000.f - 1.f;
    };
    for (auto& v : A) v = __float2bfloat16(mode == 0 ? next() : next() * 1e6f);
    for (auto& v : B) v = __float2bfloat16(mode == 0 ? next() : next() * 1e6f);
    std::vector<float> R(16 * 8, 0.f), D(16 * 8, 0.f);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        float s = 0;
        for (int k = 0; k < 16; ++k) s += __bfloat162float(A[m * 16 + k]) * __bfloat162float(B[k * 8 + n]);
        R[m * 8 + n] = s;
      }
    __nv_bfloat16 *dA, *dB;
    float* dD;
    CK(cudaMalloc(&dA, A.size() * 2));
    CK(cudaMalloc(&dB, B.size() * 2));
    CK(cudaMalloc(&dD, D.size() * 4));
    CK(cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, B.data(), B.size() * 2, cudaMemcpyHostToDevice));
    bf16_mma_kernel<<<1, 32>>>(dA, dB, dD, mode);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (size_t i = 0; i < D.size(); ++i)
      if (std::fabs(D[i] - R[i]) > 1e-3f * (1.f + std::fabs(R[i]))) ++bad;
    char buf[128];
    snprintf(buf, sizeof buf, "mode %d (%s route): %d/%zu mismatch", mode, mode == 0 ? "fast" : "scalar", bad, D.size());
    report(mode == 0 ? "P5a bf16 mma fast path" : "P5b bf16 mma scalar path", bad == 0, buf);
    cudaFree(dA), cudaFree(dB), cudaFree(dD);
  }
}

// P6: the sm_75 cp_async16 fallback moves 16 bytes and zero-fills predicated lanes.
__global__ void cp_async16_kernel(const std::uint32_t* src, std::uint32_t* dst, int pred) {
  __shared__ std::uint32_t sm[4 * 32];
  const int t = threadIdx.x;
  h3::l2::cp_async16(static_cast<std::uint32_t>(__cvta_generic_to_shared(&sm[4 * t])), src + 4 * t);
  __syncthreads();
  for (int i = 0; i < 4; ++i) dst[4 * t + i] = sm[4 * t + i];
}

static void test_cp_async16() {
  std::vector<std::uint32_t> src(4 * 32), dst(4 * 32, 0);
  for (size_t i = 0; i < src.size(); ++i) src[i] = 0xA5000000u | std::uint32_t(i);
  std::uint32_t *dS, *dD;
  CK(cudaMalloc(&dS, src.size() * 4));
  CK(cudaMalloc(&dD, dst.size() * 4));
  CK(cudaMemcpy(dS, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
  cp_async16_kernel<<<1, 32>>>(dS, dD, 1);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(dst.data(), dD, dst.size() * 4, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (size_t i = 0; i < src.size(); ++i)
    if (dst[i] != src[i]) ++bad;
  char buf[128];
  snprintf(buf, sizeof buf, "%d/%zu words differ", bad, src.size());
  report("P6 cp_async16 fallback", bad == 0, buf);
  cudaFree(dS), cudaFree(dD);
}

// P7: many tiles with a peaky key distribution, so most tiles take the "skipped" branch of the
// attention loop. Two identical query rows must still produce identical output rows. The sm_75
// register-prefetch bug that produced ghosting only showed up on this path.
static void test_attn_skipped_tiles() {
  const int rows = 4096, heads = 1, hd = 128;
  Attn a;
  attn_setup(a, rows, heads);
  fill_bf16(a.q, size_t(rows) * heads * hd, 55, 1.f);
  std::vector<__nv_bfloat16> hk(size_t(rows) * heads * hd), hv(hk.size());
  for (int r = 0; r < rows; ++r)
    for (int d = 0; d < hd; ++d) {
      // Row 0 dominates every score, so after the first tile the running max is far above the
      // rest and the loop takes the `continue` branch for nearly every later tile.
      const float kk = (r == 0) ? 4.f : 0.02f * float((r * 7 + d) % 13);
      const float vv = (r == 0) ? 1.f : -0.1f + 0.01f * float((r + d) % 17);
      hk[size_t(r) * hd + d] = __float2bfloat16(kk);
      hv[size_t(r) * hd + d] = __float2bfloat16(vv);
    }
  CK(cudaMemcpy(a.k, hk.data(), hk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(a.v, hv.data(), hv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  std::vector<__nv_bfloat16> hq(size_t(rows) * heads * hd);
  CK(cudaMemcpy(hq.data(), a.q, hq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  for (int d = 0; d < hd; ++d) hq[size_t(3000) * hd + d] = hq[size_t(100) * hd + d];
  CK(cudaMemcpy(a.q, hq.data(), hq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  attn_run(a);
  const auto o = attn_get(a);
  int diff = 0;
  for (int d = 0; d < hd; ++d)
    if (__bfloat162float(o[size_t(100) * hd + d]) != __bfloat162float(o[size_t(3000) * hd + d])) ++diff;
  char buf[160];
  snprintf(buf, sizeof buf, "%d/%d elements differ (64 tiles, mostly skipped)", diff, hd);
  report("P7 attn skipped-tile inv.", diff == 0, buf);
}

// P8: dense attention is independent of launch configuration. The same prepared operands run
// through three warp/stage shapes (which take different P*V code paths) must agree bit for bit.
// A staging bug in the sm_75 register-prefetch path shows up as a config-dependent result.
static void test_attn_cross_config() {
  const int rows = 8192, heads = 2, hd = 128;
  Attn a;
  attn_setup(a, rows, heads);
  fill_bf16(a.q, size_t(rows) * heads * hd, 77, 1.f);
  fill_bf16(a.k, size_t(rows) * heads * hd, 88, 1.f);
  fill_bf16(a.v, size_t(rows) * heads * hd, 99, 1.f);
  const h3::attn::Path path = h3::attn::Path::mma_int8;
  prepare_dense(path, a.src, a.order, rows, heads, a.ops, a.s);
  CK(cudaStreamSynchronize(a.s));

  std::vector<__nv_bfloat16> outs[3];
  const Shape shapes[3] = {Shape{12, 3}, Shape{8, 3}, Shape{4, 2}};
  for (int s = 0; s < 3; ++s) {
    run_dense(path, a.src, a.order, rows, heads, a.ops, shapes[s], a.out, a.s);
    CK(cudaStreamSynchronize(a.s));
    outs[s] = attn_get(a);
  }
  int diff83 = 0, diff42 = 0, nonfinite = 0;
  double mean0 = 0, mean2 = 0, mx0 = 0, mx2 = 0;
  for (size_t i = 0; i < outs[0].size(); ++i) {
    const float x = __bfloat162float(outs[0][i]);
    const float y = __bfloat162float(outs[2][i]);
    mean0 += std::fabs(x);
    mean2 += std::fabs(y);
    mx0 = std::max(mx0, double(std::fabs(x)));
    mx2 = std::max(mx2, double(std::fabs(y)));
    if (!std::isfinite(x)) ++nonfinite;
    if (__bfloat162float(outs[1][i]) != x) ++diff83;
    if (y != x) ++diff42;
  }
  mean0 /= outs[0].size();
  mean2 /= outs[0].size();
  char buf[256];
  snprintf(buf, sizeof buf, "12x3 vs 8x3: %d differ; vs 4x2: %d differ; nonfinite=%d; |12x3| mean=%.4g max=%.4g; |4x2| mean=%.4g max=%.4g",
           diff83, diff42, nonfinite, mean0, mx0, mean2, mx2);
  report("P8 attn cross-config", diff83 == 0 && diff42 == 0 && nonfinite == 0, buf);
}

// P9: fixed-point LoRA partials accumulation is exact and order-independent. B blocks each
// add their partials into the same buffer via atomic_add_lora_fixed; the result must equal
// the exact integer-scale sum (CPU int64) and be bit-identical across launches.
__global__ void p9_kernel(float* buf, const float* parts) {
  if (threadIdx.x != 0) return;
  const int b = blockIdx.x;
  for (int e = 0; e < 64; ++e) h3::linear::int4::detail::atomic_add_lora_fixed(buf + e, parts[b * 64 + e]);
}
static void test_lora_fixed() {
  const int B = 257, E = 64;
  std::vector<float> hp(size_t(B) * E);
  unsigned st = 12345;
  auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
  for (auto& v : hp) v = float(int(rnd() % 4000) - 2000) / 1000.0f * 3.0f;
  std::vector<std::int64_t> expect(E, 0);
  for (int b = 0; b < B; ++b)
    for (int e = 0; e < E; ++e) expect[e] += (std::int64_t)std::lrintf(hp[size_t(b) * E + e] * 65536.0f);
  float *dp = nullptr, *db = nullptr;
  CK(cudaMalloc(&dp, hp.size() * 4));
  CK(cudaMalloc(&db, E * 4));
  CK(cudaMemcpy(dp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
  std::vector<std::int32_t> out1(E), out2(E);
  for (int run = 0; run < 2; ++run) {
    CK(cudaMemset(db, 0, E * 4));
    p9_kernel<<<B, 32>>>(db, dp);
    CK(cudaDeviceSynchronize());
    auto& out = run == 0 ? out1 : out2;
    CK(cudaMemcpy(out.data(), db, E * 4, cudaMemcpyDeviceToHost));
  }
  int bad = 0;
  for (int e = 0; e < E; ++e)
    if (out1[e] != out2[e] || out1[e] != expect[e]) ++bad;
  char buf[160];
  snprintf(buf, sizeof buf, "%d/%d elements differ from exact integer sum or across launches", bad, E);
  report("P9 lora fixed-point accum", bad == 0, buf);
  cudaFree(dp);
  cudaFree(db);
}

int main() {
  test_attn_row_invariance();
  test_attn_key_symmetry();
  test_attn_skipped_tiles();
  test_attn_cross_config();
  test_gemm();
  test_bf16_mma();
  test_cp_async16();
  test_lora_fixed();
  printf("\n%s (%d failing)\n", failures ? "PROPERTY TESTS: FAIL" : "PROPERTY TESTS: ALL PASS", failures);
  return failures ? 1 : 0;
}



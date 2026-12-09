// Back-to-back flake hunt at the exact test_det Phase E/C configs (29160 rows).
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/linear.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::linear;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static unsigned rng_state = 999;
static unsigned rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

__global__ void hash_chunks_kernel(const unsigned short* p, size_t n, uint64_t* out) {
  const size_t chunk = (n + gridDim.x - 1) / gridDim.x;
  const size_t begin = size_t(blockIdx.x) * chunk;
  const size_t want = begin + chunk;
  const size_t end = want < n ? want : n;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = begin; i < end; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  out[blockIdx.x] = h;
}
__global__ void hash_reduce_kernel(const uint64_t* chunks, int nch, uint64_t* out) {
  uint64_t h = 1469598103934665603ull;
  for (int i = 0; i < nch; ++i) {
    h ^= chunks[i];
    h *= 1099511628211ull;
  }
  *out = h;
}
static uint64_t* g_hash_chunks = nullptr;
static uint64_t* g_dh = nullptr;
static void enqueue_hash(const void* p, size_t bytes, uint64_t* slot, cudaStream_t st) {
  hash_chunks_kernel<<<1024, 1, 0, st>>>(reinterpret_cast<const unsigned short*>(p), bytes / 2, g_hash_chunks);
  hash_reduce_kernel<<<1, 1, 0, st>>>(g_hash_chunks, 1024, slot);
}
static int hash_distinct(const char* name, int n, cudaStream_t st) {
  CK(cudaStreamSynchronize(st));
  std::vector<uint64_t> hs(n);
  CK(cudaMemcpy(hs.data(), g_dh, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  int first_diff = -1, distinct = 0;
  for (int i = 0; i < n; ++i) {
    bool seen = false;
    for (int j = 0; j < i; ++j) seen = seen || hs[j] == hs[i];
    if (!seen) ++distinct;
    if (i > 0 && hs[i] != hs[0] && first_diff < 0) first_diff = i;
  }
  printf("  %-24s %d launches, %d distinct hashes%s\n", name, n, distinct, first_diff >= 0 ? "  <-- FLAKY" : "");
  if (first_diff >= 0) printf("    first diff at iter %d: %016x vs %016x\n", first_diff, hs[first_diff], hs[0]);
  return distinct > 1;
}

int main() {
  CK(cudaMalloc(&g_hash_chunks, 1024 * sizeof(uint64_t)));
  const int LN = 48;
  CK(cudaMalloc(&g_dh, LN * sizeof(uint64_t)));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  int failures = 0;

  {  // M1: multiply rank32 fc1 shape (test_det Phase E config), back-to-back
    printf("M1: multiply rank32 @29160 back-to-back\n");
    const int M = 29160, N = 28672, K = 5376, group = 256, groups = K / group, rank = 32;
    std::vector<std::int8_t> ha(size_t(M) * K);
    for (auto& v : ha) v = std::int8_t(int(rnd() % 255) - 127);
    std::vector<std::uint8_t> hwp(size_t(N) * (K / 2));
    for (auto& v : hwp) v = std::uint8_t(rnd() % 256);
    std::vector<__half> hsx(size_t(groups) * M), hsw(size_t(groups) * N);
    for (auto& v : hsx) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
    for (auto& v : hsw) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
    std::vector<__nv_bfloat16> hlt(size_t(M) * rank), hup(size_t(N) * rank);
    for (auto& v : hlt) v = __float2bfloat16_rn(float(int(rnd() % 2000) - 1000) / 500.0f);
    for (auto& v : hup) v = __float2bfloat16_rn(float(int(rnd() % 200) - 100) * 0.0005f);
    void *da, *dsx, *dw, *dsw, *dy1, *dlt, *dup;
    CK(cudaMalloc(&da, ha.size()));
    CK(cudaMalloc(&dsx, hsx.size() * 2));
    CK(cudaMalloc(&dw, hwp.size()));
    CK(cudaMalloc(&dsw, hsw.size() * 2));
    CK(cudaMalloc(&dy1, size_t(M) * N * 2));
    CK(cudaMalloc(&dlt, hlt.size() * 2));
    CK(cudaMalloc(&dup, hup.size() * 2));
    CK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsx, hsx.data(), hsx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hwp.data(), hwp.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsw, hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dlt, hlt.data(), hlt.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dup, hup.data(), hup.size() * 2, cudaMemcpyHostToDevice));
    Coded x{};
    x.rows = M, x.cols = K, x.group_size = group, x.scale_stride = M, x.rank = rank;
    x.codes = da, x.group_scale = static_cast<const __half*>(dsx);
    x.lora_t = static_cast<const __nv_bfloat16*>(dlt);
    Weight w{};
    w.rows = N, w.cols = K, w.group_size = group, w.rank = rank;
    w.codes = dw, w.w_scale = static_cast<const __half*>(dsw);
    w.lora_up = static_cast<const __nv_bfloat16*>(dup);
    for (int i = 0; i < LN; ++i) {
      w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy1), s);
      enqueue_hash(dy1, size_t(M) * N * 2, g_dh + i, s);
    }
    failures += hash_distinct("M1 multiply rank32", LN, s);
    {  // C2: lora_up=nullptr control (SVD stage skipped despite rank=32)
      Weight w2 = w;
      w2.lora_up = nullptr;
      for (int i = 0; i < LN; ++i) {
        w4a8::multiply(x, w2, static_cast<__nv_bfloat16*>(dy1), s);
        enqueue_hash(dy1, size_t(M) * N * 2, g_dh + i, s);
      }
      failures += hash_distinct("C2 rank32 no-lora_up", LN, s);
    }
    {  // C3: multiply_swiglu rank32 back-to-back (kDual SVD epilogue)
      for (int i = 0; i < LN; ++i) {
        w4a8::multiply_swiglu(x, w, static_cast<__nv_bfloat16*>(dy1), s);
        enqueue_hash(dy1, size_t(M) * (N / 2) * 2, g_dh + i, s);
      }
      failures += hash_distinct("C3 swiglu rank32", LN, s);
    }
    {  // C1: sync-separated pairs (test_det style)
      void* dy2 = nullptr;
      CK(cudaMalloc(&dy2, size_t(M) * N * 2));
      int fl = 0;
      for (int i = 0; i < 24; ++i) {
        w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy1), s);
        CK(cudaStreamSynchronize(s));
        w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy2), s);
        CK(cudaStreamSynchronize(s));
        enqueue_hash(dy1, size_t(M) * N * 2, g_dh + 0, s);
        enqueue_hash(dy2, size_t(M) * N * 2, g_dh + 1, s);
        CK(cudaStreamSynchronize(s));
        uint64_t h1 = 0, h2 = 0;
        CK(cudaMemcpy(&h1, g_dh, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h2, g_dh + 1, 8, cudaMemcpyDeviceToHost));
        fl += h1 != h2;
      }
      printf("  C1 sync pairs: %d/24 flaked\n", fl);
      failures += fl > 0;
      cudaFree(dy2);
    }
    cudaFree(da); cudaFree(dsx); cudaFree(dw); cudaFree(dsw); cudaFree(dy1); cudaFree(dlt); cudaFree(dup);
  }

  {  // M2: dense attention prep+run @29160 (test_det Phase C config), back-to-back
    printf("M2: attn prep+run @29160 back-to-back\n");
    const int rows = 29160, heads = 56, hd = 128;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    h3::attn::Device dev{prop.multiProcessorCount, prop.sharedMemPerMultiprocessor, size_t(prop.l2CacheSize)};
    const size_t n_el = size_t(rows) * heads * hd;
    __nv_bfloat16 *dq, *dk, *dv, *o1;
    CK(cudaMalloc(&dq, n_el * 2));
    CK(cudaMalloc(&dk, n_el * 2));
    CK(cudaMalloc(&dv, n_el * 2));
    CK(cudaMalloc(&o1, n_el * 2));
    auto fill = [&](__nv_bfloat16* d) {
      std::vector<__nv_bfloat16> h(n_el);
      for (auto& v : h) v = __float2bfloat16_rn(float(int(rnd() % 2000) - 1000) / 500.0f);
      CK(cudaMemcpy(d, h.data(), n_el * 2, cudaMemcpyHostToDevice));
    };
    fill(dq);
    fill(dk);
    fill(dv);
    std::vector<std::int32_t> h_order(size_t(heads) * rows);
    for (int h = 0; h < heads; ++h)
      for (int r = 0; r < rows; ++r) h_order[size_t(h) * rows + r] = r;
    std::int32_t* order = nullptr;
    CK(cudaMalloc(&order, h_order.size() * 4));
    CK(cudaMemcpy(order, h_order.data(), h_order.size() * 4, cudaMemcpyHostToDevice));
    h3::attn::Source src{};
    src.q = dq, src.k = dk, src.v = dv;
    src.row_stride = heads * hd, src.head_stride = hd;
    src.input = h3::attn::Input::normed;
    src.queries = rows;
    src.eps = 1e-6f;
    const h3::attn::Path path = h3::attn::Path::mma_int8;
    const std::size_t ws_bytes = h3::attn::dense_bytes(path, rows, heads);
    void* ws = nullptr;
    CK(cudaMalloc(&ws, ws_bytes));
    h3::attn::DenseOperands ops = h3::attn::carve_dense(path, ws, rows, heads);
    h3::attn::Shape shape = h3::attn::pick_shape(path, dev);
    for (int i = 0; i < LN; ++i) {
      h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
      h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o1, s);
      enqueue_hash(o1, n_el * 2, g_dh + i, s);
    }
    failures += hash_distinct("M2 attn prep+run", LN, s);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(o1); cudaFree(order); cudaFree(ws);
  }

  printf("\nHUNT: %s\n", failures ? "FLAKY" : "CLEAN");
  return failures != 0;
}

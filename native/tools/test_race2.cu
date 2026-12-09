// Single-launch multiply rank32 (+ swiglu) for compute-sanitizer racecheck.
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

int main() {
  const int M = 8820, N = 28672, K = 5376, group = 256, groups = K / group, rank = 32;
  const int stride = (M + 7) & ~7;
  std::vector<std::int8_t> ha(size_t(M) * K);
  for (auto& v : ha) v = std::int8_t(int(rnd() % 255) - 127);
  std::vector<std::uint8_t> hwp(size_t(N) * (K / 2));
  for (auto& v : hwp) v = std::uint8_t(rnd() % 256);
  std::vector<__half> hsx(size_t(groups) * stride), hsw(size_t(groups) * N);
  for (auto& v : hsx) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
  for (auto& v : hsw) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
  std::vector<__nv_bfloat16> hlt(size_t(M) * rank), hup(size_t(N) * rank);
  for (auto& v : hlt) v = __float2bfloat16_rn(float(int(rnd() % 2000) - 1000) / 500.0f);
  for (auto& v : hup) v = __float2bfloat16_rn(float(int(rnd() % 200) - 100) * 0.0005f);
  void *da, *dsx, *dw, *dsw, *dy, *dlt, *dup;
  CK(cudaMalloc(&da, ha.size()));
  CK(cudaMalloc(&dsx, hsx.size() * 2));
  CK(cudaMalloc(&dw, hwp.size()));
  CK(cudaMalloc(&dsw, hsw.size() * 2));
  CK(cudaMalloc(&dy, size_t(M) * N * 2));
  CK(cudaMalloc(&dlt, hlt.size() * 2));
  CK(cudaMalloc(&dup, hup.size() * 2));
  CK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsx, hsx.data(), hsx.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dw, hwp.data(), hwp.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsw, hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dlt, hlt.data(), hlt.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dup, hup.data(), hup.size() * 2, cudaMemcpyHostToDevice));
  Coded x{};
  x.rows = M, x.cols = K, x.group_size = group, x.scale_stride = stride, x.rank = rank;
  x.codes = da, x.group_scale = static_cast<const __half*>(dsx);
  x.lora_t = static_cast<const __nv_bfloat16*>(dlt);
  Weight w{};
  w.rows = N, w.cols = K, w.group_size = group, w.rank = rank;
  w.codes = dw, w.w_scale = static_cast<const __half*>(dsw);
  w.lora_up = static_cast<const __nv_bfloat16*>(dup);
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy), s);
  CK(cudaStreamSynchronize(s));
  printf("multiply done\n");
  fflush(stdout);
  w4a8::multiply_swiglu(x, w, static_cast<__nv_bfloat16*>(dy), s);
  CK(cudaStreamSynchronize(s));
  printf("swiglu done\n");
  fflush(stdout);

  {  // dense attention single launch @8820 (normed config)
    const int rows = 8820, heads = 56, hd = 128;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    h3::attn::Device dev{prop.multiProcessorCount, prop.sharedMemPerMultiprocessor, size_t(prop.l2CacheSize)};
    const size_t n_el = size_t(rows) * heads * hd;
    __nv_bfloat16 *dq, *dk, *dv, *out;
    CK(cudaMalloc(&dq, n_el * 2));
    CK(cudaMalloc(&dk, n_el * 2));
    CK(cudaMalloc(&dv, n_el * 2));
    CK(cudaMalloc(&out, n_el * 2));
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
    h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
    h3::attn::run_dense(path, src, order, rows, heads, ops, shape, out, s);
    CK(cudaStreamSynchronize(s));
    printf("attn done\n");
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(out); cudaFree(order); cudaFree(ws);
  }
  return 0;
}

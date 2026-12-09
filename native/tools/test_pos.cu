// Sync-pair flake position capture at 29160 rows for multiply rank32 and dense attention.
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/linear.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::linear;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static unsigned rng_state = 555;
static unsigned rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

__global__ void diff_kernel(const unsigned short* a, const unsigned short* b, size_t n, int* bad, int* idxs) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    if (a[i] != b[i]) {
      int slot = atomicAdd(bad, 1);
      if (slot < 8192) idxs[slot] = int(i);
    }
  }
}

static int* g_bad = nullptr;
static int* g_idxs = nullptr;
static int diff_capture(const char* name, int iter, const void* a, const void* b, size_t bytes) {
  CK(cudaMemset(g_bad, 0, sizeof(int)));
  diff_kernel<<<1024, 256>>>(static_cast<const unsigned short*>(a), static_cast<const unsigned short*>(b), bytes / 2,
                             g_bad, g_idxs);
  CK(cudaDeviceSynchronize());
  int bad = 0;
  CK(cudaMemcpy(&bad, g_bad, sizeof(int), cudaMemcpyDeviceToHost));
  if (bad) {
    std::vector<int> idxs(std::min(bad, 8192));
    CK(cudaMemcpy(idxs.data(), g_idxs, idxs.size() * sizeof(int), cudaMemcpyDeviceToHost));
    printf("FLAKE %s iter=%d mismatches=%d idx:", name, iter, bad);
    for (size_t i = 0; i < idxs.size() && i < 16; ++i) printf(" %d", idxs[i]);
    printf("\n");
    for (size_t i = 0; i < idxs.size() && i < 3; ++i) {
      unsigned short va = 0, vb = 0;
      CK(cudaMemcpy(&va, static_cast<const unsigned short*>(a) + idxs[i], 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&vb, static_cast<const unsigned short*>(b) + idxs[i], 2, cudaMemcpyDeviceToHost));
      printf("    idx=%d A=%04x(%.6g) B=%04x(%.6g)\n", idxs[i], va,
             double(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&va))), vb,
             double(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vb))));
    }
    fflush(stdout);
  }
  return bad;
}

int main() {
  CK(cudaMalloc(&g_bad, sizeof(int)));
  CK(cudaMalloc(&g_idxs, 8192 * sizeof(int)));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));

  {  // GEMM rank32 @29160 sync pairs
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
    void *da, *dsx, *dw, *dsw, *dy1, *dy2, *dlt, *dup;
    CK(cudaMalloc(&da, ha.size()));
    CK(cudaMalloc(&dsx, hsx.size() * 2));
    CK(cudaMalloc(&dw, hwp.size()));
    CK(cudaMalloc(&dsw, hsw.size() * 2));
    CK(cudaMalloc(&dy1, size_t(M) * N * 2));
    CK(cudaMalloc(&dy2, size_t(M) * N * 2));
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
    int flakes = 0;
    for (int i = 0; i < 32; ++i) {
      w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy1), s);
      CK(cudaStreamSynchronize(s));
      w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy2), s);
      CK(cudaStreamSynchronize(s));
      flakes += diff_capture("gemm rank32 29160", i, dy1, dy2, size_t(M) * N * 2) > 0;
    }
    printf("gemm rank32: %d/32 pairs flaked (N=%d for idx decode)\n", flakes, N);
    cudaFree(da); cudaFree(dsx); cudaFree(dw); cudaFree(dsw); cudaFree(dy1); cudaFree(dy2);
    cudaFree(dlt); cudaFree(dup);
  }

  {  // Attention normed @29160 sync pairs
    const int rows = 29160, heads = 56, hd = 128;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    h3::attn::Device dev{prop.multiProcessorCount, prop.sharedMemPerMultiprocessor, size_t(prop.l2CacheSize)};
    const size_t n_el = size_t(rows) * heads * hd;
    __nv_bfloat16 *dq, *dk, *dv, *o1, *o2;
    CK(cudaMalloc(&dq, n_el * 2));
    CK(cudaMalloc(&dk, n_el * 2));
    CK(cudaMalloc(&dv, n_el * 2));
    CK(cudaMalloc(&o1, n_el * 2));
    CK(cudaMalloc(&o2, n_el * 2));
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
    int flakes = 0;
    for (int i = 0; i < 48; ++i) {
      h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
      h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o1, s);
      CK(cudaStreamSynchronize(s));
      h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
      h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o2, s);
      CK(cudaStreamSynchronize(s));
      flakes += diff_capture("attn normed 29160", i, o1, o2, n_el * 2) > 0;
    }
    printf("attn normed: %d/48 pairs flaked (idx decode: row=idx/7168 head=(idx/128)%%56 col=idx%%128)\n", flakes);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(o1); cudaFree(o2); cudaFree(order); cudaFree(ws);
  }
  printf("done\n");
  return 0;
}

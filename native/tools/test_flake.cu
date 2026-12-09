// Flake locator: repeat suspect kernels many times, report mismatch positions on flake.
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/linear.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::linear;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static unsigned rng_state = 31337;
static unsigned rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

__global__ void diff_kernel(const unsigned short* a, const unsigned short* b, size_t n, int* bad, int* idxs) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    if (a[i] != b[i]) {
      int slot = atomicAdd(bad, 1);
      if (slot < 4096) idxs[slot] = int(i);
    }
  }
}

static int* g_bad = nullptr;
static int* g_idxs = nullptr;
static int g_first_idx = -1;
static int diff_positions(const char* name, int iter, const void* a, const void* b, size_t bytes, int cols) {
  CK(cudaMemset(g_bad, 0, sizeof(int)));
  diff_kernel<<<1024, 256>>>(static_cast<const unsigned short*>(a), static_cast<const unsigned short*>(b), bytes / 2,
                             g_bad, g_idxs);
  CK(cudaDeviceSynchronize());
  int bad = 0;
  CK(cudaMemcpy(&bad, g_bad, sizeof(int), cudaMemcpyDeviceToHost));
  if (bad) {
    std::vector<int> idxs(std::min(bad, 4096));
    CK(cudaMemcpy(idxs.data(), g_idxs, idxs.size() * sizeof(int), cudaMemcpyDeviceToHost));
    if (!idxs.empty()) g_first_idx = idxs[0];
    printf("FLAKE %s iter=%d mismatches=%d first positions:", name, iter, bad);
    for (size_t i = 0; i < idxs.size() && i < 10; ++i)
      printf(" (r=%d c=%d)", idxs[i] / cols, idxs[i] % cols);
    printf("\n");
    for (size_t i = 0; i < idxs.size() && i < 3; ++i) {
      for (int d = -1; d <= 1; ++d) {
        const int j = idxs[i] + d;
        if (j < 0) continue;
        unsigned short va = 0, vb = 0;
        CK(cudaMemcpy(&va, static_cast<const unsigned short*>(a) + j, 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&vb, static_cast<const unsigned short*>(b) + j, 2, cudaMemcpyDeviceToHost));
        const double fa = double(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&va)));
        const double fb = double(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vb)));
        printf("    idx=%d (r=%d c=%d) A=%04x(%.6g) B=%04x(%.6g)\n", j, j / cols, j % cols, va, fa, vb, fb);
      }
    }
  }
  return bad;
}

int main() {
  CK(cudaMalloc(&g_bad, sizeof(int)));
  CK(cudaMalloc(&g_idxs, 4096 * sizeof(int)));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  const int ITERS = 64;

  // GEMM rank32 multiply at M=8820
  {
    const int M = 8820, N = 28672, K = 5376, group = 256, groups = K / group, rank = 32;
    std::vector<std::int8_t> ha(size_t(M) * K);
    for (auto& v : ha) v = std::int8_t(int(rnd() % 255) - 127);
    std::vector<std::uint8_t> hwp(size_t(N) * (K / 2));
    for (auto& v : hwp) v = std::uint8_t(rnd() % 256);
    const int stride = (M + 7) & ~7;
    std::vector<__half> hsx(size_t(groups) * stride), hsw(size_t(groups) * N);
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
    x.rows = M, x.cols = K, x.group_size = group, x.scale_stride = stride, x.rank = rank;
    x.codes = da, x.group_scale = static_cast<const __half*>(dsx);
    x.lora_t = static_cast<const __nv_bfloat16*>(dlt);
    Weight w{};
    w.rows = N, w.cols = K, w.group_size = group, w.rank = rank;
    w.codes = dw, w.w_scale = static_cast<const __half*>(dsw);
    w.lora_up = static_cast<const __nv_bfloat16*>(dup);
    int flakes = 0;
    for (int i = 0; i < ITERS; ++i) {
      w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy1), s);
      CK(cudaStreamSynchronize(s));
      w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy2), s);
      CK(cudaStreamSynchronize(s));
      const int bad = diff_positions("multiply rank32 8820", i, dy1, dy2, size_t(M) * N * 2, N);
      flakes += bad > 0;
      if (bad > 0) {
        const int r = g_first_idx / N, c = g_first_idx % N;
        double ref = 0;
        for (int k = 0; k < K; ++k) {
          const uint8_t pk = hwp[size_t(c) * (K / 2) + k / 2];
          const int nib = (k & 1) ? (pk >> 4) : (pk & 0xf);
          const double wv = nib >= 8 ? nib - 16 : nib;
          ref += double(ha[size_t(r) * K + k]) * wv * double(__half2float(hsx[size_t(k / group) * stride + r])) *
                 double(__half2float(hsw[size_t(k / group) * N + c]));
        }
        for (int q = 0; q < rank; ++q)
          ref += double(__bfloat162float(hlt[size_t(r) * rank + q])) *
                 double(__bfloat162float(hup[size_t(c) * rank + q]));
        unsigned short va = 0, vb = 0;
        CK(cudaMemcpy(&va, static_cast<const unsigned short*>(dy1) + g_first_idx, 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&vb, static_cast<const unsigned short*>(dy2) + g_first_idx, 2, cudaMemcpyDeviceToHost));
        printf("    REF r=%d c=%d ref=%.9g A=%04x(%.9g) B=%04x(%.9g)\n", r, c, ref, va,
               double(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&va))), vb,
               double(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vb))));
      }
    }
    printf("multiply rank32: %d/%d iters flaked\n", flakes, ITERS);
    {  // rank0 control: same GEMM without the SVD (lora branch) epilogue
      x.rank = 0, x.lora_t = nullptr;
      w.rank = 0, w.lora_up = nullptr;
      int cflakes = 0;
      for (int i = 0; i < ITERS; ++i) {
        w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy1), s);
        CK(cudaStreamSynchronize(s));
        w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy2), s);
        CK(cudaStreamSynchronize(s));
        cflakes += diff_positions("multiply rank0 8820", i, dy1, dy2, size_t(M) * N * 2, N) > 0;
      }
      printf("multiply rank0 control: %d/%d iters flaked\n", cflakes, ITERS);
    }
    cudaFree(da); cudaFree(dsx); cudaFree(dw); cudaFree(dsw); cudaFree(dy1); cudaFree(dy2);
    cudaFree(dlt); cudaFree(dup);
  }

  // Attention (normed config) at rows=8820
  {
    const int rows = 8820, heads = 56, hd = 128;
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
    for (int i = 0; i < ITERS; ++i) {
      h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
      h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o1, s);
      CK(cudaStreamSynchronize(s));
      h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
      h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o2, s);
      CK(cudaStreamSynchronize(s));
      flakes += diff_positions("attn normed 8820", i, o1, o2, n_el * 2, heads * hd) > 0;
    }
    printf("attn normed: %d/%d iters flaked\n", flakes, ITERS);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(o1); cudaFree(o2); cudaFree(order); cudaFree(ws);
  }
  printf("done\n");
  return 0;
}

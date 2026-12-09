// Real-shape run-twice bit-identity tests for the active sm_75 DiT kernels.
// Identical inputs launched twice must produce bit-identical outputs; any mismatch
// localises the remaining render nondeterminism to that kernel.
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/linear.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::linear;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static unsigned rng_state = 4242;
static unsigned rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

__global__ void cmp_kernel(const unsigned char* a, const unsigned char* b, size_t n, int* bad) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    if (a[i] != b[i]) atomicAdd(bad, 1);
}

static int* g_bad = nullptr;
static int cmp_bytes(const void* a, const void* b, size_t bytes, const char* what) {
  CK(cudaMemset(g_bad, 0, sizeof(int)));
  cmp_kernel<<<1024, 256>>>(static_cast<const unsigned char*>(a), static_cast<const unsigned char*>(b), bytes, g_bad);
  CK(cudaDeviceSynchronize());
  int bad = 0;
  CK(cudaMemcpy(&bad, g_bad, sizeof(int), cudaMemcpyDeviceToHost));
  printf("  %-28s %zu bytes, %d mismatching bytes\n", what, bytes, bad);
  return bad;
}

int main() {
  CK(cudaMalloc(&g_bad, sizeof(int)));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  int failures = 0;

  // ---- Phase A: w4a8 GEMM at fc1 shape (29160 x 28672 x 5376), plain + swiglu epilogues
  {
    printf("Phase A: GEMM determinism at fc1 shape\n");
    const int M = 29160, N = 28672, K = 5376, group = 256, groups = K / group;
    std::vector<std::int8_t> ha(size_t(M) * K);
    for (auto& v : ha) v = std::int8_t(int(rnd() % 255) - 127);
    std::vector<std::uint8_t> hwp(size_t(N) * (K / 2));
    for (size_t i = 0; i < hwp.size(); ++i) hwp[i] = std::uint8_t(rnd() % 256);
    std::vector<__half> hsx(size_t(groups) * M), hsw(size_t(groups) * N);
    for (auto& v : hsx) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
    for (auto& v : hsw) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
    void *da, *dsx, *dw, *dsw, *dy1, *dy2;
    CK(cudaMalloc(&da, ha.size()));
    CK(cudaMalloc(&dsx, hsx.size() * 2));
    CK(cudaMalloc(&dw, hwp.size()));
    CK(cudaMalloc(&dsw, hsw.size() * 2));
    CK(cudaMalloc(&dy1, size_t(M) * N * 2));
    CK(cudaMalloc(&dy2, size_t(M) * N * 2));
    CK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsx, hsx.data(), hsx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hwp.data(), hwp.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsw, hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
    Coded x{};
    x.rows = M, x.cols = K, x.group_size = group, x.scale_stride = M, x.rank = 0;
    x.codes = da, x.group_scale = static_cast<const __half*>(dsx);
    Weight w{};
    w.rows = N, w.cols = K, w.group_size = group, w.rank = 0;
    w.codes = dw, w.w_scale = static_cast<const __half*>(dsw);

    w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy1), s);
    CK(cudaStreamSynchronize(s));
    w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy2), s);
    CK(cudaStreamSynchronize(s));
    failures += cmp_bytes(dy1, dy2, size_t(M) * N * 2, "multiply fc1") != 0;

    w4a8::multiply_swiglu(x, w, static_cast<__nv_bfloat16*>(dy1), s);
    CK(cudaStreamSynchronize(s));
    w4a8::multiply_swiglu(x, w, static_cast<__nv_bfloat16*>(dy2), s);
    CK(cudaStreamSynchronize(s));
    failures += cmp_bytes(dy1, dy2, size_t(M) * (N / 2) * 2, "multiply_swiglu fc1") != 0;

    cudaFree(da); cudaFree(dsx); cudaFree(dw); cudaFree(dsw); cudaFree(dy1); cudaFree(dy2);
  }

  // ---- Phase B: fused quantize_norm (g21 path: residual + EmitNorm), fc1 activation shape
  {
    printf("Phase B: fused quantize_norm determinism (M=29160 K=5376)\n");
    const int M = 29160, K = 5376, rank = 32, group = 256, groups = K / group;
    std::vector<__nv_bfloat16> hx(size_t(M) * K);
    for (auto& v : hx) v = __float2bfloat16_rn(float(int(rnd() % 2000) - 1000) / 250.0f);
    void *dx1, *dx2, *dy, *dgate, *dw1, *dsc, *dsh, *dsm, *dld, *so1, *so2, *mem1, *mem2;
    CK(cudaMalloc(&dx1, hx.size() * 2));
    CK(cudaMalloc(&dx2, hx.size() * 2));
    CK(cudaMalloc(&dy, hx.size() * 2));
    CK(cudaMalloc(&dgate, size_t(K) * sizeof(float)));
    CK(cudaMalloc(&dw1, size_t(K) * 2));
    CK(cudaMalloc(&dsc, size_t(K) * sizeof(float)));
    CK(cudaMalloc(&dsh, size_t(K) * sizeof(float)));
    CK(cudaMalloc(&dsm, size_t(K) * 2));
    CK(cudaMalloc(&dld, size_t(rank) * K * 2));
    CK(cudaMalloc(&so1, hx.size() * 2));
    CK(cudaMalloc(&so2, hx.size() * 2));
    CK(cudaMalloc(&mem1, size_t(384) << 20));
    CK(cudaMalloc(&mem2, size_t(384) << 20));
    CK(cudaMemcpy(dx1, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx2, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dy, 0, hx.size() * 2));
    CK(cudaMemset(dgate, 0, size_t(K) * sizeof(float)));
    CK(cudaMemset(dsc, 0, size_t(K) * sizeof(float)));
    CK(cudaMemset(dsh, 0, size_t(K) * sizeof(float)));
    {
      std::vector<__nv_bfloat16> ones(K, __float2bfloat16_rn(1.0f)), sm(K);
      for (auto& v : sm) v = __float2bfloat16_rn(0.9f + float(rnd() % 200) * 0.001f);
      std::vector<__nv_bfloat16> ld(size_t(rank) * K);
      for (auto& v : ld) v = __float2bfloat16_rn(float(int(rnd() % 200) - 100) * 0.0005f);
      CK(cudaMemcpy(dw1, ones.data(), size_t(K) * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dsm, sm.data(), size_t(K) * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dld, ld.data(), ld.size() * 2, cudaMemcpyHostToDevice));
    }
    Weight w{};
    w.rows = 28672, w.cols = K, w.group_size = group, w.rank = rank;
    w.smooth_scale = static_cast<const __nv_bfloat16*>(dsm);
    w.lora_down = static_cast<const __nv_bfloat16*>(dld);

    Norm nrm{};
    nrm.weight = static_cast<const __nv_bfloat16*>(dw1);
    nrm.eps = 1e-6f;
    nrm.scale = static_cast<const float*>(dsc);
    nrm.shift = static_cast<const float*>(dsh);
    nrm.stride = K;
    nrm.count = 0;
    nrm.residual = Residual{static_cast<const __nv_bfloat16*>(dy), static_cast<const float*>(dgate)};

    Coded c1 = w4a8::quantize_norm(nrm, static_cast<__nv_bfloat16*>(dx1), 0, M, K, w, mem1,
                                   static_cast<__nv_bfloat16*>(so1), s);
    CK(cudaStreamSynchronize(s));
    Coded c2 = w4a8::quantize_norm(nrm, static_cast<__nv_bfloat16*>(dx2), 0, M, K, w, mem2,
                                   static_cast<__nv_bfloat16*>(so2), s);
    CK(cudaStreamSynchronize(s));
    printf("  coded rank=%d/%d scale_stride=%d/%d group_size=%d/%d\n", c1.rank, c2.rank, c1.scale_stride,
           c2.scale_stride, c1.group_size, c2.group_size);
    failures += cmp_bytes(c1.codes, c2.codes, size_t(M) * K, "quant_norm codes") != 0;
    failures += cmp_bytes(c1.group_scale, c2.group_scale, size_t(groups) * c1.scale_stride * 2,
                          "quant_norm scales") != 0;
    failures += cmp_bytes(c1.lora_t, c2.lora_t, size_t(M) * rank * 2, "quant_norm lora_t") != 0;
    failures += cmp_bytes(so1, so2, hx.size() * 2, "quant_norm norm_out") != 0;

    cudaFree(dx1); cudaFree(dx2); cudaFree(dy); cudaFree(dgate); cudaFree(dw1); cudaFree(dsc);
    cudaFree(dsh); cudaFree(dsm); cudaFree(dld); cudaFree(so1); cudaFree(so2); cudaFree(mem1); cudaFree(mem2);
  }

  // ---- Phase C: dense attention determinism at real shape (29160 rows, 56 heads, pick_shape)
  {
    printf("Phase C: dense attention determinism (rows=29160 heads=56)\n");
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
    printf("  shape %d warps x %d stages, ws %.1f MB\n", shape.warps, shape.stages, ws_bytes / 1048576.0);
    h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
    h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o1, s);
    CK(cudaStreamSynchronize(s));
    h3::attn::prepare_dense(path, src, order, rows, heads, ops, s);
    h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o2, s);
    CK(cudaStreamSynchronize(s));
    failures += cmp_bytes(o1, o2, n_el * 2, "attn prep+run x2") != 0;
    h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o1, s);
    CK(cudaStreamSynchronize(s));
    h3::attn::run_dense(path, src, order, rows, heads, ops, shape, o2, s);
    CK(cudaStreamSynchronize(s));
    failures += cmp_bytes(o1, o2, n_el * 2, "attn run x2") != 0;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(o1); cudaFree(o2); cudaFree(order); cudaFree(ws);
  }

  // ---- Phase D: multiply_gate determinism at fc2 shape (29160 x 5376 x 14336), mlp_gate=ON path
  {
    printf("Phase D: multiply_gate determinism at fc2 shape\n");
    const int M = 29160, N = 5376, K = 14336, group = 256, groups = K / group;
    std::vector<std::int8_t> ha(size_t(M) * K);
    for (auto& v : ha) v = std::int8_t(int(rnd() % 255) - 127);
    std::vector<std::uint8_t> hwp(size_t(N) * (K / 2));
    for (auto& v : hwp) v = std::uint8_t(rnd() % 256);
    std::vector<__half> hsx(size_t(groups) * M), hsw(size_t(groups) * N);
    for (auto& v : hsx) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
    for (auto& v : hsw) v = __float2half(0.005f + float(rnd() % 1000) * 1e-5f);
    void *da, *dsx, *dw, *dsw, *dh1, *dh2, *dtab;
    CK(cudaMalloc(&da, ha.size()));
    CK(cudaMalloc(&dsx, hsx.size() * 2));
    CK(cudaMalloc(&dw, hwp.size()));
    CK(cudaMalloc(&dsw, hsw.size() * 2));
    CK(cudaMalloc(&dh1, size_t(M) * N * 2));
    CK(cudaMalloc(&dh2, size_t(M) * N * 2));
    CK(cudaMalloc(&dtab, size_t(N) * sizeof(float)));
    CK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsx, hsx.data(), hsx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hwp.data(), hwp.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsw, hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dtab, 0, size_t(N) * sizeof(float)));
    Coded x{};
    x.rows = M, x.cols = K, x.group_size = group, x.scale_stride = M, x.rank = 0;
    x.codes = da, x.group_scale = static_cast<const __half*>(dsx);
    Weight w{};
    w.rows = N, w.cols = K, w.group_size = group, w.rank = 0;
    w.codes = dw, w.w_scale = static_cast<const __half*>(dsw);
    Gate gate{};
    gate.table = static_cast<const float*>(dtab);
    gate.stride = N;
    gate.count = 0;
    gate.begin = 0;

    gate.h = static_cast<__nv_bfloat16*>(dh1);
    CK(cudaMemsetAsync(dh1, 0, size_t(M) * N * 2, s));
    w4a8::multiply_gate(x, w, gate, s);
    CK(cudaStreamSynchronize(s));
    gate.h = static_cast<__nv_bfloat16*>(dh2);
    CK(cudaMemsetAsync(dh2, 0, size_t(M) * N * 2, s));
    w4a8::multiply_gate(x, w, gate, s);
    CK(cudaStreamSynchronize(s));
    failures += cmp_bytes(dh1, dh2, size_t(M) * N * 2, "multiply_gate fc2") != 0;

    cudaFree(da); cudaFree(dsx); cudaFree(dw); cudaFree(dsw); cudaFree(dh1); cudaFree(dh2); cudaFree(dtab);
  }

  // ---- Phase E: GEMM with rank-32 branch epilogue (Coded.lora_t + Weight.lora_up), fc1 shape
  {
    printf("Phase E: multiply/multiply_swiglu with lora branch epilogue\n");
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

    w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy1), s);
    CK(cudaStreamSynchronize(s));
    w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy2), s);
    CK(cudaStreamSynchronize(s));
    failures += cmp_bytes(dy1, dy2, size_t(M) * N * 2, "multiply rank32 fc1") != 0;

    w4a8::multiply_swiglu(x, w, static_cast<__nv_bfloat16*>(dy1), s);
    CK(cudaStreamSynchronize(s));
    w4a8::multiply_swiglu(x, w, static_cast<__nv_bfloat16*>(dy2), s);
    CK(cudaStreamSynchronize(s));
    failures += cmp_bytes(dy1, dy2, size_t(M) * (N / 2) * 2, "multiply_swiglu rank32") != 0;

    cudaFree(da); cudaFree(dsx); cudaFree(dw); cudaFree(dsw); cudaFree(dy1); cudaFree(dy2);
    cudaFree(dlt); cudaFree(dup);
  }

  // ---- Phase F: plain fused quantize at fc2 shape (29160 x 14336) with rank-32 lora_down
  {
    printf("Phase F: quantize(plain) determinism fc2 shape\n");
    const int M = 29160, K = 14336, rank = 32, group = 256, groups = K / group;
    std::vector<__nv_bfloat16> hx(size_t(M) * K);
    for (auto& v : hx) v = __float2bfloat16_rn(float(int(rnd() % 2000) - 1000) / 250.0f);
    void *dx1, *dx2, *dsm, *dld, *mem1, *mem2;
    CK(cudaMalloc(&dx1, hx.size() * 2));
    CK(cudaMalloc(&dx2, hx.size() * 2));
    CK(cudaMalloc(&dsm, size_t(K) * 2));
    CK(cudaMalloc(&dld, size_t(rank) * K * 2));
    CK(cudaMalloc(&mem1, size_t(512) << 20));
    CK(cudaMalloc(&mem2, size_t(512) << 20));
    CK(cudaMemcpy(dx1, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx2, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    {
      std::vector<__nv_bfloat16> sm(K), ld(size_t(rank) * K);
      for (auto& v : sm) v = __float2bfloat16_rn(0.9f + float(rnd() % 200) * 0.001f);
      for (auto& v : ld) v = __float2bfloat16_rn(float(int(rnd() % 200) - 100) * 0.0005f);
      CK(cudaMemcpy(dsm, sm.data(), size_t(K) * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dld, ld.data(), ld.size() * 2, cudaMemcpyHostToDevice));
    }
    Weight w{};
    w.rows = 5376, w.cols = K, w.group_size = group, w.rank = rank;
    w.smooth_scale = static_cast<const __nv_bfloat16*>(dsm);
    w.lora_down = static_cast<const __nv_bfloat16*>(dld);

    Coded c1 = w4a8::quantize(Input::plain, static_cast<const __nv_bfloat16*>(dx1), M, K, w, mem1, s);
    CK(cudaStreamSynchronize(s));
    Coded c2 = w4a8::quantize(Input::plain, static_cast<const __nv_bfloat16*>(dx2), M, K, w, mem2, s);
    CK(cudaStreamSynchronize(s));
    printf("  coded rank=%d/%d scale_stride=%d/%d group_size=%d/%d\n", c1.rank, c2.rank, c1.scale_stride,
           c2.scale_stride, c1.group_size, c2.group_size);
    failures += cmp_bytes(c1.codes, c2.codes, size_t(M) * K, "quantize codes") != 0;
    failures += cmp_bytes(c1.group_scale, c2.group_scale, size_t(groups) * c1.scale_stride * 2,
                          "quantize scales") != 0;
    failures += cmp_bytes(c1.lora_t, c2.lora_t, size_t(M) * rank * 2, "quantize lora_t") != 0;

    cudaFree(dx1); cudaFree(dx2); cudaFree(dsm); cudaFree(dld); cudaFree(mem1); cudaFree(mem2);
  }

  printf("\nDET-TEST: %s (%d failing phases)\n", failures ? "FAIL" : "PASS", failures);
  return failures != 0;
}

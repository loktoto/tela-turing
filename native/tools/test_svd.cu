// Correctness of w4a8::multiply rank32 (SVD epilogue) vs CPU double reference, small shape.
#include "kernels/linear/linear.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::linear;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static unsigned rng_state = 999;
static unsigned rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

int main() {
  const int M = 256, N = 256, K = 512, group = 256, groups = K / group, rank = 32;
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
  x.rows = M, x.cols = K, x.group_size = group, x.scale_stride = M, x.rank = rank;
  x.codes = da, x.group_scale = static_cast<const __half*>(dsx);
  x.lora_t = static_cast<const __nv_bfloat16*>(dlt);
  Weight w{};
  w.rows = N, w.cols = K, w.group_size = group, w.rank = rank;
  w.codes = dw, w.w_scale = static_cast<const __half*>(dsw);
  w.lora_up = static_cast<const __nv_bfloat16*>(dup);
  cudaStream_t s;
  CK(cudaStreamCreate(&s));

  std::vector<double> ref(size_t(M) * N, 0.0);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      for (int k = 0; k < K; ++k) {
        const uint8_t pk = hwp[size_t(n) * (K / 2) + k / 2];
        const int nib = (k & 1) ? (pk >> 4) : (pk & 0xf);
        const double wv = nib >= 8 ? nib - 16 : nib;
        acc += double(ha[size_t(m) * K + k]) * wv * double(__half2float(hsx[size_t(k / group) * M + m])) *
               double(__half2float(hsw[size_t(k / group) * N + n]));
      }
      for (int q = 0; q < rank; ++q)
        acc += double(__bfloat162float(hlt[size_t(m) * rank + q])) *
               double(__bfloat162float(hup[size_t(n) * rank + q]));
      ref[size_t(m) * N + n] = acc;
    }

  std::vector<__nv_bfloat16> hy(size_t(M) * N);
  for (int run = 0; run < 3; ++run) {
    w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy), s);
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost));
    int bad = 0, first = -1;
    double maxerr = 0;
    for (size_t i = 0; i < hy.size(); ++i) {
      const double got = double(__bfloat162float(hy[i]));
      const double err = std::fabs(got - ref[i]);
      if (err > maxerr) maxerr = err;
      const double tol = 0.02 * (1.0 + std::fabs(ref[i])) ;
      if (err > tol) {
        ++bad;
        if (first < 0) first = int(i);
      }
    }
    printf("run %d: bad=%d/%zu maxerr=%.4g", run, bad, hy.size(), maxerr);
    if (first >= 0)
      printf(" first at (r=%d c=%d) got=%.6g ref=%.6g", first / N, first % N,
             double(__bfloat162float(hy[first])), ref[first]);
    printf("\n");
    if (run == 0 && bad == 0) printf("PASS (within tol)\n");
  }
  return 0;
}

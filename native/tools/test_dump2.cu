// E11: per-block SVD stage checksum dump across launches. If stage contents differ
// across launches for a block, issue writes are nondeterministic; if stage is identical
// but output differs, the read/MMA side is at fault.
#include "kernels/linear/linear.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::linear;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace h3::linear::w4a8 {
void set_svd_stage_hash_ptr(unsigned long long*);
}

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

int main() {
  const int M = 29160, N = 28672, K = 5376, group = 256, groups = K / group, rank = 32;
  const int m_tiles = (M + 127) / 128, n_tiles = (N + 255) / 256, grid = m_tiles * n_tiles;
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

  unsigned long long* stage_ptr = nullptr;
  const size_t tot_entries = (size_t(1 << 20) + size_t(1 << 24) + size_t(grid) * 256);
  CK(cudaMalloc(&stage_ptr, tot_entries * sizeof(unsigned long long)));
  h3::linear::w4a8::set_svd_stage_hash_ptr(stage_ptr);
  printf("grid=%d stage_ptr=%p\n", grid, stage_ptr);
  uint64_t *dchunks = nullptr, *douthash = nullptr;
  CK(cudaMalloc(&dchunks, 1024 * sizeof(uint64_t)));
  CK(cudaMalloc(&douthash, sizeof(uint64_t)));

  const int L = 48;
  std::vector<unsigned long long> stage0(tot_entries), stage1(tot_entries);
  uint64_t out0 = 0;
  for (int it = 0; it < L; ++it) {
    w4a8::multiply(x, w, static_cast<__nv_bfloat16*>(dy), s);
    hash_chunks_kernel<<<1024, 1, 0, s>>>(reinterpret_cast<const unsigned short*>(dy), size_t(M) * N, dchunks);
    hash_reduce_kernel<<<1, 1, 0, s>>>(dchunks, 1024, douthash);
    CK(cudaStreamSynchronize(s));
    uint64_t oh = 0;
    CK(cudaMemcpy(&oh, douthash, 8, cudaMemcpyDeviceToHost));
    std::vector<unsigned long long>& stage = it == 0 ? stage0 : stage1;
    CK(cudaMemcpy(stage.data(), stage_ptr, tot_entries * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    if (it == 0) {
      out0 = oh;
      printf("launch 0 out=%016x (baseline)\n", oh);
      continue;
    }
    int sdiff = 0, prediff = 0, postdiff = 0, first_blk = -1, first_chunk = -1, first_pre = -1, first_post = -1;
    for (int b = 0; b < grid; ++b) {
      for (int c = 0; c < 16; ++c)
        if (stage1[size_t(b) * 16 + c] != stage0[size_t(b) * 16 + c]) {
          ++sdiff;
          if (first_blk < 0) {
            first_blk = b;
            first_chunk = c;
          }
        }
      for (int t = 0; t < 256; ++t) {
        if (stage1[(size_t(1 << 20) + size_t(b) * 256 + t)] != stage0[(size_t(1 << 20) + size_t(b) * 256 + t)]) {
          ++prediff;
          if (first_pre < 0) first_pre = b * 256 + t;
        }
        if (stage1[(size_t(1 << 20) + size_t(1 << 24) + size_t(b) * 256 + t)] !=
            stage0[(size_t(1 << 20) + size_t(1 << 24) + size_t(b) * 256 + t)]) {
          ++postdiff;
          if (first_post < 0) first_post = b * 256 + t;
        }
      }
    }
    printf("launch %d outMATCH=%d stage_diffs=%d pre_diffs=%d post_diffs=%d", it, oh == out0, sdiff, prediff,
           postdiff);
    if (first_pre >= 0) printf(" firstPre blk=%d tid=%d", first_pre / 256, first_pre % 256);
    if (first_post >= 0) printf(" firstPost blk=%d tid=%d", first_post / 256, first_post % 256);
    if (first_blk >= 0)
      printf(" first blk=%d (mt=%d nt=%d) chunk=%d", first_blk, first_blk / n_tiles, first_blk % n_tiles, first_chunk);
    printf("\n");
    fflush(stdout);
    stage0 = stage1;
    out0 = oh;
  }
  return 0;
}

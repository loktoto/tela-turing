// Attention stage-dump hunt: back-to-back launches, per-launch per-block stage checksums
// plus output hashes. Stage diffs => staging writes; stage same + output diff => reads/MMA.
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace h3::attn;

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

int main() {
  const int rows = 29160, heads = 56, hd = 128;
  const int warps = 12, stages = 3;
  const int row_blocks = (rows + warps * 16 - 1) / (warps * 16);
  const int grid = row_blocks * heads;
  const int L = 24;
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  Device dev{prop.multiProcessorCount, prop.sharedMemPerMultiprocessor, size_t(prop.l2CacheSize)};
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
  Source src{};
  src.q = dq, src.k = dk, src.v = dv;
  src.row_stride = heads * hd, src.head_stride = hd;
  src.input = Input::normed;
  src.queries = rows;
  src.eps = 1e-6f;
  const Path path = Path::mma_int8;
  const std::size_t ws_bytes = dense_bytes(path, rows, heads);
  void* ws = nullptr;
  CK(cudaMalloc(&ws, ws_bytes));
  DenseOperands ops = carve_dense(path, ws, rows, heads);
  Shape shape{warps, stages};
  cudaStream_t s;
  CK(cudaStreamCreate(&s));

  unsigned long long* stage_base = nullptr;
  CK(cudaMalloc(&stage_base, size_t(grid) * L * sizeof(unsigned long long)));
  uint64_t *dchunks = nullptr, *douthash = nullptr;
  CK(cudaMalloc(&dchunks, 1024 * sizeof(uint64_t)));
  CK(cudaMalloc(&douthash, L * sizeof(uint64_t)));
  printf("grid=%d blocks=%d launches=%d\n", grid, row_blocks, L);
  fflush(stdout);

  for (int i = 0; i < L; ++i) {
    set_attn_dbg_hash_ptr(stage_base + size_t(i) * grid);
    prepare_dense(path, src, order, rows, heads, ops, s);
    run_dense(path, src, order, rows, heads, ops, shape, out, s);
    hash_chunks_kernel<<<1024, 1, 0, s>>>(reinterpret_cast<const unsigned short*>(out), n_el, dchunks);
    hash_reduce_kernel<<<1, 1, 0, s>>>(dchunks, 1024, douthash + i);
  }
  CK(cudaStreamSynchronize(s));

  std::vector<uint64_t> ohs(L);
  CK(cudaMemcpy(ohs.data(), douthash, L * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  std::vector<unsigned long long> all(size_t(grid) * L);
  CK(cudaMemcpy(all.data(), stage_base, size_t(grid) * L * sizeof(unsigned long long), cudaMemcpyDeviceToHost));

  int events = 0;
  for (int i = 1; i < L; ++i) {
    if (ohs[i] == ohs[0]) continue;
    ++events;
    const unsigned long long* s0 = &all[0];
    const unsigned long long* si = &all[size_t(i) * grid];
    int sdiff = 0, fblk = -1;
    for (int b = 0; b < grid; ++b)
      if (si[b] != s0[b]) {
        ++sdiff;
        if (fblk < 0) fblk = b;
      }
    printf("launch %d OUT-DIFF stage_blk_diffs=%d", i, sdiff);
    if (fblk >= 0) printf(" first blk=%d (rowblk=%d head=%d)", fblk, fblk % row_blocks, fblk / row_blocks);
    printf("\n");
    fflush(stdout);
  }
  printf("events=%d/%d launches\n", events, L);
  return 0;
}

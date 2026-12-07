// Standalone validation of the sm_75 MMA emulation against a CPU matmul.
// Packs A/B into the documented PTX fragment layout, runs the emulation,
// unpacks D, and compares to the plain CPU product. If they match, the
// fragment layout + emulation reproduce the real mma semantics.
#include "kernels/common/mma_emul.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

using namespace h3::mma_emul;

static int rand_s8() { return (rand() % 255) - 127; }
static int rand_s4() { return (rand() % 15) - 7; }

// --------------------------- s8 m16n8k32 -----------------------------------
__global__ void test_s8(const int8_t* A, const int8_t* B, int32_t* D) {
  int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  auto pack = [](const int8_t* v) {
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i) w |= uint32_t(uint8_t(v[i])) << (8 * i);
    return w;
  };
  uint32_t a[4], b0, b1;
  int8_t tmp[4];
  for (int i = 0; i < 4; ++i) tmp[i] = A[g * 32 + 4 * t4 + i];
  a[0] = pack(tmp);
  for (int i = 0; i < 4; ++i) tmp[i] = A[(g + 8) * 32 + 4 * t4 + i];
  a[1] = pack(tmp);
  for (int i = 0; i < 4; ++i) tmp[i] = A[g * 32 + 16 + 4 * t4 + i];
  a[2] = pack(tmp);
  for (int i = 0; i < 4; ++i) tmp[i] = A[(g + 8) * 32 + 16 + 4 * t4 + i];
  a[3] = pack(tmp);
  for (int i = 0; i < 4; ++i) tmp[i] = B[(4 * t4 + i) * 8 + g];
  b0 = pack(tmp);
  for (int i = 0; i < 4; ++i) tmp[i] = B[(16 + 4 * t4 + i) * 8 + g];
  b1 = pack(tmp);
  int32_t d[4] = {0, 0, 0, 0};
  mma_s8_m16n8k32<false, true>(d, a, b0, b1);
  D[g * 8 + 2 * t4] = d[0];
  D[g * 8 + 2 * t4 + 1] = d[1];
  D[(g + 8) * 8 + 2 * t4] = d[2];
  D[(g + 8) * 8 + 2 * t4 + 1] = d[3];
}

// --------------------------- s4 m16n8k64 -----------------------------------
__global__ void test_s4(const int8_t* A, const int8_t* B, int32_t* D) {
  int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  auto pack = [](const int8_t* v) {
    uint32_t w = 0;
    for (int i = 0; i < 8; ++i) w |= uint32_t(uint8_t(v[i]) & 0xF) << (4 * i);
    return w;
  };
  uint32_t a[4], b0, b1;
  int8_t tmp[8];
  for (int i = 0; i < 8; ++i) tmp[i] = A[g * 64 + 8 * t4 + i];
  a[0] = pack(tmp);
  for (int i = 0; i < 8; ++i) tmp[i] = A[(g + 8) * 64 + 8 * t4 + i];
  a[1] = pack(tmp);
  for (int i = 0; i < 8; ++i) tmp[i] = A[g * 64 + 32 + 8 * t4 + i];
  a[2] = pack(tmp);
  for (int i = 0; i < 8; ++i) tmp[i] = A[(g + 8) * 64 + 32 + 8 * t4 + i];
  a[3] = pack(tmp);
  for (int i = 0; i < 8; ++i) tmp[i] = B[(8 * t4 + i) * 8 + g];
  b0 = pack(tmp);
  for (int i = 0; i < 8; ++i) tmp[i] = B[(32 + 8 * t4 + i) * 8 + g];
  b1 = pack(tmp);
  int32_t d[4] = {0, 0, 0, 0};
  mma_s4_m16n8k64(d, a, b0, b1);
  D[g * 8 + 2 * t4] = d[0];
  D[g * 8 + 2 * t4 + 1] = d[1];
  D[(g + 8) * 8 + 2 * t4] = d[2];
  D[(g + 8) * 8 + 2 * t4 + 1] = d[3];
}

// --------------------------- bf16 m16n8k16 ---------------------------------
__global__ void test_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, float* D) {
  int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  auto pack2 = [](const __nv_bfloat16* x, const __nv_bfloat16* y) {
    uint32_t w = 0;
    w |= uint32_t(reinterpret_cast<const uint16_t&>(x[0]));
    w |= uint32_t(reinterpret_cast<const uint16_t&>(y[0])) << 16;
    return w;
  };
  uint32_t a[4], b0, b1;
  a[0] = pack2(&A[g * 16 + 2 * t4], &A[g * 16 + 2 * t4 + 1]);
  a[1] = pack2(&A[(g + 8) * 16 + 2 * t4], &A[(g + 8) * 16 + 2 * t4 + 1]);
  a[2] = pack2(&A[g * 16 + 2 * t4 + 8], &A[g * 16 + 2 * t4 + 9]);
  a[3] = pack2(&A[(g + 8) * 16 + 2 * t4 + 8], &A[(g + 8) * 16 + 2 * t4 + 9]);
  b0 = pack2(&B[(2 * t4) * 8 + g], &B[(2 * t4 + 1) * 8 + g]);
  b1 = pack2(&B[(2 * t4 + 8) * 8 + g], &B[(2 * t4 + 9) * 8 + g]);
  float d[4] = {0, 0, 0, 0};
  mma_f16_m16n8k16<true>(d, a, b0, b1);
  D[g * 8 + 2 * t4] = d[0];
  D[g * 8 + 2 * t4 + 1] = d[1];
  D[(g + 8) * 8 + 2 * t4] = d[2];
  D[(g + 8) * 8 + 2 * t4 + 1] = d[3];
}

template <class T> T* dalloc(size_t n) { T* p; cudaMalloc(&p, n * sizeof(T)); return p; }

int main() {
  srand(7);
  int fails = 0;

  {  // s8
    std::vector<int8_t> A(16 * 32), B(32 * 8);
    for (auto& x : A) x = rand_s8();
    for (auto& x : B) x = rand_s8();
    std::vector<int32_t> D(16 * 8, 0), R(16 * 8, 0);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        long s = 0;
        for (int k = 0; k < 32; ++k) s += int(A[m * 32 + k]) * int(B[k * 8 + n]);
        R[m * 8 + n] = int32_t(s);
      }
    auto dA = dalloc<int8_t>(A.size()), dB = dalloc<int8_t>(B.size());
    auto dD = dalloc<int32_t>(D.size());
    cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice);
    test_s8<<<1, 32>>>(dA, dB, dD);
    cudaDeviceSynchronize();
    cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (size_t i = 0; i < D.size(); ++i) bad += (D[i] != R[i]);
    printf("s8  m16n8k32 : %s (%d/%zu mismatches)\n", bad ? "FAIL" : "PASS", bad, D.size());
    fails += bad != 0;
    cudaFree(dA); cudaFree(dB); cudaFree(dD);
  }

  {  // s4
    std::vector<int8_t> A(16 * 64), B(64 * 8);
    for (auto& x : A) x = rand_s4();
    for (auto& x : B) x = rand_s4();
    std::vector<int32_t> D(16 * 8, 0), R(16 * 8, 0);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        long s = 0;
        for (int k = 0; k < 64; ++k) s += int(A[m * 64 + k]) * int(B[k * 8 + n]);
        R[m * 8 + n] = int32_t(s);
      }
    auto dA = dalloc<int8_t>(A.size()), dB = dalloc<int8_t>(B.size());
    auto dD = dalloc<int32_t>(D.size());
    cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice);
    test_s4<<<1, 32>>>(dA, dB, dD);
    cudaDeviceSynchronize();
    cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (size_t i = 0; i < D.size(); ++i) bad += (D[i] != R[i]);
    printf("s4  m16n8k64 : %s (%d/%zu mismatches)\n", bad ? "FAIL" : "PASS", bad, D.size());
    fails += bad != 0;
    cudaFree(dA); cudaFree(dB); cudaFree(dD);
  }

  {  // bf16
    std::vector<__nv_bfloat16> A(16 * 16), B(16 * 8);
    for (auto& x : A) x = __float2bfloat16((rand() % 200 - 100) / 32.f);
    for (auto& x : B) x = __float2bfloat16((rand() % 200 - 100) / 32.f);
    std::vector<float> D(16 * 8, 0), R(16 * 8, 0);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        float s = 0;
        for (int k = 0; k < 16; ++k)
          s += __bfloat162float(A[m * 16 + k]) * __bfloat162float(B[k * 8 + n]);
        R[m * 8 + n] = s;
      }
    auto dA = dalloc<__nv_bfloat16>(A.size()), dB = dalloc<__nv_bfloat16>(B.size());
    auto dD = dalloc<float>(D.size());
    cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size() * 2, cudaMemcpyHostToDevice);
    test_bf16<<<1, 32>>>(dA, dB, dD);
    cudaDeviceSynchronize();
    cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (size_t i = 0; i < D.size(); ++i) bad += (fabsf(D[i] - R[i]) > 1e-2f);
    printf("bf16 m16n8k16: %s (%d/%zu mismatches)\n", bad ? "FAIL" : "PASS", bad, D.size());
    fails += bad != 0;
    cudaFree(dA); cudaFree(dB); cudaFree(dD);
  }

  printf("RESULT: %s\n", fails ? "FAIL" : "ALL PASS - emulation matches reference matmul");
  return fails ? 1 : 0;
}

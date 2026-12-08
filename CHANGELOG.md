# Changelog

All notable changes to this fork. Upstream history lives in the original repo.

## [Unreleased] - Turing (sm_75) support

### Added
- `native/src/kernels/common/mma_emul.cuh`: warp-shuffle emulation of
  `mma.m16n8k32.s8`, `mma.m16n8k64.s4`, `mma.m16n8k16.f16|bf16`.
- `native/tools/mma_emul_test.cu`: numerical validation vs a CPU matmul.
- `docs/TURING.md`, `ATTRIBUTION.md`, this changelog.

### Changed
- On `sm_75`, route the W4A8 MLP through a 64 KiB DualSwiGLU GEMM and separate quantization instead of the larger fused path ([implementation](https://github.com/loktoto/tela-turing/commit/417b6b1050685c320d386a5ec6f5f225703b3222)). End-to-end output on the current revision remains unverified.
- `native/src/kernels/attn/common/ptx.cuh`: cp.async fallback + MMA routing.
- `native/src/kernels/attn/spark/layout.cuh`: cp.async fallback.
- `native/src/kernels/linear/int4_common.cuh`: cp.async fallback + MMA routing.
- `native/src/kernels/attn/dense.cu`: scalar attention fallback (`H3_TURING_NAIVE`).
- `native/src/kernels/flash/flash.cu`: scalar flash-attention fallback.
- `native/CMakeLists.txt`: define `H3_TURING_NAIVE` and `--ptxas-options=-O1` for sm_75.

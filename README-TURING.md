# tela — Turing (sm_75) port

This branch adds support for **NVIDIA Turing (sm_75, RTX 20xx)** GPUs, which the
upstream `sfumato-ai/tela` binaries do not support (they ship `sm_86/sm_89/sm_120`
kernels only).

## What changed

| File | Change |
|---|---|
| `native/src/kernels/common/mma_emul.cuh` | **new** — warp-shuffle emulation of `mma.m16n8k32.s8`, `mma.m16n8k64.s4`, `mma.m16n8k16.f16/bf16` matching the PTX fragment layout |
| `native/src/kernels/attn/common/ptx.cuh` | `cp.async` sync fallback; MMA helpers route to `mma_emul` when `__CUDA_ARCH__ < 800` |
| `native/src/kernels/attn/spark/layout.cuh` | `cp.async` sync fallback |
| `native/src/kernels/linear/int4_common.cuh` | `cp.async` sync fallback; `mma_s4/m16n8k64`, `mma_s8/m16n8k32`, `mma_bf16/m16n8k16` route to `mma_emul` |
| `native/src/kernels/attn/dense.cu` | scalar attention fallback (`H3_TURING_NAIVE`) |
| `native/src/kernels/flash/flash.cu` | scalar flash-attention fallback (`H3_TURING_NAIVE`), keeps scalar `prepare_kernel` |
| `native/CMakeLists.txt` | defines `H3_TURING_NAIVE` when `75` is in `CMAKE_CUDA_ARCHITECTURES` |

## Build

```
cmake -S native -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCUDAToolkit_ROOT=<cuda> -DCMAKE_CUDA_COMPILER=<cuda>/bin/nvcc \
  -DH3_TESTS=OFF
cmake --build build --parallel
```

## Correctness

`native/../sm75_poc/mma_emul_test.cu` validates each emulated MMA against a CPU
matmul using the documented fragment layout:

```
s8  m16n8k32 : PASS (0/128 mismatches)
s4  m16n8k64 : PASS (0/128 mismatches)
bf16 m16n8k16: PASS (0/128 mismatches)
```

## Performance note

The emulation is correct but **much slower** than hardware tensor cores: each MMA
becomes hundreds of warp shuffles. It is a compatibility path, not a speed path.

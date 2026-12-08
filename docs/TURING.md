# Turing (sm_75) port

This document describes the sm_75 compatibility layer added on top of
[sfumato-ai/tela](https://github.com/sfumato-ai/tela) (© ScrapeGraphAI Inc., BSL-1.1).

## Why

Upstream binaries and `CMAKE_CUDA_ARCHITECTURES 86 89 120` do not include Turing.
sm_75 lacks: `cp.async`, `mma.m16n8k16/32/64`, bf16 MMA and FP8.

## Files

| File | Change |
|---|---|
| `native/src/kernels/common/mma_emul.cuh` | native INT8/FP16 MMA decomposition with compatibility fallbacks |
| `native/src/kernels/attn/common/ptx.cuh` | cp.async + MMA fallback |
| `native/src/kernels/attn/spark/layout.cuh` | cp.async fallback |
| `native/src/kernels/linear/int4_common.cuh` | cp.async + MMA fallback |
| `native/src/kernels/attn/dense.cu` | scalar attention |
| `native/src/kernels/flash/flash.cu` | scalar flash attention |
| `native/CMakeLists.txt` | `H3_TURING_NAIVE`, ptxas `-O1` |

## Emulated MMA layout (lane = tid&31, g = lane>>2, t4 = lane&3)

- D (16x8): d0=(g,2t4) d1=(g,2t4+1) d2=(g+8,2t4) d3=(g+8,2t4+1)
- m16n8k32 A: a0=(g,k=4t4..) a1=(g+8,..) a2=(g,k=16+4t4..) a3=(g+8,..)
- m16n8k32 B: b0=(k=4t4..,col=g) b1=(k=16+4t4..,col=g)
- m16n8k64 A: 8 s4/reg, k=8t4 / 32+8t4 ; B: b0 k=8t4, b1 k=32+8t4
- m16n8k16 A: 2 f16/reg, k=2t4,2t4+1 / +8 ; B: b0 k=2t4,2t4+1, b1 k=2t4+8

## Validation

[`native/tools/mma_emul_test.cu`](../native/tools/mma_emul_test.cu) packs A/B per the layout, runs the emulation, unpacks D and compares against a CPU matmul. From the repository root, compile it with `nvcc -arch=sm_75 -I native/src native/tools/mma_emul_test.cu -o mma_emul_test`, then run the generated executable. The following result is from an earlier RTX 2080 Ti run, not verification of the current revision:

```
s8  m16n8k32 : PASS (0/128 mismatches)
s4  m16n8k64 : PASS (0/128 mismatches)
bf16 m16n8k16: PASS (0/128 mismatches)
```

## Current native paths and caveats

The [native Tensor Core change](https://github.com/loktoto/tela-turing/commit/840977fa32655e284048b0165907b3845c00e370) added `m8n8k16.s8` and `m16n8k8.f16` instructions. Other forms retain compatibility paths; do not assume every operation is native. The earlier warp-shuffle design is retained above for historical context. Warp-uniform MMA calls remain required.

## Earlier shared-memory blocker (sm_75)

In the initial port, the `w4a8` GEMM kernel (`native/src/kernels/linear/w4a8_gemm.cu`) needs
`static_assert(kSmemBytes == 67840)` bytes of dynamic shared memory, but
Turing caps `cudaDevAttrMaxSharedMemoryPerBlockOptin` at **65536** bytes
(measured on RTX 2080 Ti). The kernel therefore fails at
`cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 67840)` with
`invalid argument`, after models load and the prompt is encoded.

The fork subsequently added an [alternative W4A8 MLP route](https://github.com/loktoto/tela-turing/commit/417b6b1050685c320d386a5ec6f5f225703b3222) using a 64 KiB DualSwiGLU GEMM and separate quantization. The code change is present; a separate [render record](RENDER-SM75.md) documents one successful output, without an exact built revision. Current-revision GPU validation remains outstanding.

### Why the original fused `w4a8_swiglu` path exceeded the limit

`quantize_and_lora_down_256` holds, simultaneously:
- `sX0` = 128x128 bf16 SwiGLU half 0 = 32768 B (at offset sizeof(SmemMain))
- `sX1` = 128x128 bf16 SwiGLU half 1 = 32768 B (at offset 0)
- `sL0`/`sL1` = LoRA-down weights = 16384 B
- `sSc` = scales = 256 B

Peak = 32768 + 32768 + 16384 + 256 = **82176 B** > 65536 B, independent of
the GEMM staging. Fitting it needs the 256-wide intermediate processed in
64-wide chunks (tile redesign), not a buffer alias.

# Turing (sm_75) port

This document describes the sm_75 compatibility layer added on top of
[sfumato-ai/tela](https://github.com/sfumato-ai/tela) (© ScrapeGraphAI Inc., BSL-1.1).

## Why

Upstream binaries and `CMAKE_CUDA_ARCHITECTURES 86 89 120` do not include Turing.
sm_75 lacks: `cp.async`, `mma.m16n8k16/32/64`, bf16 MMA and FP8.

## Files

| File | Change |
|---|---|
| `native/src/kernels/common/mma_emul.cuh` | new: MMA emulation |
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

`native/tools/mma_emul_test.cu` packs A/B per the layout, runs the emulation,
unpacks D and compares against a CPU matmul. Current result on RTX 2080 Ti:

```
s8  m16n8k32 : PASS (0/128 mismatches)
s4  m16n8k64 : PASS (0/128 mismatches)
bf16 m16n8k16: PASS (0/128 mismatches)
```

## Caveats

- Correctness-first: each MMA becomes hundreds of warp shuffles (slow).
- Assumes warp-uniform (all 32 lanes active) MMA calls.
- A native `m8n8k16.s8` / `m8n8k32.s4` path is the intended speed-up.

## Known blocker (sm_75)

Turing caps `cudaDevAttrMaxSharedMemoryPerBlockOptin` at **65536 bytes**
(measured on RTX 2080 Ti). These w4a8/int4 kernels are tiled for sm_86's
~100 KB budget and exceed it:

| kernel | dynamic smem | fits 64 KB |
|---|---|---|
| `w4a8_gemm` | 65536 (after patch) | yes |
| `w4a8_swiglu` | 98688 | **no** |
| `int4_gemm` | 99840 | **no** |
| `int4_swiglu` | 99584 | **no** |
| `int4_quant` | 98304 | **no** |

`w4a8_gemm` was reduced to 65536 by removing the `sA`/`sB` scale buffers
(scales read from global) and the epilogue `+8` padding. The render then
fails on the next kernel, `w4a8_swiglu` (98,688 B), which is the DiT MLP
SwiGLU-quantize step (`linear.cpp: Kind::w4a8 -> multiply_swiglu`).

Fitting these needs the tile sizes (`kBM`/`kBN`) halved for sm_75, which
touches the MMA microkernel loops and epilogue — a redesign, not a flag.

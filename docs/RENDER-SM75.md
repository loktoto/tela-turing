# Verified render on RTX 2080 Ti (sm_75)

First successful end-to-end render on Turing. Working command:

```
tela render --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-video-dec=int4 \
  --size 0.4mp --frames 17 --steps 4 --seed 1 --audio none \
  --prompt "a red apple on a wooden table" -o outputs/sm75_test.mp4
```

Notes:
- `vae-video-dec=int4` is required. The default `int8` VAE decoder routes through
  `linear::int8::multiply` (CUTLASS `arch::Sm80`, m16n8k32) which is not executable
  on sm_75 (`int8 multiply: Error Internal`). `int4` uses `video_vae_w4a4.cu`
  (34-42 KB shared memory) and works.
- The MLP is forced onto the 64 KB path (DualSwiGLU GEMM + 0-smem quantize) via
  `use_fused_sq=false` under `H3_TURING_NAIVE`, avoiding the 96 KB fused kernel.
- GEMM/attention use native Turing tensor cores (m8n8k16.s8 x4, m16n8k8.f16 x2).

## Measured output

```
codec=h264  width=864  height=480  fps=24  nb_frames=22  duration=0.917s  size=2,494,600 B
frame8 sample: min=1 max=223 mean=65.9  (non-blank)

stages: prompt=24.4s  sample(DiT)=88.2s  decode(VAE)=356.3s  total=469.1s
0.9 s of video at 0.40 MP
```

## Performance optimizations (all verified, non-blank output)

| Optimization | Effect |
|---|---|
| Native Turing MMA (s8/s4/f16/u8, 4x m8n8k16 etc.) | GEMM/decode tensor cores |
| `w4a8` MLP via 64KB DualSwiGLU + 0-smem quantize | avoids 96KB kernel |
| `vae-video-dec=int4` | avoids int8 CUTLASS Sm80 |
| `cp_async16(uint32_t)` sync fallback (was a no-op!) | fixes blank optimized attention |
| Native unsigned `u8.s8` MMA for P*V | fixes blank output (was shuffle) |
| Optimized tensor-core dense attention | DiT 73.85s -> ~20s |
| Text encoder + DiT + VAE models on NVMe (C:) via junction | encode 24.5s -> 5.2s, DiT load 23s -> 7.8s, VAE 7.1s -> 3.6s |

## Measured progression (RTX 2080 Ti sm_75, 17f @ 0.4MP, 4 steps)

```
initial (shuffle mma, SATA, int8 VAE broken)   469.0 s   1.0x
native mma (s8/s4/f16) + int4 VAE               112.2 s   4.2x
+ fixed optimized attention (cp_async16 + u8)     51.7 s   9.1x
+ models on NVMe                                  29.7 s  15.8x
  (enc 5.2  dit 20.5  vae 3.6)
```

Output verified each step: h264 864x480, 22 frames, frame contrast > 100 (non-blank).

## Long clips on sm_75 (measured, verified non-blank)

Same prompt/seed, `--size 0.4mp --steps 4 --quant dit=w4a8 --quant vae-video-dec=int4`, models on NVMe:

| frames | duration | enc | DiT | VAE | total | s per video-second |
|---|---|---|---|---|---|---|
| 17 | 0.71 s | 5.20 | 20.47 | 3.63 | 29.68 s | 41.8 |
| 49 | 2.04 s | 5.07 | 47.49 | 5.91 | 58.85 s | 28.8 |
| 97 | 4.04 s | 5.09 | 92.03 | 9.87 | 107.48 s | 26.6 |
| 185 | 7.71 s | 5.12 | 186.31 | 16.78 | 208.74 s | 27.1 |
| 185 | 7.71 s | 5.09 | 186.83 | 17.25 | 209.65 s | 27.2 |

Throughput is ~27 s per output second for clips of 4 s and longer (attention is O(n^2),
so the short-clip numbers are dominated by fixed costs).

## Honest comparison against the MiniMax-H3 reference workflows

Reference numbers for a 10 s 864x480 clip on a single RTX 2080 Ti 22 GB:

| Workflow | 10 s clip | s per video-second |
|---|---|---|
| MiniMax-H3 fast draft (4-step turbo LoRA) | 5-6 min | 30-36 |
| MiniMax-H3 cached + SageAttention | 7-8 min | 42-48 |
| MiniMax-H3 native INT8, full steps | 9-10 min | 54-60 |
| **tela on sm_75 (measured, extrapolated to 10 s)** | **~271 s** | **27.1** |

So on this GPU tela is roughly **1.1x-2.2x** faster than the reference workflows, not 20x.

### Why 20x is not reachable on this hardware

* 20x against the 300-600 s reference means 15-30 s for a 10 s 480p clip (1.5-3 s per video-second).
* A single DiT step for a 7.7 s clip already costs ~46.5 s (186.3 s / 4 steps).
* Even a hypothetical 1-step model would need ~46 s of DiT + 5 s encode + 17 s VAE = ~68 s (~4.4x),
  and the VAE+encode floor alone is ~22 s.
* The 2080 Ti (sm_75) has no bf16 tensor path and no `m16n8k32`; FP16 tensor throughput is ~53.8 TFLOPS
  vs ~142 TFLOPS on a 3090. The kernels are already native tensor-core, so there is no remaining 10x to find.

## Blank-output guard

Rare VAE decode failures produced an all-black clip (~2-9 KB mp4, frame contrast 0) while the DiT latents were
healthy and deterministic (verified by dumping host-side latent stats: `min ~ -4.1`, `max ~ 3.7`, 0 non-finite in
the video segment). The render path now detects a blank decode, retries the VAE decode once, and hard-fails
instead of writing a black video:

```
[decode] blank output detected after VAE decode; retrying once
```

`[tela:perf]` also prints `dit_latent ... video_nonfinite=...` so non-finite latents are visible immediately.

## Hardware floor for a 10 s 480p clip (why 60 s is out of reach on a 2080 Ti)

Numbers come from the real weight shapes in `minimax-h3-ref2va-int4.safetensors`
(`blocks.N.attn.qkv_proj` 21504x5376, `attn.out_proj` 5376x7168, `mlp.fc1` 28672x5376,
`mlp.fc2` 5376x14336, 50 blocks) and the measured latent size of a 241-frame render.

```
tokens            = 2,799,360 latent floats / 96 (video_patch_proj in-dim) = 29,160
MACs / token / step = 50 blocks x 385.4 M                                   = 19.27 G
FLOPs / step        = 29,160 x 38.54 GFLOP                                 = 1.12 PFLOP
4 steps             =                                                     4.50 PFLOP
```

| | RTX 2080 Ti (sm_75) |
|---|---|
| INT8 tensor peak | 107.6 TOPS |
| INT4 tensor peak | 215 TOPS (unusable: activations are int8, no s8xs4 mma on Turing) |
| DiT at 100% of INT8 peak | **41.8 s** |
| text encoder (measured) | 5.1 s |
| video VAE (measured) | ~22 s |
| **absolute floor** | **~68.9 s** |

Measured today: 19-22 TFLOPS on the DiT, i.e. **18-20% of the INT8 peak**, which is what makes
the real number ~235 s for the DiT. `ptxas -O3` (all kernels except `int4_quant`) only moved the
17-frame DiT from 20.47 s to 19.59 s, so the remaining gap is structural: sm_75 has no `cp.async`,
the 128x256 tile needs the full 64 KB of shared memory (1 CTA/SM, 8 warps), and the per-group
scales are re-read from global memory because the shared-memory scale buffers had to be removed.

**Conclusion:** a 10 s 864x480 clip at 4 steps in 60 s is below the hardware floor of this GPU.
Reaching it needs ~2.6x more INT8 tensor throughput (RTX 3090 class) or fewer steps / tokens /
parameters, which would change the model or the quality.

## BF16 fast path on sm_75 (the biggest single win so far)

`mma.m16n8k16.bf16` does not exist on Turing, and the first port fell back to a warp-shuffle
scalar emulation (320 shuffles + 64 FMAs per instruction). Every rank-32 LoRA epilogue in the DiT
uses that instruction, so the LoRA correction cost more than the whole GEMM.

A BF16 value (8 significant bits) is exactly an FP16 value when it is zero or its exponent is in
[-17, 15], and the `m16n8k8.f16` fragments are exactly the halves of the `m16n8k16` ones, so the
native FP16 instructions form the same products whenever every operand qualifies. The fast path
takes that route and keeps the scalar route for anything else, so the result never depends on the
data range.

Standalone microbenchmark at the real DiT shapes (M = 29,160 tokens, 50 blocks, 4 steps):

```
w4a8 GEMM + rank-32 LoRA, scalar bf16 route : 132.0 s
w4a8 GEMM + rank-32 LoRA, fp16 fast route   :  74.6 s
w4a8 GEMM, no LoRA                          :  66.2 s
```

End to end:

| clip | DiT before | DiT after | total before | total after |
|---|---|---|---|---|
| 17 frames (0.71 s) | 19.59 s | **10.77 s** | 28.64 s | 20.5 s |
| 241 frames (10 s) | 239.07 s | **155.53 s** | 261.8 s | **178.19 s** |

Remaining cost in the 10 s DiT (155.5 s): ~74.6 s of GEMM + LoRA and ~81 s of everything else,
which is dominated by the dense attention kernel. Attention re-reads all of K and V for every
192-row query block (8,512 CTAs x 7.47 MB = 63.6 GB per call, 12.7 TB over the render), so it is
bandwidth bound at ~20.6 s even at peak DRAM throughput; the kernel currently runs ~4x above that.

## Corrected cost model for a 10 s 480p clip (measured, not estimated)

Standalone microbenchmarks at the real shapes (M = 29,160 tokens, 56 heads, 50 blocks, 4 steps):

| stage | measured | achieved | INT8 peak 107.6 TOPS |
|---|---|---|---|
| w4a8 GEMM + rank-32 LoRA | 74.6 s | 60.3 TOPS | 56% |
| dense attention (int8) | 62.0 s | 78.7 TOPS | 73% |
| quantize / norm / gate / residual | ~19 s | bandwidth bound | - |
| video VAE | 16.9 s | - | - |
| text encoder | 5.0 s | - | - |
| **total** | **178.2 s** | | |

Work split (ops): GEMM 4.50 PFLOP, attention **4.88 PFLOP** - full dense attention over 29,160
tokens x 56 heads costs more than every projection in the 50 blocks combined. Temporal windowing
does not reduce it: three 17,085-token windows cost 3 x 17,085^2 > 29,160^2.

### Absolute floor on an RTX 2080 Ti

```
DiT   (9.38 PFLOP) / 107.6 TOPS = 87.2 s   at 100% tensor utilisation
VAE                            = 16.9 s
text encoder                   =  5.0 s
                                  ------
                                  109.1 s
```

**65 s is below that floor**, so it is unreachable on this GPU regardless of kernel quality.
The current 178.2 s is already 61% of the floor. An RTX 3090 (285 TOPS) puts the same work at
~55 s, which is where the 65 s target becomes reachable.

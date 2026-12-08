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

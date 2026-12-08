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

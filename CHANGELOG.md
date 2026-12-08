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

### Fixed (Turing / sm_75)
- Long clips (>=4 s) intermittently produced an all-black MP4: the DiT emitted an all-inf
  latent (`video_nonfinite` == every element) because the text encoder's pinned scratch could be
  released while uploads were still in flight. The encode scope now drains the stream before
  `codecs.finish_encode()` releases it. Verified 3/3 consecutive 185-frame (8 s, 864x480) renders
  after the fix (201.8 s, 205.0 s, 202.9 s), vs 3/5 before.
- The render path now refuses to write a black clip: it retries the VAE decode once and then
  hard-fails with `video VAE decode produced a blank clip twice`.
- `[tela:perf]` now logs `dit_latent ... video_nonfinite=... video_min=... video_max=...` so
  non-finite latents are visible in the first line of the log.

### Changed (Turing / sm_75)
- `ptxas -O3` for every CUDA translation unit except `src/kernels/linear/int4_quant.cu`
  (the one TU where ptxas runs out of memory). 17-frame DiT: 20.47 s -> 19.59 s.
- A poisoned conditioning (all latents non-finite) is now retried once: the pipeline re-encodes
  the prompt and re-runs the DiT instead of emitting a black clip.

### Fixed (root cause of the intermittent all-inf latents)
- `Arena::try_resize` releases and re-allocates whenever the requested size differs, so a slot that
  was placed before the resize dangles and the DiT read a freed block. On sm_75 this showed up as
  every latent being non-finite on long clips (>= 4 s), i.e. an all-black MP4, while short clips were
  fine because their arena never had to grow. A freshly allocated arena is now zeroed, and the render
  path additionally retries once when the video latents are non-finite.

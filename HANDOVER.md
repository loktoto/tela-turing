# Handover — tela on RTX 2080 Ti (sm_75)

> **18 Dec 2026 — handing over.** Read `NEXT_AGENT.md` first: it is the short,
> authoritative brief (mission, current verified state, exact commands, what is
> ruled out, remaining options). The sections below are the chronological
> measurement log and contain older, superseded targets.

## Current workflow, 9 December 2026

Use `D:\Tela\Render-480p.cmd` for normal motion. It runs the local six-step
Pika Flex Ref2VA preset, generates 243 frames at 864×480, then keeps the first
240 at 24 fps. The result is silent and exactly ten seconds long. See
`D:\Tela\CLEAN-480P.md` for commands. The current target is **150 seconds
end to end** with normal motion and preserved quality (an earlier note said
100 s; superseded — see `NEXT_AGENT.md`). Exclude slowed or interpolated clips
from this target. The optional `--fast` and `--smooth`
modes stretch a 73-frame take and are only previews.

The old assessment of `ppg_120.png` below was wrong. The face, shoulders and
cup show obvious double images. The old log shows four steps with no adapter.
The new workflow uses the matching Pika adapter, its six-step LCM schedule,
dense attention and a new prompt for the requested first-person kiss. Since
multiple inputs changed, the results do not isolate the cause of the old haze.
Keep the original coffee prompt in `outputs/pov-prompt.txt` separate from the
new scene in `presets/pov-kiss.txt`.

### Engine changes

- Check the device's opt-in shared memory limit in `int4_quant.cu`. Branch LoRA
  requests normalized outputs, which previously forced an oversized kernel.
  The existing smaller kernel handles both residual modes.
- In `branch.cu`, use tiled Turing MMA for aligned wide LoRA products. Skip
  all-zero weight fragments only for finite activations. The original adapter
  is retained, and the Turing preset uses a separately scaled copy.
- In `mma_emul.cuh`, share the shuffled operands across four sums in the
  scalar fallback. The previous and new implementations matched bit for bit
  on 8,388,608 mixed-exponent test results.
- In `arena.cpp`, finish zeroing a new allocation before handing it to
  nonblocking upload streams. Under GPU load the old LoRA test failed five
  times while the synchronized version passed five times. This does not
  establish that every historical nonfinite-latent failure is fixed.
- The updated EXE and both DLLs are installed in `bin`. The previous versions
  are in `_src/before-pika`. Studio settings were left alone.

### Verification

The eight checks from `sm75_poc/property_tests.cu`, normalized-output parity
with and without residuals, and the expanded rank-384 LoRA test passed.
The old binary reproduced the shared-memory launch failure. Performance lint
passed. The repository-wide strict style scan still flags comments and
duplicate code. Testing was on the local Turing build only.

Use `_src/check_clip.py` to compare decoded frames. A passing arithmetic test
alone does not prove repeatable end-to-end renders. The 73-frame six-step
preview runs differed at the pixel level. Use the full-length native runs for
the user's speed target. GPU activity samples from CUPTI are in
`_src/native-profile.tsv`. Summarize with `_src/sm75_poc/summarize_times.py`.
The last partial buffer may be missing. Use the external wall timer for totals.

### Native 10-second result

| Run | Wall time | DiT time | File in outputs |
| --- | ---: | ---: | --- |
| Six-step reference | 376.40 s | 340.31 s | `POV-480p-native.mp4` |
| Paired shuffles, synchronized arena initialization and zero-weight skipping | 304.43 s | 260.72 s | `POV-480p-clean.mp4` |

Both used the kiss prompt, seed 1, the same scaled Pika adapter, six knots
intervals, W4A8, dense attention, INT4 video decoding and the same encoding
settings. Each delivered 240 distinct frames. The newer run included CUPTI
profiling and a slower model load. Wall time fell 19.1% in these single runs.
The 100-second target remains open.

All 240 decoded frame hashes differed. SSIM was 0.7833 and PSNR 24.13 dB.
The head angle and facial expression vary between takes. These scores measure
pixel agreement and cannot establish equal perceptual quality. The sampled
frames look clear in both versions. Keep both for visual review.

The newer profile recorded 92.84 summed GPU seconds in W4A8 matrix products,
85.81 in dense attention and 71.74 in branch kernels. Eliminating the entire
branch cost alone would still miss the target. Further work should measure
the first two groups on full native clips and preserve the six-step baseline.

## Historical notes before the Pika fix

Written 2026-12-09. Everything below is measured on this machine unless marked otherwise.

## 1. Goal and current status

| Requirement | Status | Evidence |
|---|---|---|
| 10 s 864x480 in <= 140 s | **NOT MET — 150.18 s** | `pov_prefetch_guard.log`: `enc=4.96s dit=129.14s vae=15.62s total=150.18s` |
| No quality/model loss | **MET** | prefetch vs pre-prefetch frames PSNR = `inf` (bit-identical) |
| Clear video (no ghosting/haze) | **MET on the last render** | `ppg_120.png` — single subject, clear face/hair/fabric |
| Delete half the codebase | **NOT POSSIBLE — 79 lines (0.12%) is the safe maximum** | see §5 |
| Property test per fixed bug | **8 tests, all PASS — but they do NOT catch the ghosting bug** | see §4 |
| Implicit invariants proven / counterexamples | **7 listed** | see §6 |

Speed journey (241-frame render, same prompt/seed): 261.8 s -> 178.19 s -> 159.97 s -> **150.18 s**.

## 2. Build / run

```
# build
$vc='C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
cmake -S D:\Tela\_src\tela\native -B D:\Tela\_src\build75j
cmake --build D:\Tela\_src\build75j --parallel 4
# then copy build75j\tela.exe and h3.dll (twice: h3.dll -> h3.dll and tela.dll) into D:\Tela\bin

# render
$env:TELA_MODELS='D:\Tela\models'
D:\Tela\bin\tela.exe render --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-video-dec=int4 --size 0.4mp --frames 241 --steps 4 \
  --seed 1 --audio none --preview off --prompt "..." -o D:\Tela\outputs\NAME.mp4
```

Models live on `C:\Tela-models` behind junctions from `D:\Tela\models` (text_encoders,
diffusion_models, vae). That is what took encode 24.5 s -> 5.0 s and DiT load 23 s -> 5.3 s.

**Kill `seppia` / `seppia-original` before any measurement.** It was running twice during this
session and alone pushed the DiT load from 5 s to 123 s and inflated render times 2-3x.

## 3. What was changed (all in `D:\Tela\_src\tela`)

| Change | File | Effect |
|---|---|---|
| native Turing MMA (s8/s4/f16/u8) | `native/src/kernels/common/mma_emul.cuh` | GEMM/decode on tensor cores |
| `cp_async16(uint32_t)` was a **no-op** on sm_75 | `native/src/kernels/common/l2.cuh` | fixed blank optimized attention |
| native unsigned `u8.s8` for P*V | `mma_emul.cuh` | fixed blank output |
| BF16 `m16n8k16` fast path via `m16n8k8.f16` | `mma_emul.cuh` | 17-frame DiT 19.59 -> 10.77 s |
| w4a8 GEMM register prefetch | `native/src/kernels/linear/int4_common.cuh` | 10 s clip 178.2 -> 158.8 s |
| dense attention register prefetch | `native/src/kernels/attn/dense.cu` | 159.97 -> 150.18 s (see §4 caveat) |
| VAE int4 GEMM register prefetch | `native/src/kernels/linear/int4_gemm.cu` | measured neutral in isolation |
| `ClampDen=true` (was false) | `dense.cu` `store_dense_output` | fixes `l==0 -> 1/0 * 0 = NaN` |
| ptxas `-O3` for all TUs except `int4_quant` | `native/CMakeLists.txt` | ~4% |
| arena zeroed on realloc | `native/src/core/arena.cpp` | did **not** fix the all-inf bug |
| retry once when video latents are non-finite | `native/src/models/h3/pipeline.cpp` | long clips work |
| blank-output guard (retry decode, then hard-fail) | `pipeline.cpp` | never writes a black clip |
| deleted 79 lines of dead code | `dense.cu` | `H3_TURING_NAIVE_LEGACY_ATTN` was never defined |

**Not pushed to GitHub yet:** the last three rows of the table (attention prefetch re-enabled,
`ClampDen`, VAE prefetch, dead-code deletion). Last pushed commit is `2355962` (property tests).

## 4. The unresolved correctness question (highest priority)

The user reported the POV render looked "fizzy and smoky". Two candidate causes, both changed in
the same build, so they were never separated:

1. the attention register prefetch (reverted, then re-enabled in the current build), or
2. the unguarded `inv = 1/l` in `store_dense_output` (`ClampDen=false`), which gives `0 * inf = NaN`
   when a row's softmax denominator is 0. A NaN in the latent is spread by the VAE's 3D convolutions
   and looks exactly like a smoky double exposure.

The last render (attention prefetch **on**, `ClampDen=true`) is clean, so the guard is the likely
fix, but that is not proven. **Controlled A/B still needed:** render the same POV prompt with
`ClampDen=false` + prefetch on, and with `ClampDen=true` + prefetch off.

**The property tests do not catch this.** Running them against a build that re-introduced the
attention prefetch gave 8/8 PASS, including a new `P7` that forces the skipped-tile branch
(4096 rows, one dominant key). So the suite is necessary but not sufficient; the ghosting was
caught by re-rendering and looking at the frames.

## 5. "Delete half the codebase"

```
native/src total                                   63,043 lines
excluded from the sm_75 build (nvfp4/_120a/w4a4_c)  5,829 lines (9.2%)  <- required by sm_80/89/120
provably dead on every architecture                    79 lines (0.12%)  <- deleted and verified
```

The 5,829 excluded lines are **not** deletable: they are what `--quant nvfp4` and the Blackwell
build need. Deleting them breaks other architectures. There is no local git, so a backup of
`dense.cu` before the deletion is at `dense.cu.bak-before-deadcode-delete`.

## 6. Invariants: proven / counterexamples

| Invariant | Status |
|---|---|
| int8 GEMM accumulation fits int32 | **proven**: 127*127*64 = 1,032,256 < 2^31 |
| `i32_div1024` exact | **proven**: needs \|d\| < 2^22 = 4,194,304; max is 1,032,256 |
| bf16 -> fp16 fast path exact | **proven** (P5a/P5b vs CPU, 0/128) |
| GEMM prefix-consistency and determinism | **proven** (P3/P4) |
| attention row-invariance / key-symmetry | **proven** (P1/P2) |
| `cp_async16` fallback moves 16 bytes | **proven** (P6) |
| `Arena::resize` invalidates pointers into it | **counterexample found**: 241-frame first pass produced all-inf latents |
| dense attention `1/l` needs a guard | **counterexample risk, now fixed** (`ClampDen=true`) |

## 7. Where the remaining 10 s could come from

Measured decomposition of the DiT (microbenchmarks, `D:\Tela\_src\sm75_poc`):

```
w4a8 GEMM + rank-32 LoRA   58.8 s   (60-72 TOPS, 56-67% of the 107.6 TOPS int8 peak)
dense attention            56.9 s   (86 TOPS, 80% of peak)
activation quantise         1.2 s   (435-500 GB/s, near the 616 GB/s DRAM peak)
```

Those sum to ~117 s against a measured DiT of 129.1 s, so ~12 s is still unaccounted for. It is not
quantise (measured), not the VAE (15.6 s, measured separately), and not the text encoder (5.0 s).
Finding it needs `nsys`/`ncu`, which are **not installed** — only `nvcc`, `ptxas` and the CUDA
runtime are present under `D:\AI\ninfer-strata-test\.cuda`.

## 8. Files worth opening first

- `D:\Tela\_src\tela\native\src\kernels\attn\dense.cu` — attention, the `ClampDen` guard, the
  prefetch marked `TEMPORARY (bug-reproduction experiment)`
- `D:\Tela\_src\tela\native\src\kernels\linear\int4_common.cuh` — `run_mainloop` with the sm_75
  register prefetch (`load_a`/`store_a`/`load_b`/`store_b`)
- `D:\Tela\_src\tela\native\src\kernels\common\mma_emul.cuh` — all sm_75 MMA mappings
- `D:\Tela\_src\tela\native\src\models\h3\pipeline.cpp` — latent stats, retry, blank guard
- `D:\Tela\_src\tela\native\tools\property_tests.cu` — the 8 property tests
- `D:\Tela\_src\sm75_poc\` — `bench_dit.cu`, `bench_attn.cu`, `bench_quant.cu`,
  `test_gemm_consistency.cu`, `property_tests.cu` (benchmarks need
  `D:\Tela\bin` and the CUDA `bin` on `PATH` or they exit with `0xC0000135`)

## 9. Known open bug

241-frame renders intermittently produce an **all-inf latent** on the first DiT pass
(`dit_latent ... video_nonfinite=<every element>`), which the blank guard catches and the retry
recovers from, at the cost of a second DiT pass (~130 s). Arena zeroing did not fix it.
`compute-sanitizer` is not installed, so the out-of-bounds access has not been located.

## Update: LoRA branch scaled-FP16 + register prefetch (measured)

- `lora_down_multi_kernel` and `lora_up_epilogue_kernel` now register-prefetch the next
  K-tile on sm_75 (the synchronous `cp.async` fallback stalled before every tile's compute)
  and convert each stage to FP16 with per-operand power-of-two rescaling
  (`stage_half_scaled` in `native/src/lora/branch.cu`). A few tiny exponents in a stage used
  to force the scalar shuffle fallback for the whole tile; rescaling by 2^p per operand and
  folding 2^(px+pw) back into the accumulator is exact (power-of-two scaling of FP32 values).
  Verified by `sm75_poc/test_branch_gemm.cu` against a double-precision CPU reference
  (max err / sum|terms| <= 2.3e-3 across modes including tiny/huge exponents).
- Microbenchmark (`sm75_poc/bench_branch.cu`, real Pika shapes): 96.7 s -> 26.1 s extrapolated
  for 50 blocks x 6 steps. Full native render: DiT 260.72 s -> 236.17 s, wall 304.43 s ->
  279.05 s (`outputs/POV-480p-clean2*`). Frame 120 inspected: clean, no ghosting.
- Raw MMA peaks measured on this card (`sm75_poc/bench_peak.cu`): INT8 160.6 TOPS,
  INT4 323.3 TOPS, FP16 39.8 TFLOPS (dependent-chain microbenchmark).
  Six-step native work is ~14.4 PFLOP, so even at the measured INT8 peak the DiT alone
  needs ~87 s; a 100 s end-to-end target is below the hardware floor for this workflow.
- `int4_quant.cu` now compiles at ptxas -O2 (was -O1): fused quant kernels 3.43 s -> 3.25 s
  on the 73-frame profile; build succeeds.
- Scale preloading in the w4a8 GEMM rescale was tried and reverted (69.9 s vs 58.8 s
  extrapolated in `bench_dit.cu`): register pressure made it slower.
- cuBLAS paths measured and rejected: cuBLASLt has no INT8 algorithm for sm_75 at these
  shapes, and the FP16/BF16-out variant of `bf16_gemm` ran slower than the scaled tiled
  kernel (35.6 s vs 26.1 s extrapolated in `bench_branch.cu`), so it was removed again.
  cuBLAS FP16 with FP32 output reaches 41-43 TFLOPS on the large-K shapes
  (`bench_cublas2.cu`), but the BF16-output epilogue does not.
- Threadblock swizzle group experiments in the w4a8 GEMM (`map_cta` grp_n) were measured
  with `bench_dit.cu` (rank=32): grp_n=2 -> 63.7 s, grp_n=4 (current) -> 58.8 s,
  grp_n=8 -> 61.9 s extrapolated. grp_n=4 kept.
- Attention shape sweep (`bench_attn.cu`, rows=29160): 8x3 and 12x2 at 275.7 ms vs the
  current 12x3 at 278.4 ms; 16 warps much slower (469-493 ms). No change.
- Raw MMA peaks (`bench_peak.cu`, dependent-chain microbenchmark): FP16 39.8 TFLOPS,
  INT8 160.6 TOPS, INT4 323.3 TOPS. At those sustained peaks the six-step DiT work
  (~14.4 PFLOP) needs ~111 s at 100% utilisation, so a 150 s wall-clock target
  (DiT budget ~108 s after load/encode/VAE) is at the measured hardware floor.
- Attention register-prefetch chunk-count bug found by the new cross-config property
  test (P8 in `native/tools/property_tests.cu`): `load_next`/`store_next` hardcoded two
  16-byte chunks per thread, which only covers the tile when there are >=256 threads.
  The 4-warp shape (128 threads) silently loaded half of each K/V tile (99.7% of outputs
  differed from the 12-warp shape). Chunk counts are now derived from the thread count.
  P8 compares 12x3 vs 8x3 vs 4x2 bit-for-bit and passes after the fix; before the fix it
  failed with 2,089,914 differing elements. Production shapes (12/8 warps) were unaffected.
- W4A8 GEMM rescale breakdown (`bench_dit.cu`, rank=0, 4-step extrapolation):
  full 52.0 s; without B unpack 47.7 s; without rescale arithmetic 26.5 s;
  with constant scales (loads removed, arithmetic kept) 45.6 s.
  So rescale arithmetic ~19.1 s, scale loads ~6.4 s, unpack ~4.3 s.
  Preloading the activation scales into registers (sx only) keeps most of the load
  saving without the register pressure of also preloading weight scales:
  58.8 s -> 56.9 s extrapolated at rank=32, and the full native render improved
  DiT 236.17 s -> 226.78 s (wall 279.05 s -> 261.62 s, POV-480p-clean3).
  The remaining rescale cost is the int32->fp16 conversion and half2 multiply-add
  chain per group; the accumulator register pressure (128 int32 partials plus the
  fp16 accumulator) is what blocks a wider preload.
- FP32-accumulator rescale variant measured and reverted: 143.4 s vs 56.9 s extrapolated
  (`bench_dit.cu` rank=32) with 304-352 B register spills. The half2 accumulator stays.
- Ghosting A/B isolation (coffee prompt, seed 1): at 73 frames the prefetch/ClampDen
  variants A (prefetch on, ClampDen on), B (prefetch on, ClampDen off) and C (prefetch
  off, ClampDen on) are bit-identical (same SHA256 frames). At 241 frames both the
  prefetch-on build (D241) and the prefetch-off build (C241) show the smoky double
  image, with different latents, so neither the attention prefetch nor the denominator
  guard is the sole cause; the trigger is length/timing dependent (consistent with the
  intermittent all-inf latent failures on long clips). The six-step kiss renders at
  241 frames are clean. Root cause remains open.
- Smem scale buffers restored in the w4a8 GEMM (A stages 3 -> 2 to fit the 64 KiB limit,
  `sA`/`sB` scale slots loaded by `issue_scales`, rescale reads shared memory). The first
  version raced: with two A stages the prefetched tile is stored into the buffer just
  consumed, and the next tile's ldmatrix reads raced the stores (P3/P4 failed with
  80,899 / 270,250 differing elements). An sm_75-only barrier after the A-store fixes it
  (P3/P4 pass again). `bench_dit.cu` rank=32: 56.9 s -> 47.7 s extrapolated (4 steps);
  GEMM now 88-103 TOPS by shape.
- The smem-scales/A2 variant above is **corrupt at real DiT shapes** despite passing the
  small-shape property tests: the full six-step render (POV-480p-clean4) shows horizontal
  banding corruption. P3/P4 at N=512,K=1024 did not trigger it. Reverted to the
  sx-preload version (wall 261.62 s). Do not retry A=2 without a real-shape correctness
  test (fc1 shape, M=29160) in the property suite.
- Isolation result for the smem/A2 corruption: with A stages=2 but rescale reading global
  scales (sx-preload version), the real-shape test (`test_gemm_real.cu`, fc1 shape)
  fails with the identical wrong values (21/169 sampled outputs). The bug is in the
  A2 staging itself, not in the shared-memory scales. Reverted to A=3 + sx preload
  (the verified 261.62 s build). A real-shape correctness test now exists in
  `sm75_poc/test_gemm_real.cu` and passes on the restored version.
- A2 staging fixed: with two A stages the prefetched tile kt+2 lands in the buffer just
  consumed, but the second MMA block in the same iteration still reads that buffer.
  Moving `store_a` to the end of the sub-iteration (after both MMA blocks) with a barrier
  before and after it fixes the corruption the real-shape test exposed (21/169 sampled
  outputs bad -> 0/169). Full render: DiT 226.78 s -> 197.23 s, wall 261.62 s -> 231 s
  (`POV-480p-clean5`), 240 distinct frames, frame 120 clean.
- Branch routing experiment: disabling the fast tensor-core branch path on sm_75
  (routing rank-128 adapters through `bf16_gemm`) made the 73-frame DiT slower
  (46.60 s -> 51.59 s), so it was reverted. Current 73-frame profile (six steps):
  W4A8 GEMM 24.7 s, dense attention 7.9 s, LoRA branch ~10.9 s, fused quant ~2.8 s.
- Determinism isolation at 241 frames (coffee prompt, seed 1): with the attention
  prefetch OFF, two identical renders still differ (latent min/max/mean and frame
  hashes all differ), and both show the smoky ghosting. The nondeterminism is
  therefore not (only) in the attention prefetch; it is elsewhere in the long-clip
  path (GEMM prefetch, arena/async uploads, or atomic reductions are candidates).
  At 73 frames the same builds are bit-identical. compute-sanitizer is not installed
  on this machine and Nsight Compute (winget) does not include racecheck.
- GEMM prefetch isolation at 241 frames (coffee prompt): with the w4a8 register
  prefetch OFF, two identical renders still differ in latent stats and frame hashes,
  and both show the smoky ghosting. Combined with the attention-prefetch and
  ClampDen A/B results (all bit-identical at 73 frames), the long-clip nondeterminism
  is not in either prefetch or the denominator guard; candidates are the arena/async
  upload path or floating-point atomic reductions elsewhere in the DiT stack.
  The six-step kiss renders at 241 frames are clean and deterministic-looking.
- Both-prefetches-off isolation (241 frames, coffee): two identical renders still
  differ (latent stats and frame hashes), and both ghost. The nondeterminism is in
  neither prefetch. Remaining candidates: arena/async-upload races at large sizes
  or floating-point atomic reductions (e.g. the qwen3vl attention pooling kernel).
  CUDA Toolkit install for compute-sanitizer was attempted via winget but requires
  administrator elevation (UAC cancelled); racecheck remains unavailable here.
- Fixed-point deterministic accumulation in `reduce_prompt_attn_kernel`: the saliency
  sums now use unsigned fixed-point atomic adds (exact regardless of order) converted
  back to float afterwards. Two identical 241-frame coffee renders still differ after
  this fix, so this kernel was not the (only) nondeterminism source at long lengths.
- Launch-blocking isolation: with CUDA_LAUNCH_BLOCKING=1 (every kernel synchronised),
  two identical 241-frame coffee renders still differ in latent stats and frame hashes.
  The nondeterminism is therefore intra-kernel, not a cross-kernel async/upload race.
  Remaining candidates are intra-kernel races in the original (non-prefetch) pipelines
  or nondeterministic reductions inside library kernels (cuBLASLt split-K in the text
  encoder). compute-sanitizer racecheck would settle it but needs an admin install.
- Same-config determinism retested at 73 frames: two identical coffee renders differ
  in latent stats and frame hashes, so the earlier A/B/C identity at 73 frames was
  luck, not proof of determinism. The nondeterminism exists at all lengths, is
  intra-kernel (launch-blocking does not remove it), is not in either prefetch, the
  denominator guard, or the fixed prompt-attention capture. Remaining candidates:
  library GEMM split-K reductions (text encoder) or uninitialised/stale buffer reads
  in the DiT stack. No float atomicAdd remains in the nn/flash/norm paths (spark
  histogram atomics are integer and unused here).
- Fused-quant bisect blocked: disabling the fused q256 lora_down path in
  `quantize_norm_impl` falls back to `run_lora_down` (cuBLASLt), which fails with
  status 7 on sm_75 shapes. The fused kernels are therefore not easily bisectable
  this way; they also contain no float atomics (direct per-row stores).
- Conditioning-hash isolation (M1/M2, coffee 73f): `cond_hash` over the exact prompt
  conditioning handed to the DiT (states/tags/attn captures) is bit-identical across
  paired renders (states=d7659ce1d609a333), while `dit_latent` still differs. The text
  encoder is deterministic; the nondeterminism is inside the DiT forward pass.
- Fixed-point LoRA partials: the fc2_lora_t float atomicAdd epilogues
  (`epilogue_lora_down_r32`, `swiglu_quant_subtile`) are replaced by exact fixed-point
  integer atomics (`atomic_add_lora_fixed`, scale 2^16) with inverse scaling in
  `reduce_lora_t_r32_kernel` / `cast_f32_to_bf16_kernel`. NOTE: the tested config logs
  `swiglu_quant=OFF(group_rank)`, so this path is inactive there; M3/M4 still differ
  (mean 0.07973 vs 0.07976). The g21 fused-quant kernel audit found correct barriers at
  every smem reuse. Remaining nondeterminism is in an active-path kernel (fused
  quant_norm / W4A8 GEMM / dense attention) at real shapes; P4 determinism is only
  covered at M=2048,N=512,K=1024. Next: real-shape run-twice bit-identity tests
  (fc1 29160x28672x5376) per kernel.
- Real-shape per-kernel determinism (`native/tools/test_det.cu`, run-twice bit-compare,
  PASS all): w4a8 multiply + multiply_swiglu at fc1 29160x28672x5376 (also with rank-32
  lora branch epilogue), fused quantize_norm g21 path (codes/scales/lora_t/norm_out),
  plain quantize at fc2 29160x14336, dense attention prep+run and run at 29160 rows x
  56 heads (12x3 shape), multiply_gate at fc2 29160x5376x14336. Isolated kernels are
  bit-deterministic at real shapes with synthetic data. Float-atomic audit: no
  atomicAdd remains in nn/, models/h3/, lora/ or dense attention (remaining sites are
  offline calibrate/hessian and VAE conv moments). The end-to-end nondeterminism must
  therefore live in untested small kernels (norm/rope/modulation/sampler), data-dependent
  paths (mod ranges, chunked `begin`, gate tables), stale arena reads, or per-run config
  selection. Next: CUPTI kernel-sequence diff between two renders, then per-block hash
  bisection of the first DiT step.
- CUPTI sequence diff (N1/N2, coffee 73f): 6363 launches, 54 distinct kernels, identical
  counts and identical ordered sequence. Per-run kernel/config selection is exonerated.
  cuBLASLt appears only as 9 magma launches clustered at the first DiT blocks (bf16
  swiglu path) plus 3 VAE-decode GEMMs after the latent dump. Paired renders with
  CUBLAS_WORKSPACE_CONFIG=:4096:8 (P1/P2) still differ, so cuBLAS split-K workspace
  configuration is not the (sole) cause. Next: per-block hidden-state hash bisection
  of the first DiT step (env-gated), which localises the divergence to one block.
- Per-block hash bisection (`TELA_BLOCK_HASH=1`, dit.cpp run_dit_blocks_eager + sub-phase
  hashes in run_block/run_full_attn; kernels in dit_embed.cu): paired 73f renders first
  diverge at *different* sites across pairs - (0,3) block-end, (3,14) block-end, step0
  block5 attention-out, step3 block36 mlp-end, step3 block6 qkv-out. Embed output and the
  first blocks are always identical; hashes at a given site take exactly two values across
  runs (binary coin-flip). Varying first-divergence site = timing-sensitive race, not a
  data-deterministic trigger. Prime shared suspects: fused quantize_norm (multi-mod /
  residual path, only single-mod tested in test_det Phase B) and the second
  fused_q256_lora_down variant. `norm::project_kernel` audited clean (per-column threads).
  Next: multi-mod quantize_norm determinism test (Phase G) and/or racecheck.
- test_det Phase G/H (PASS): fused quantize_norm is bit-deterministic run-twice under
  multi-mod ranges, row_mod, non-zero residual gate/y (incl. x writeback), begin-offset
  chunked calls, and in the production non-g21 variant (no residual, smooth_out=nullptr).
  CUPTI inventory correction: the g21 kernel has ZERO launches in this config; production
  uses fused_q256_lora_down_r32_kernel<1,1,0,0> (600x) plus the plain variant (800x).
  fold_smooth_lora_down/transpose_scale are load-time elementwise kernels (audited clean).
  Still untested in isolation: dense attention with rope + qk-norm + permuted order at
  73f rows (8820), and GEMM/quantize at 8820-row shapes. Next: Phase I attention-real.
- test_det Phase I/J (PASS): dense attention in real pipeline configuration (unified QKV,
  Input::qkv, rope + q/k norm, random permuted order, queries=8000<rows) at 8820 rows is
  bit-deterministic, as are GEMM/multiply_swiglu and production quantize_norm at 8820 rows
  (tail tiles; scale_stride must be round_up(rows,8) as in production). Every major kernel
  family is now proven deterministic in isolation at both 29160 and 8820 rows. The remaining
  end-to-end race is composition-level: prime suspect is async qkv-stats D2H in plan::finish
  vs host-side plan reads in begin_block/make (binary coin-flip fits a missing wait), or
  nn::Ctx arena slice stale reads. Next: audit wait_d2h call sites vs stats consumers.
- Flake caught in isolation (test_det 2-iter run): multiply rank32 fc1 29 mismatching
  bytes; attn prep+run 5 bytes. Hole scan (0xABAB sentinel): GEMM (rank0/rank32/swiglu)
  and attention write every output element - not unwritten tiles. Focused flake hunt
  (test_flake.cu, M=8820 multiply rank32 x64 pairs): 4/64 iters flaked, each time in a
  SINGLE row within a ~128-216 col band (one output tile): rows 2627, 4019, 539(x2).
  Attention normed at 8820: 0/64. So multiply_swiglu/plain GEMM's rank32 SVD epilogue
  (add_svd_r32 smem staging / ldmatrix A-fragment) intermittently corrupts one row
  fragment (mi/gid lane group). Barriers in add_svd_r32 and the sm75 sync cp.async
  fallback (h3_sync_copy16_pred) audit clean on inspection; next: capture the actual
  wrong values at flake positions (stale-tile values vs scaled/garbage) and run a
  rank0 control loop to confirm the SVD stage is the differentiator.
- Correction: the test_flake rank32 "flakes" were a test artifact - hsx was allocated
  groups*M but the kernel was given scale_stride=round_up(M,8), so scale reads ran past
  the allocation into the adjacent output buffer (race-dependent garbage, 1-2 ULP diffs,
  single-row bands). After fixing the allocation: multiply rank32 0/64, rank0 control
  0/64, attn 0/64. The two test_det flakes at correct allocations (Phase E multiply
  rank32 29B, Phase C attn 5B, ~1/150 compares) remain unexplained and much rarer than
  the artifact. Next: back-to-back hash hunt at the exact Phase E/C configs (29160).
- Back-to-back hunt at exact Phase E config (test_hunt.cu): multiply rank32 @29160
  flakes for real (4 distinct hashes / 48 launches); attention @29160 clean 48/48.
  Small-shape CPU-reference test (test_svd.cu, 256x256x512 rank32): correct vs double
  (maxerr 0.014, identical across 3 runs) - so add_svd_r32 addressing is right and the
  race is large-shape/back-to-back timing only, in the smem stage reuse between
  run_mainloop and add_svd_r32 (no syncthreads between them in gemm_kernel; mainloop
  tail syncthreads covers only pre-rescale reads). Next: sync-vs-back-to-back control
  at 29160, lora_up=nullptr control, and inspect mainloop tail / smem union reuse.
- Control experiments (test_hunt): sync-separated pairs still flake (C1 2/24), so it is
  not launch-overlap timing. lora_up=nullptr control and multiply_swiglu rank32 were
  clean this session; attention @29160 flaked this session (2 hashes/48) after being
  clean in the previous session - both kernel families flake at session-varying rates.
  Shared infrastructure between GEMM mainloop and dense attention points at the sm75
  synchronous cp.async staging (h3_sync_copy16_pred / l2 cp_async16 fallback) plus
  ldmatrix smem reads, or the register-prefetch store_a/store_b/store_next smem reuse
  discipline (store_a got an extra barrier in the A2 fix; store_b asymmetries remain
  to audit). Next: position+value capture for both GEMM and attention flakes at 29160
  in sync-pair mode, then audit the implicated staging path.
- E5 refuted: ptxas -O2 for w4a8_gemm.cu did NOT fix the hunt (rerun flaked: M1 5 hashes,
  C1 1/24, attn 2 hashes; renders still diverge) and costs ~20% speed. Reverted to -O3.
- E6 direct-global SVD (no smem staging, both plain and dual): CPU-ref correct
  (test_svd plain+swiglu PASS) and plain-path hunt clean in 2 sessions, but dual path
  flaked once (C3 2 hashes) and DiT slows ~50% (34.3s vs 22.7s @73f). Too slow to keep;
  smem staging restored. E7 (plain C++ stores for issue) still flaked (9 hashes), so
  the race is not the asm store path. Remaining suspects: ldmatrix fragment reads in
  mma_bf16_stage_r32, or fence semantics between st.shared writes and ldmatrix reads.
  Next diagnostics: E8 __threadfence_block() before MMA reads; E9 scalar smem fragment
  assembly bypassing ldmatrix. W2 render died silently mid-DiT once (no CUDA error text);
  W1 with same binary completed - treat as transient unless it recurs.
- E8/E9 diagnostics: __threadfence_block() before MMA reads did not fix (M1 4 hashes);
  scalar smem fragment assembly bypassing ldmatrix (E9) is CPU-correct (test_svd PASS)
  but C1 sync pairs still flaked 1/24, so ldmatrix alone is not the culprit either.
  E9 reverted to the ldmatrix original. compute-sanitizer obtained without admin via
  pip package nvidia-cuda-sanitizer-api (D:\Tela\_src\sanitizer_pkg, v2026.4.0), but
  racecheck on Windows/WDDM requires the GPU debugger interface registry keys
  (HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\EnableDebugInterface=1 and
  HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger\EnableInterface=1) which need an
  administrator - blocked pending user approval. Runner: D:\Tela\_src\run_race.ps1
  (CUDA_PATH + bin\x86_64 on PATH; DLLs also copied beside exe). test_race.cu is the
  single-launch multiply+swiglu rank32 probe.
- P9 added to native/tools/property_tests.cu: fixed-point LoRA accumulation exactness
  (257 blocks atomic-adding into one buffer == CPU int64 integer-scale sum, bit-identical
  across launches). Full suite 10/10 PASS (P1,P2,P7,P8,P3,P4,P5a,P5b,P6,P9) rebuilt via
  run_prop.ps1 flags. Racecheck remains blocked on the two admin registry keys
  (HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\EnableDebugInterface=1 and
  HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger\EnableInterface=1); verified unset.
  Once set, run D:\Tela\_src\run_race.ps1 (sanitizer via pip package, CUDA_PATH set).
- Racecheck (admin regkeys set by user): 0 hazards on multiply+swiglu rank32 and on
  dense attention single launches @8820 (test_race.cu/test_race2.cu via pip-installed
  compute-sanitizer 2026.4.0, no UAC needed for the tool itself). Memcheck: 0 errors
  (no OOB/misaligned). map_cta tile mapping proven bijective by construction (incl.
  partial last group + serpentine flip). Remaining suspects: divergent-barrier UB
  (synccheck running), uninitialized arena reads in the full pipeline (initcheck on a
  real render), or the bf16 MMA core itself (E6 direct-global bypass was clean x2
  sessions but ~50% slower DiT; E9 kept the MMA core and still flaked 1/24).
- Synccheck clean (0 errors) on multiply+swiglu+attention @8820. E10 (scalar FMA from
  smem stage, bypassing ldmatrix+MMA core, CPU-correct) still flaked - and C2
  (lora_up=nullptr, SVD skipped) flaked for the first time (5 hashes/48) in the same
  session. Flake rates vary strongly per session (thermal/clock state?), which
  confounds single-session diagnostics: E5/E6/E9 "clean" sessions may be luck.
  E10 reverted; tree back to original staging+ldmatrix. Next decisive steps:
  racecheck at 29160 (slow), clock-locked hunt sessions (admin), or accept the
  session-variance and fix by construction (direct-global SVD + mainloop audit).
- E11 stage-dump (per-block SVD smem checksums via GemmArgs stage_hash hook, nullptr in
  production): 48/48 launches clean in one session (stage and output both identical).
  Inconclusive: flake rates vary per session and the dump loop itself perturbs timing.
  Hooks kept in tree (zero cost when stage_hash=nullptr). Sanitizers all clean at
  8820 (racecheck/memcheck/synccheck/initcheck) and racecheck clean at 29160 GEMM.
  Remaining hypotheses: ldmatrix read path, mainloop store_a/store_b barrier asymmetry,
  or session/clock-dependent timing windows. Decision pending: accept staging version
  + move to speed work, ship direct-global SVD (slow), or keep hunting with E11.
- Speed baseline re-measured: GEMM 87-95 TOPS (fc1 94.8), attention 289ms/84 TOPS @29160
  (12x3 already optimal in shape sweep; 8x4 crashes). Attention register-prefetch OFF
  experiment: 312ms vs 289ms ON - prefetch kept (reverted, bench+property tests re-verified
  289.87ms, 10/10 PASS). DiT budget @6 steps ~197s = GEMM ~74s + attention ~87s + other
  ~36s; reaching <=108s needs ~130+ TOPS on both GEMM and attention (structural work,
  not shape tuning). Race hunt remains open (session-varying flake rates).
- Attention ablation: skipping PvInt8::pv_accum entirely leaves attend time unchanged
  (291.78ms vs 289.87ms baseline @29160, 12x3) - the dense kernel is bound by K/V smem
  staging (global->shared traffic ~94GB per attend call, ~325GB/s effective), not by PV
  MMA. Speed lever is therefore larger query tiles (fewer redundant K/V loads per query
  row) or better L2 reuse via block scheduling, not MMA throughput. Prefetch-off was
  slower (312ms). GEMM at 87-95 TOPS. DiT @6 steps ~ GEMM 74s + attn 87s + other ~36s;
  <=108s needs structural work on staging/tile sizes, not shape tuning (exhausted).
- Serpentine experiment: bench_dit with serpentine OFF measured 1.5-3% faster on all
  shapes (fc1 93.4 vs 94.8ms) but that was a cross-session comparison; a 73f render
  under OFF measured dit=26.98s vs 22.67s historical baseline (thermal/clock variance
  across sessions is +-20%, same confound as the flake hunt rates). Inconclusive:
  reverted to serpentine ON (shipped configuration). Proper A/B needs same-session
  alternating builds. Attention remains staging/bandwidth bound (PV ablation);
  query-tile enlargement via warps was already slower at 16 warps in sweep.
- Serpentine same-session A/B resolved (bench_dit x3 each, tight variance): OFF wins
  every shape (qkv 74.2 vs 75.7ms, out 24.2 vs 25.4ms, fc1 93.3 vs 94.3ms, fc2 49.4 vs
  51.1ms; GEMM-only 48.2s vs 49.3s @4 steps). Serpentine now permanently OFF on sm_75
  (use_n_serpentine_swizzle returns false; grp_n becomes 8 via map_cta). Earlier
  cross-session render timings (22.7s vs 27.0s @73f) were thermal/clock variance.
  GEMM still 87-96 TOPS, attention 84 TOPS staging-bound; 150s wall needs structural
  tile/staging changes on both, not tuning knobs (grp/shape/prefetch all swept).
- E11 captures (2 flake events): SVD smem stage contents AND tid0 acc-before-SVD were
  bit-identical vs baseline while output differed - issue writes exonerated; fault is
  downstream (ldmatrix reads / MMA core / epilogue, or other warps' mainloop acc which
  tid0-only dump cannot see). E12 per-thread pre/post acc dump: 288 launches clean
  (6 sessions) - instrumentation perturbs timing enough to suppress the race, so
  capture remains elusive; hooks kept (zero cost when stage_hash=nullptr). Sanitizers
  all clean (@8820 all tools, @29160 racecheck). Decision: ship staging version
  (fast, +-1ULP nondeterminism, 6-step renders visually clean) and move to structural
  speed work, or ship direct-global SVD (deterministic plain path, ~50% slower DiT).
- Correction on attention ablations: ablation2 (112ms) was a cross-session clock artifact.
  Same-session evidence: pack_softmax stubbed = 242.00ms vs baseline 241.99ms in the
  adjacent session - pack_softmax and PV are both effectively free; attend time is
  staging/latency bound (sync cp.async fallback loads). All cross-session timing
  comparisons are unreliable on this GPU (thermal clock variance +-20%); future A/B
  must interleave variants within one session (serpentine script pattern).
- Attention grid-order A/B (same session, bench_attn @29160): original dim3(row_blocks,
  heads) median 243.7ms vs swapped dim3(heads, row_blocks) 246.8ms - original wins by
  ~1.3%, kept (already head-grouped scheduling; K/V L2 reuse already ordered). Stages=4
  crashes (smem >96KB optin, invalid config - skip). Attention remains staging-latency
  bound at ~84-100 TOPS depending on clock session; GEMM 87-96 TOPS. Tuning knobs are
  exhausted (shapes/grp/serpentine/prefetch/swizzle all swept); reaching DiT <=108s
  needs structural kernel work beyond this session's remaining budget.
- PTX static analysis of attend_dense<PvInt8,12,3> (dense_ptx.txt via nvcc -ptx):
  main tile loop body ~1100 instructions: 256 MMA (128 QK s8.s8 + 128 PV u8.s8),
  ~600 integer/address ops (add.s32 184, mov 230, shifts/masks ~180), 130 FMA,
  34 ex2, 48 cvt, 48 ldmatrix. Tensor ops are only ~23% of loop instructions; the
  kernel is issue/overhead bound, not MMA or bandwidth bound (consistent with PV-skip
  and pack-stub ablations showing no change, and 16-warp being slower). Next: read
  scores_and_scale for per-iteration address recomputation and hoist offsets; A/B
  same-session with bench_attn. Cross-session timings remain unreliable (+-20%).
- Stages>=4 dispatch cases added then reverted: bench crashes (0xC0000409) - workspace
  sizing (dense_bytes/carve) does not support >3 stages; smem itself would fit
  (~70-87KB). Not pursued: 12x2 ~= 12x3 measured, pipeline depth is not the limiter.
  Tuning knobs now fully swept (warps/stages/grp/serpentine/prefetch/grid-order/Pv
  paths): GEMM 87-96 TOPS, attention 84-101 TOPS (session clock variance +-20%
  dominates small deltas; same-session A/B required). Remaining speed levers are
  structural: scores_and_scale address hoisting, GEMM mainloop B-stage barrier audit
  (also the race suspect), or accepting ~231s wall.
- scores_and_scale address hoist A/B (same session): identical performance
  (241.7/243.7/244.1ms hoisted vs 241.7/242.0/244.1ms original) - the compiler already
  CSEs the swizzle offsets; PTX integer counts were pre-ptxas inflation. Hoisted code
  kept (verified by property tests 10/10). Attention remains staging-latency bound at
  ~100 TOPS in good-clock sessions (84 in cold ones); PV/pack/MMA are all free.
  Remaining structural lever is the sync-copy staging latency itself (sm_75 has no
  cp.async; register prefetch already hides part of it).
- B-prefetch race FIXED (permanent): disabling B-tile register prefetch in the w4a8
  mainloop (synchronous issue_b instead of load_b/store_b) eliminates the hunt flakes
  (6 clean sessions) and makes 73f paired renders bit-identical (V3=V4 latents+frame
  hash). At 241f: 7/8 renders now identical to the majority trajectory (Y1 was the odd
  one pre-fix-pair; Y3-Y6 + Z1/Z2 all identical) - residual flake rate ~1/8 renders,
  likely a second rarer race (attention @29160 hunted flaky in 2/~8 sessions).
  Perf cost of B-off is within session noise (bench_dit fc1 91.3ms in a hot-clock
  session vs 93.3ms B-on in the A/B session). E11/E12 dump hooks remain (null = off).
  Next: hunt attention @29160 for the residual race; speed structural work unchanged.
- Residual 241f race hunt: attention prefetch OFF still flakes (M2 session 2), so the
  dense-attention residual race is not in store_next either. Attn prefetch restored
  (bin verified). Racecheck on single attention launch @29160 running in background
  (sh_25ce14ada001ZKWHn05hA5F3GH, log race29a.log) - result pending. B-off fix remains
  the main determinism win (73f bit-identical, 241f 7/8 identical).
- Racecheck @29160 attention: 0 hazards (all four sanitizers clean at production shape
  for GEMM+attention). Attention stage-dump (E13-attn: per-block K/V+scales smem
  checksum, back-to-back launches): 144 launches clean across 6 sessions - the dump's
  own smem reads suppress the timing window, same as E12 for GEMM. Residual race
  evidence: hunt M2 flakes ~2/8 sessions (prefetch on/off both), 241f renders 7/8
  identical post B-fix. Dump hooks kept in tree (nullptr = zero cost).
- CUDA Graph A/B (same session, 241f 4-step coffee): graph ON dit=133-136s vs OFF
  ~114s historical - graph is SLOWER here (capture overhead amortized over 3 replays
  only, graph replay of 6363 launches has fixed cost). Not adopted.
- Quickest path to <=150s without lowering quality: 4-step 241f totals ~150s wall
  (dit 113.8s + vae 14.8s + enc 5.4s + overhead) - already at target. Six-step
  workflow (clean5) still 231s; closing that gap needs structural kernel work.
- F6a six-step with current bin: dit=238.85s (cold-clock session; historical best
  197.23s). Session clock variance +-20% dominates all small deltas.
- Blur report triage: ab_CG2.mp4 (4-step coffee) confirmed ghosty/blurry by user;
  ab_F6a.mp4 (6-step kiss, current bin) confirmed good. Laplacian sharpness:
  4-step frames 43/36 (f0/f239) vs 6-step 78/52 - the blur is the 4-step schedule
  itself, not a bin regression. Occupancy experiment never entered bin (build stopped
  before copy); bin restored+verified: C6a six-step render is bit-identical to F6a
  (SHA256 467FC326... both, dit_latent identical stats). 4-step ~140s wall does NOT
  meet quality bar; six-step remains 231s best verified (197.23s DiT, hot clock).

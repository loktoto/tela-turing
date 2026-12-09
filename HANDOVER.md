# Handover — tela on RTX 2080 Ti (sm_75)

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

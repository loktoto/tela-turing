# NEXT AGENT — tela on RTX 2080 Ti (sm_75)

Handover written 18 December 2026. The authoritative detailed log is
`HANDOVER.md` in this directory; this file is the short brief. Local tree
`D:\Tela\_src\tela` is authoritative. GitHub mirror: `loktoto/tela-turing`
(BSL-1.1, original work by ScrapeGraphAI / Sfumato AI).

## Mission (user acceptance criteria)

- Render **10 s, 864x480 (0.4 MP), 24 fps** with the **six-step** MiniMax-H3
  Ref2VA + Pika Flex LCM workflow.
- End-to-end wall clock **<= 150 s** on the RTX 2080 Ti (sm_75, 250 W cap).
- **No quality/model downgrade**: same `minimax-h3-ref2va-int4` checkpoint,
  `dit=w4a8`, `vae-video-dec=int4`, Pika adapter, six-step knots
  (`D:\Tela\presets\clean-480p-turing.txt`).
- Output must be clear: no ghosting/blur. The user accepted six-step
  `ab_F6a.mp4` as good and rejected four-step `ab_CG2.mp4` as blurry.
- Don't break anything: 73f renders bit-identical; 241f currently 7/8
  bit-identical (residual flake documented below).

## Status at handover

| Requirement | Status | Evidence |
|---|---|---|
| six-step 10 s 480p <= 150 s | **NOT MET** | best verified wall 231 s (DiT 197.23 s, hot clock); cold sessions 274-290 s |
| quality/model unchanged | MET | preset untouched; F6a/C6a bit-identical |
| clear video (six-step) | MET | F6a user-accepted; C6a bit-identical to F6a; 240/240 unique frames |
| four-step ~140 s | speed met, **quality rejected** | user: `ab_CG2.mp4` bad/blurry; do not ship |
| deterministic 73f | MET | V3=V4 bit-identical |
| deterministic 241f | 7/8 | paired renders, one outlier (Y1) |

The gap is **DiT 197 s -> <= 108 s** (45% faster). Encoder ~5.2 s, VAE
~16.5 s and ~5 s overhead are already small. Four-step (DiT 113.8 s, ~140 s
wall) is the only config that meets 150 s today, and it is visually rejected.

### Verification at handover (V5: restored source -> rebuilt bin)

```
=== BUILD EXIT 0 ===
=== COPIED TO BIN ===
=== V5 exit=0 wall=74.9s ===
dit_latent n=855360 nonfinite=0 zero=0 min=-4.796 max=3.654 mean=0.07973
[tela:perf] ... enc=5.58s dit=43.59s vae=8.76s total=58.31s
V5 mp4  sha256=5BC4EFEAADBEBEED72E9E10FEB382321D05C2A77D9AC427B9D68C9343E98B378
V5 png  sha256=31F67CDACC7F91A51D59ECCDA65265DF1021057025432A5C1FE285DA9DA990EE
VERIFY PASS: bin is bit-identical to the known-good V3/V4 build
```

Six-step clarity evidence (current bin, C6a): `check_clip.py` on the 240-frame
trim gives `240 frames | 240 unique`; F6a was accepted by the user and C6a is
bit-identical to it (mp4 `467FC326...`).

## Current tree / bin state

- The interrupted A-prefetch "+1" experiment was reverted;
  `native/src/kernels/linear/int4_common.cuh` line 950 is back to the single
  `load_a(kt + 2, pf_a0, pf_a1);`.
- `D:\Tela\bin` was rebuilt from the restored source and checked against the
  known-good 73f reference (V5 render, `D:\Tela\outputs\restore_verify.log`):
  **PASS — bit-identical to V3/V4** (mp4 `5BC4EFEA...`, frame-36 PNG
  `31F67CDA...`, latent min=-4.796 max=3.654 mean=0.07973). The V5 run took
  58.3 s (DiT 43.6 s) vs 35.9 s historical — cold clock after the full rebuild,
  same code, bit-identical output. This is the clock-variance trap in action.
- `build75j` is up to date with the restored source.
- The occupancy experiment (`__launch_bounds__(256,2)`) was reverted and never
  reached `bin`; `bench_dit` exited -1 with it. Not a path.

## Build (Windows, VS2022 BuildTools)

```powershell
$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake --build D:\Tela\_src\build75j --parallel 4'
# on success:
Copy-Item D:\Tela\_src\build75j\tela.exe D:\Tela\bin\tela.exe -Force
Copy-Item D:\Tela\_src\build75j\h3.dll  D:\Tela\bin\h3.dll  -Force
Copy-Item D:\Tela\_src\build75j\h3.dll  D:\Tela\bin\tela.dll -Force
```

Ninja timestamp trap: after restoring files from a backup, `touch` them or
ninja will skip the rebuild.

## Verify the bin is still good (73f, ~36-60 s)

Workdir `D:\Tela`; env `TELA_MODELS=D:\Tela\models`,
`TELA_OUTPUT_DIR=D:\Tela\outputs`; `D:\Tela\bin` and the CUDA `bin` on PATH.

```powershell
D:\Tela\bin\tela.exe render --checkpoint minimax-h3-ref2va-int4.safetensors `
  --quant dit=w4a8 --quant vae-video-dec=int4 --size 0.4mp --frames 73 `
  --steps 4 --seed 1 --audio none --preview off `
  --prompt "POV: your girlfriend in a grey Calvin Klein pajama set makes coffee in a sunlit kitchen, soft morning window light, handheld phone camera, natural skin texture, hair detail, cotton fabric weave, slow push-in" `
  -o D:\Tela\outputs\ab_V5.mp4
```

Expected: `dit_latent ... min=-4.796 max=3.654 mean=0.07973`; mp4 SHA256
`5BC4EFEAADBEBEED72E9E10FEB382321D05C2A77D9AC427B9D68C9343E98B378`;
frame 36 PNG SHA256
`31F67CDACC7F91A51D59ECCDA65265DF1021057025432A5C1FE285DA9DA990EE`.
Any mismatch means the bin is not the verified build.

## Six-step production render (243 frames, trim to 240)

```powershell
# workdir D:\Tela
D:\Tela\bin\tela.exe render --preset D:\Tela\presets\clean-480p-turing.txt `
  --size 864x480 --frames 243 --seed 1 --audio none --preview off --crf 12 `
  --prompt "@D:\Tela\presets\pov-kiss.txt" -o D:\Tela\outputs\ab_C6a.mp4
```

Known-good output: `dit_latent ... min=-4.636 max=4.423 mean=0.08015`;
mp4 SHA256 `467FC326067823339EBA7458456B723F4AEFC2B4C337681969A5EC07842C4D39`
(F6a = C6a). Clarity check:

```powershell
ffmpeg -v error -i D:\Tela\outputs\ab_C6a.mp4 -frames:v 240 -c copy D:\Tela\outputs\ab_C6a-trim.mp4 -y
D:\Tela\python_embeded\python.exe D:\Tela\_src\check_clip.py D:\Tela\outputs\ab_C6a-trim.mp4
# -> 240 frames | 240 unique
```

`D:\Tela\_src\sm75_poc\sharp.py` is the Laplacian blur triage tool. Six-step
frames score ~78/52 at f0/f239; four-step ~43/36. The four-step schedule is
the blur source, not the bin.

## Already measured / ruled out — do not repeat

- Attention: 12 warps x 3 stages optimal; 8x4 crashed (missing dispatch);
  stages >= 4 unsupported by workspace sizing (fixing the sizing is an open
  option); PvF16 slower (365 ms); fp8 unsupported; original grid order best
  (243.7 vs 246.8 ms); PV-skip / pack-stub / address-hoist neutral.
- GEMM: serpentine swizzle OFF permanently faster on sm_75 (+2%);
  `__launch_bounds__(256,2)` occupancy experiment crashed `bench_dit` and
  never entered bin; 255 regs -> 1 block/SM today.
- CUDA Graph: slower (DiT 133-136 s vs ~114 s off, same session), even though
  deterministic; only 3 replays. Do not re-adopt without a new strategy.
- B-tile register prefetch: permanently disabled (race); A-prefetch kept.
- Perf: GEMM 87-96 TOPS, attention 84-101 TOPS; perfect-utilization floor
  ~152 s at measured peaks (INT8 160.6, INT4 323.3 TOPS). CUPTI 73f/4-step:
  26.19 s GPU over 6363 launches; GEMM epilogues 6.33/5.00/4.57 s, attention
  5.06 s (202 calls), VAE ~2.6 s, fused quant ~1.85 s.
- Sanitizers: racecheck @8820 and @29160 0 hazards; memcheck/synccheck/
  initcheck clean. The residual 241f flake is too narrow for instrumentation
  (instrumentation suppresses it).
- Property tests: 10/10 PASS (`native/tools/property_tests.cu`, P1-P9).

## Best remaining structural options (in order)

1. **GEMM mainloop** (~60% of DiT): recover the B-prefetch speed with a
   provably race-free double buffer (the old `store_b` path was the race);
   cut registers to reach 2 blocks/SM; or 3-stage A with correct ping-pong.
2. **Attention staging** (~19% of DiT): it is staging-latency bound. Try 4+
   stages after fixing workspace sizing, or warp-specialized producer/consumer.
3. **Fuse quant into the GEMM epilogue**: fused quant is ~1.85 s per 73f/4-step
   (~7% of GPU time); useful but not a 45% win.
4. **5-step schedule**: arithmetic says ~142 s DiT at four-step per-step cost
   (~164 s at six-step per-step cost), so it still misses 150 s once encoder
   and VAE are added; only with explicit user approval.
5. **Interpolation / fewer frames**: excluded by the user; do not ship.

Honest expectation: six-step 150 s may be unreachable on this GPU without a
major GEMM/attention rewrite. Best verified six-step is 231 s. If a rewrite is
not viable, report that rather than shipping the blurry four-step clip.

## Environment gotchas

- Kill `seppia` before any timing run.
- All timing A/B must be **same-session interleaved**; cross-session clock
  variance is +-20% (F6a 238.85 s vs historical 197.23 s is the same code).
- Power limit fixed at 250 W (`nvidia-smi -pl` lacks permission).
- OpenCode server restarts kill background jobs. Patch/commit source before
  long experiments; an interrupted A/B left the tree dirty once.
- Sanitizer: `CUDA_PATH=D:\Tela\_src\sanitizer_pkg\nvidia\cu13`, put
  `bin\x86_64` on PATH; registry keys already enabled. racecheck @29160 > 1 h.
- GitHub push: serve the repo locally, **detached** so it survives shell-job
  teardown (a foreground server whose job dies leaves a listener that hangs on
  the broken stdout pipe):
  `Start-Process D:\Tela\python_embeded\python.exe -ArgumentList '-m','http.server','8899' -WorkingDirectory D:\Tela\_src\tela -WindowStyle Hidden -RedirectStandardOutput D:\Tela\_src\http8899.out.log -RedirectStandardError D:\Tela\_src\http8899.err.log`
  then `tools.github.push_files` to `loktoto/tela-turing`. Latest source
  mirror commit before this handover: `02fb420` (HANDOVER-only commits after).

## Key files

- `native/src/kernels/linear/int4_common.cuh` — w4a8 mainloop, B-prefetch off,
  A-prefetch line 950, `stage_hash` hooks.
- `native/src/kernels/linear/int4_gemm.cu` — serpentine OFF.
- `native/src/kernels/attn/dense.cu` — dense attention, prefetch ON.
- `native/tools/property_tests.cu` — P1-P9.
- `D:\Tela\_src\sm75_poc\bench_dit.cu`, `bench_attn.cu` — speed benches.
- `D:\Tela\_src\sm75_poc\test_hunt.cu` — flake hunt.
- `D:\Tela\_src\check_clip.py`, `D:\Tela\_src\sm75_poc\sharp.py` — clarity checks.
- `HANDOVER.md` — full measurement log and decisions.

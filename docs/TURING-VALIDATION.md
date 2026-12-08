# Tela Turing: validation and measurement

Tela Turing is an **experimental community fork** of [Sfumato AI's Tela](https://github.com/sfumato-ai/tela) for NVIDIA Turing (`sm_75`). The original work is © ScrapeGraphAI Inc. (d/b/a Sfumato AI). The [Business Source License 1.1](../LICENSE), its Additional Use Grant and [third-party notices](../THIRD_PARTY_NOTICES.txt) apply; see [attribution](../ATTRIBUTION.md). Model weights have their own licenses. This fork is not endorsed by the upstream project.

## Try it, fork it, or contribute

**Just testing?** You do not need a GitHub fork to clone the public code.

```console
git clone https://github.com/loktoto/tela-turing.git
cd tela-turing
git rev-parse HEAD
```

**Want your own changes?** On [Tela Turing](https://github.com/loktoto/tela-turing), select **Fork**, choose your account or organization as **Owner**, and create the fork. Keep the default-branch-only option if you only need `main`. Clone the URL shown under **Code** on **your** fork; replace `YOUR-OWNER` and the repository name below if you renamed it. The GitHub [fork instructions](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/fork-a-repo) and [remote setup instructions](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/configuring-a-remote-repository-for-a-fork) explain these choices.

```console
git clone https://github.com/YOUR-OWNER/tela-turing.git
cd tela-turing
git remote add upstream https://github.com/loktoto/tela-turing.git
git remote add tela-original https://github.com/sfumato-ai/tela.git
git remote -v
git fetch upstream --no-tags
git switch -c my-turing-change upstream/main
```

`origin` is the repository you own and push to. `upstream` follows this Turing fork; `tela-original` is the original project's separate reference. If you already own a fork in this GitHub fork network, use the existing fork and add the Turing remote rather than creating a second one. After reviewing and committing your change, use `git push -u origin my-turing-change` and open a PR to `loktoto/tela-turing:main` for fork-specific work. Follow the original project’s contribution requirements before proposing anything to `sfumato-ai/tela`. Do not force-push shared branches, copy model weights into Git, or remove license/notice files.

## What is verified, and what is not

Source and documentation were reviewed at [`85736d3`](https://github.com/loktoto/tela-turing/commit/85736d340736cdb629b89b6230fc3e59adbf341a). That revision adds the render record but does not identify the binary used for the run. The pinned source is evidence for the code paths, not a claim that we rebuilt or reran that exact version.

| Evidence | Result and boundary |
| --- | --- |
| [Earlier Windows build and GPU diagnostic](BUILD-VERIFICATION.md) | One build reports exit 0 using MSVC 19.44, CUDA 13.0 nvcc, Ninja and CMake 4.4. Its binary reported Tela 0.5.4 / ABI 4; `doctor --json` identified an RTX 2080 Ti at compute capability 7.5. The log does not identify the exact built Git revision or repeat count. Not an installation, model-output or throughput result. |
| [Earlier MMA reference checks](TURING.md#validation) | The record shows 0 mismatches out of 128 output elements for each of s8, s4 and BF16, under the tested fixture. The [checked-in test](../native/tools/mma_emul_test.cu) uses `srand(7)` and compares against CPU matmul; its denominators are elements, not 384 models, runs or prompts. Neither historical end-to-end correctness nor current GPU validation follows from this. |
| [Earlier W4A8 limit](TURING.md#earlier-shared-memory-blocker-sm_75) | The port notes record a 67,840-byte launch request against a measured 65,536-byte opt-in limit on the tested board. The [current GEMM source at the evidence pin](https://github.com/loktoto/tela-turing/blob/d5e700b6b80938daf7cd4f69455c6d3f1f69b4cf/native/src/kernels/linear/w4a8_gemm.cu#L23-L28) enforces a 65,536-byte static ceiling, and [`417b6b1`](https://github.com/loktoto/tela-turing/commit/417b6b1050685c320d386a5ec6f5f225703b3222) adds a separate quantization route. Source evidence alone is not proof of a successful render; the separate record below covers one workload. |

### One completed video render, not a benchmark comparison

The [RTX 2080 Ti render record](RENDER-SM75.md) reports a synthetic apple clip using the MiniMax-H3 Ref2VA INT4 checkpoint, W4A8 DiT, INT4 video VAE decode, four steps and seed 1. The command requested 17 frames; the produced stream contains **22**. The record identifies INT4 VAE decode as the working setting for this clip and reports an error on the INT8 route. That is not a compatibility guarantee for every model or setting.

- **Independently checked output metadata:** H.264 MP4, **864 × 480**, **24 fps**, **22 frames**, **0.916667 s** media duration and **2,494,600 bytes**, read from the existing output using `ffprobe`. Output SHA-256: `f079d3d017a9a2052b21099a1d01be17f25194da9421cdc098163e14759d0571`. The [source record](RENDER-SM75.md) also reports a nonblank sample from frame 8.
- **Reported timing, not independently rerun:** prompt **24.4 s**, DiT sampling **88.2 s**, VAE decode **356.3 s**, total **469.1 s**. These are elapsed compute timings from one reported run, not the duration of the resulting video. The record does not supply the exact executable hash, weights hashes, measured peak VRAM, cache state or repeat count beyond this run.

**Current gap:** broader image/video validation on known build SHAs, repeatable latency/peak VRAM and same-workload comparator results remain unverified. One valid artifact does not certify all Turing cards or production workloads. Upstream numbers from different GPUs and settings are not results for this port.

## Start with checks that do not render

From a trusted checkout run the static checker. It uses Python's standard library and scans project source; it does not build or invoke CUDA.

```console
git rev-parse HEAD
python scripts/perf_lint.py --strict
```

On Windows/Python 3.11.15, this static gate exited 0 with zero violations at [`d5e700b`](https://github.com/loktoto/tela-turing/commit/d5e700b6b80938daf7cd4f69455c6d3f1f69b4cf). The next revision, `85736d3`, adds only the render record, so the scanned source is unchanged. No GPU workload was run for this check.

After building using the [Turing build instructions](../README.md#build-for-turing), use the path to **that** binary, not an unrelated `tela` on `PATH`. Example from PowerShell; change the binary and models paths to where you put them.

```powershell
$Tela = '.\build-sm75\tela.exe'
& $Tela --version
& $Tela --help
& $Tela doctor --json --device 0 --models 'C:\bench\models'
```

These flags are implemented by the pinned [CLI](https://github.com/loktoto/tela-turing/blob/d5e700b6b80938daf7cd4f69455c6d3f1f69b4cf/native/apps/tela/main.cpp#L27-L31) and [doctor parser](https://github.com/loktoto/tela-turing/blob/d5e700b6b80938daf7cd4f69455c6d3f1f69b4cf/native/apps/tela/doctor.h#L289-L306). `doctor` probes device/model availability; it does not proof-render. Check `cc`, GPU name, model resolution and exit code, and redact machine-specific paths before sharing its JSON. Archive the output and exact SHA. For low-level GPU correctness, run the optional [MMA reference test](TURING.md#validation) on a test GPU before attempting a model workload.

## Reproducible measurement plan

A native Tela workload renders media; it is not an autoregressive text generator. Compare a **single image** first, not image vs video or two different resolutions. Use a non-sensitive synthetic fixture, a dedicated test machine, fresh output paths and user-authorized hardware. Stop at the first out-of-memory error, unexpected fallback or repeated invalid output and save the logs.

### Freeze the workload

| Control | Record / hold fixed |
| --- | --- |
| Software and hardware | Fork SHA and comparator SHA; build settings and executable hash; OS, driver, CUDA Toolkit and compiler versions; GPU exact SKU, reported VRAM, device selection (`--device` in doctor; pin the render device and record its effective identity using `CUDA_VISIBLE_DEVICES` or the runtime’s device setting); power/clock policy, ambient or starting GPU temperature, competing GPU work. Do not change power or clocks simply to obtain a result. |
| Models and quantization | Checkpoint ID/revision and SHA-256 plus text encoder, VAE, adapter/LoRA hashes. Record the effective `--quant` settings for each component and checkpoint resolution, not just the requested flags. Use identical legally obtained weights for comparisons. |
| Inputs and work | Hash the exact prompt bytes (and any negative prompt or reference fixture), record tokenizer/version and actual prompt token count when exposed; otherwise mark count unobserved. Fix seed, resolution, frame count, sampler, steps, CFG, SparK, preview, CUDA graphs, residency/VRAM budget, and cache/device settings. Use one request at a time for the base case. Measure concurrency separately and report queue time. |
| Output and acceptance | Use the same format, encoder options and scratch filesystem. Verify exit 0 and open the produced file: dimensions/frame count match and the content is nonempty and plausible. Use a predeclared numeric/image tolerance when exact equality is inappropriate; a different GPU or CUDA stack may not be pixel-identical. Save output and checksum with logs. |

The pinned [CLI reference](cli.md) and [render parser](https://github.com/loktoto/tela-turing/blob/d5e700b6b80938daf7cd4f69455c6d3f1f69b4cf/native/apps/tela/render.cpp#L63-L140) are the references for actual options. Start from the model’s documented single-image example in that reference and save the full effective invocation. Do not treat an unverified placeholder model or a video model renamed as a still-image checkpoint as a test fixture. Start with the smallest fixture your model documentation supports and progress to the fixed benchmark workload only after the smoke render succeeds.

### Record timings and memory

- **Cold process:** launch a new process for each measured trial and state whether the disk cache was warm or controlled. Measure host monotonic start to valid output close; record model loading separately when observed. Do not claim a cold filesystem cache from a new process alone.
- **Warm resident:** keep the same engine/model loaded; separately disclose warm-up count and whether prompt/reference caches were hit. Do not implement a warm trial as repeated one-shot CLI subprocesses. The optional [`h3-bench` request mode](https://github.com/loktoto/tela-turing/blob/d5e700b6b80938daf7cd4f69455c6d3f1f69b4cf/native/apps/bench/main.cpp#L165-L226), when built and supported by its NVML calls, performs one in-process warm-up and reports per-run wall, encode, sampling, pack, decode, per-step timing and two memory fields. Use a valid exported request fixture; avoid the separate synthetic `--load` mode for application benchmarks. Do not combine sample timing from one tool with wall time from another as if they measured the same boundary.
- **Media timing:** save runtime `[tela:perf]` lines described in [Performance Engineering](PERF_ENGINEERING.md), fallback/eviction lines and wall time. Report prompt encoding, DiT sampling and VAE/decode, and file encode/write where separately observed. If the interface actually exposes a first complete frame/image, measure elapsed request-to-first-valid-output; if the renderer only returns a finished file, the first output is file completion and no streaming first-frame time is available. Report completed images/s or frames/s only with an explicit time denominator and verified output count.
- **Text timing is separate:** do not relabel media decode or DiT steps as tokens. For a separate autoregressive engine, log request start, first generated token and last generated token against a monotonic clock; TTFT = first minus request start. Prefill tok/s = input tokens divided by independently instrumented prefill duration. Decode tok/s = (`generated_tokens − 1`) divided by time from first to last generated token, only for at least two output tokens. Log each token timestamp if calculating inter-token latency. If first token, duration or counts are unavailable, mark the metric N/A. Native Tela media renders do not supply these metrics.
- **Peak VRAM:** record measurement method and units separately. `h3-bench` exposes engine `peak_bytes` and sampled device `peak_mib`; do not assume they mean the same thing. For external sampling, record idle/starting memory, fixed interval (for example 100 ms), observed absolute peak, baseline-subtracted peak, and whether it covers the whole GPU or only the process. Sub-interval peaks can be missed; report unavailable readings as N/A, not zero.

### Repeat and report

After correctness passes, start with **at least ten measured trials per configuration** for a descriptive p50 and collect **at least 30 in the same cohort** before reporting p95 and at least 3 disclosed excluded warm-up trials for warm runs. Report cold and warm separately. Use the nearest-rank percentile (sort, select `ceil(p × n)`, 1-indexed); small-N p95 is near the maximum and is not robust. Record the number of warm-ups actually supported; the stock request runner uses one, not three. Use independently instrumented in-process warm-ups if enforcing the three-trial policy. Keep all attempts, success/failure counts and dispersion. Compute latency percentiles over successful runs and disclose that denominator alongside failures. Do not silently drop slow successes; failed attempts and infrastructure interruptions get separate rows. Include exit code, error stage, platform, runtime fallback, sampled peak and sanitized repro steps. For comparative claims use the same workload, output checks, device and cache policy; alternate baseline/candidate where feasible. If no run, unsuitable comparison or failed correctness gate, publish **not measured**, not a speedup.

Suggested run sheet:

```text
commit,build_sha256,device,driver,mode,fixture_id,attempt,ok,exit,model_load_ms,encode_ms,dit_ms,vae_ms,wall_ms,output_frames,peak_engine_bytes,peak_device_mib,memory_sample_interval_ms,fallback,error_stage
```

Hardware telemetry reference: [NVIDIA nvidia-smi documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

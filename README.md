<p align="center"><img src="docs/assets/turing-series.svg" alt="Tela Turing — independent Turing compatibility fork" width="100%"></p>

<p align="center">
  <a href="https://github.com/sfumato-ai/tela"><img alt="Upstream fork" src="https://img.shields.io/badge/upstream-sfumato--ai%2Ftela-64748b?style=flat-square"></a>
  <img alt="Target SM 75" src="https://img.shields.io/badge/target-sm__75-76B900?style=flat-square">
  <img alt="C++20 and CUDA" src="https://img.shields.io/badge/C%2B%2B20-CUDA-2563eb?style=flat-square">
  <a href="LICENSE"><img alt="Business Source License 1.1" src="https://img.shields.io/badge/license-BUSL--1.1-orange?style=flat-square"></a>
</p>

# Tela Turing

Run MiniMax-H3 on NVIDIA Turing hardware without replacing the original native C++20/CUDA engine. This is an **experimental, independently maintained fork** of [Sfumato AI's Tela](https://github.com/sfumato-ai/tela), not an official Sfumato AI release.

[Quick start](#quick-start) · [Measured render](#measured-render) · [Port internals](docs/TURING.md) · [Reproduce & contribute](docs/TURING-VALIDATION.md) · [Companion: Seppia Turing](https://github.com/loktoto/seppia-turing)

## Why this fork exists

The original accelerated paths target newer GPU architectures. Our goal is to make older RTX cards useful for local generative inference, with an explicit sm_75 build, native Turing instructions where available, and documented fallbacks where necessary.

| Engineering area | Turing-specific change |
| --- | --- |
| Tensor Core MMA | Native INT8 m8n8k16 and FP16 m16n8k8 operations; compatibility fallbacks for unsupported forms |
| Async staging | Synchronous copies replacing unsupported cp.async paths |
| Attention | Scalar dense/flash attention fallbacks where needed |
| W4A8 MLP | 64 KiB DualSwiGLU GEMM and separate quantization instead of the oversized fused path |
| Video VAE | INT4 decoding worked on the recorded fixture; default INT8 path reported an error |

Review the [native MMA commit](https://github.com/loktoto/tela-turing/commit/840977fa32655e284048b0165907b3845c00e370) and [MLP fix](https://github.com/loktoto/tela-turing/commit/417b6b1050685c320d386a5ec6f5f225703b3222). These are compatibility and engineering improvements, not a blanket performance advantage over other engines.

## Measured render

**One recorded end-to-end run** on RTX 2080 Ti, MiniMax-H3 Ref2VA INT4; synthetic apple prompt, seed 1, four steps. The output metadata was checked with ffprobe; the elapsed times were reported by the original run, not independently rerun.

| Output / metric | Recorded result |
| --- | ---: |
| Output | H.264 MP4, 864 × 480 |
| Frames / playback | 22 / 24 fps |
| Clip duration | 0.917 s |
| Prompt | 24.4 s |
| DiT sampling | 88.2 s |
| VAE decode | 356.3 s |
| Total elapsed | 469.1 s |

![Reported stage durations: prompt 24.4 s, DiT 88.2 s, VAE 356.3 s](docs/assets/turing-measurements.svg)

VAE decode accounts for approximately **76%** of the reported total; this is a useful profiling target, not a projected speedup. Requested frames (17) differ from the output (22). The executable and weight hashes, peak VRAM and matched comparator runs are not available for this record. See [render command and evidence](docs/RENDER-SM75.md) and [measurement protocol](docs/TURING-VALIDATION.md).

## Quick start

### Build for Turing

Install Git, CMake 3.28+, Ninja, a compatible C++20 compiler, NVIDIA driver and a CUDA toolkit supporting sm_75. On Windows use the x64 Native Tools environment for Visual Studio 2022.

~~~sh
git clone https://github.com/loktoto/tela-turing.git
cd tela-turing
cmake -S native -B build-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DH3_TESTS=OFF
cmake --build build-sm75 --parallel 2
~~~

Optional wrappers: [Windows PowerShell](scripts/build-sm75.ps1) and [Linux shell](scripts/build-sm75.sh). Specify your actual CUDA root when necessary. A historical Windows build linked successfully; Linux runtime and the current revision have not been independently verified here.

### Diagnose, then render

Run the executable you just built (Windows: build-sm75/tela.exe), check its version and run doctor --json. Obtain the model checkpoint from its authorized provider under its own license. The following example uses the locally available checkpoint and a pre-created outputs directory; substitute your actual paths.

~~~sh
tela render --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-video-dec=int4 \
  --size 0.4mp --frames 17 --steps 4 --seed 1 --audio none \
  --prompt "a red apple on a wooden table" -o outputs/sm75_test.mp4
~~~

Use the explicit INT4 video decoder for this fixture. Check output with ffprobe and inspect decoded frames, rather than treating exit code zero as a correctness test. See [validation](docs/TURING-VALIDATION.md) for the procedure.

## Compatibility and evidence

| Scope | Status |
| --- | --- |
| RTX 2080 Ti / sm_75 | Historical build, diagnostic, one recorded render |
| Other RTX 20-series cards | Architecture target; not individually validated |
| Windows | Historical build and render evidence |
| Linux | Build instructions, runtime not independently validated |
| Image/audio, other models, production deployments | Not certified by this record |
| Release artifacts from inherited upstream workflow | Build targets 86/89/120, not sm_75; build this fork from source |

## Repository guide

| Location | Purpose |
| --- | --- |
| [native/](native/) | Original C++/CUDA engine plus Turing changes |
| [scripts/](scripts/) | Build and profiling tools |
| [docs/TURING.md](docs/TURING.md) | Architecture and reference checks |
| [docs/BUILD-VERIFICATION.md](docs/BUILD-VERIFICATION.md) | Historical compile and diagnostic evidence |
| [docs/RENDER-SM75.md](docs/RENDER-SM75.md) | Working fixture and recorded output |
| [docs/TURING-VALIDATION.md](docs/TURING-VALIDATION.md) | Reproducibility, measurement and fork workflow |
| [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md) | Original project overview; its figures are not Turing measurements |
| [CHANGELOG.md](CHANGELOG.md) | Fork history |

## Credits and license

Original Tela engine: © ScrapeGraphAI Inc. (d/b/a Sfumato AI) and its contributors. Independent Turing work: loktoto and fork contributors. See [attribution](ATTRIBUTION.md), [license](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.txt) and [upstream](https://github.com/sfumato-ai/tela). The Business Source License 1.1 is source-available, with an Additional Use Grant and production-use conditions. It is not an unrestricted open-source license. Model weights have separate terms. No affiliation or endorsement is implied.

Report reproducible Turing-specific bugs through [Issues](https://github.com/loktoto/tela-turing/issues), including hardware, Git SHA, build flags and logs. Do not upload model weights, private inputs or secrets.

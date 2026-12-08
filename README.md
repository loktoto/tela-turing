# Tela Turing

> **Experimental community fork for NVIDIA Turing (`sm_75`).** Built on [Sfumato AI's Tela](https://github.com/sfumato-ai/tela), a native C++20/CUDA inference engine for MiniMax-H3. This fork is independently maintained and not affiliated with or endorsed by Sfumato AI.

[Build from source](#build-for-turing) · [Port notes](docs/TURING.md) · [Validation record](docs/BUILD-VERIFICATION.md) · [Upstream manual](docs/UPSTREAM-README.md)

## What this fork changes

| Area | Turing path |
| --- | --- |
| Memory transfers | Synchronous copies for kernels that normally use `cp.async`. |
| Matrix operations and attention | Warp-shuffle MMA compatibility code and scalar dense/flash attention fallbacks. |
| Quantized MLP | An [alternative W4A8 SwiGLU path](https://github.com/loktoto/tela-turing/commit/417b6b1050685c320d386a5ec6f5f225703b3222) designed around a 64 KiB shared-memory budget. |

These are compatibility changes, not a speed or production-support claim. This is not an upstream release.

## Build for Turing

Use CMake 3.28 or newer, Ninja, a C++20 compiler and a CUDA toolkit whose compiler supports `sm_75`. On Windows, run from an **x64 Native Tools Command Prompt for Visual Studio 2022**. Make sure CUDA is discoverable before configuring.

```console
cmake -S native -B build-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DH3_TESTS=OFF
cmake --build build-sm75 --parallel
```

To validate the low-level matrix compatibility code separately, use the [checked-in MMA reference test](native/tools/mma_emul_test.cu) and the procedure in the [port notes](docs/TURING.md). A passing reference test is not an end-to-end inference test.

## Verification status

The [historical RTX 2080 Ti record](docs/BUILD-VERIFICATION.md) reports one Windows build and a GPU diagnostic. End-to-end model output on the current revision and comparative performance have not been verified here. This README does not certify every `sm_75` GPU.

## Credit and license

Tela is © ScrapeGraphAI Inc. (d/b/a Sfumato AI). This project remains a fork under the [Business Source License 1.1](LICENSE), including the upstream Additional Use Grant. Read the [attribution](ATTRIBUTION.md), [third-party notices](THIRD_PARTY_NOTICES.txt) and [fork changelog](CHANGELOG.md). Model weights and other third-party components retain their own terms; this repository grants no rights to them.

# tela-turing

> Unofficial **Turing (sm_75 / RTX 20xx)** port of **tela** — a bare-metal C++20/CUDA inference engine for MiniMax-H3.
>
> Community fork. **Not affiliated with or endorsed by Sfumato AI.**

## Credits

| | |
|---|---|
| **Original project** | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) |
| **Author / Licensor** | ScrapeGraphAI Inc. (d/b/a **Sfumato AI**) |
| **License** | Business Source License 1.1 — see [LICENSE](LICENSE) |
| **Upstream docs** | [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md) |

All original code, model weights and documentation are © ScrapeGraphAI Inc.
This fork adds only an sm_75 compatibility layer; the changes are documented in
[CHANGELOG.md](CHANGELOG.md) and [ATTRIBUTION.md](ATTRIBUTION.md) as the license requires.

## What this fork adds

Upstream `tela` ships `sm_86 / sm_89 / sm_120` CUDA kernels only and does not
support Turing (RTX 20xx). This fork makes it **build and run on sm_75**:

- `cp.async` -> synchronous fallback on sm_75
- `mma.m16n8k32.s8` / `mma.m16n8k64.s4` / `mma.m16n8k16.f16|bf16` -> warp-shuffle
  emulation matching the PTX fragment layout (`native/src/kernels/common/mma_emul.cuh`)
- dense + flash attention -> scalar Turing path (`H3_TURING_NAIVE`)
- CMake auto-defines `H3_TURING_NAIVE` and caps ptxas at `-O1` for sm_75

See [docs/TURING.md](docs/TURING.md) for details.

## Build

```bash
cmake -S native -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCUDAToolkit_ROOT=<cuda> \
  -DCMAKE_CUDA_COMPILER=<cuda>/bin/nvcc \
  -DH3_TESTS=OFF
cmake --build build --parallel
```

## Validation

`native/tools/mma_emul_test.cu` checks each emulated MMA against a CPU matmul:

```bash
nvcc -arch=sm_75 -I native/src native/tools/mma_emul_test.cu -o mma_emul_test
./mma_emul_test
```

Expected: `ALL PASS`.

## Status

- [x] sm_75 build (all CUDA translation units compile)
- [x] MMA emulation numerically validated
- [x] `tela.exe` runs on RTX 2080 Ti (`tela doctor` exit 0, cc 75)
- [ ] end-to-end render verified on RTX 20xx
- [ ] native Turing tensor-core path (`m8n8k16.s8` / `m8n8k32.s4`) for speed

## Performance

The emulation is a **compatibility** path, not a speed path. Turing lacks bf16
MMA, FP8 and the m16n8k16/32/64 shapes, so sm_75 cannot match Ampere/Ada
throughput; a native Turing tensor-core path is the realistic ceiling.

## License

Business Source License 1.1. See [LICENSE](LICENSE). The license must be retained
and modifications documented (this repo does both). Production use is governed by
the upstream Additional Use Grant.

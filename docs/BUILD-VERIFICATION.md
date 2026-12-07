# Build verification (RTX 2080 Ti, sm_75)

Environment: Windows, MSVC 19.44, CUDA 13.0 nvcc, Ninja, cmake 4.4.

## Configure
```
cmake -S native -B build75g -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DH3_TESTS=OFF
```

## Build result
```
EXIT 0
build75g/h3.dll    51,781 KB
build75g/tela.exe  52,370 KB
```

## Runtime
```
> tela.exe --version
sfumato tela 0.5.4 (abi v4)

> tela.exe doctor --json
"gpu": { "cc": 75, "name": "RTX 2080 Ti", "ok": true, "vram_total_mb": 22527 }
```

`support` still reads `untested` because upstream only marks sm_86/sm_89/sm_120 as
tested; the binary runs regardless.

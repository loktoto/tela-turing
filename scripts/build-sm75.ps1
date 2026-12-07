param(
  [string]$CudaRoot = $env:CUDA_ROOT,
  [string]$BuildDir = "build-sm75"
)
$ErrorActionPreference = "Stop"
if (-not $CudaRoot) { $CudaRoot = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8" }
cmake -S native -B $BuildDir -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=75 `
  -DCUDAToolkit_ROOT="$CudaRoot" `
  -DCMAKE_CUDA_COMPILER="$CudaRoot/bin/nvcc.exe" `
  -DH3_TESTS=OFF
cmake --build $BuildDir --parallel

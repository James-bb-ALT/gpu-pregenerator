# AS-IS Audit — `gpu-pregenerator` (Forge 1.20.1)

## 1. Environment & Toolchain
- **Minecraft:** 1.20.1, Forge `47.4.29`, Official Mojang Mappings (`official`).
- **Java:** Eclipse Temurin JDK 17 (`17.0.x`), Gradle `8.1.1`.
- **Target Hardware:** Windows 11 x64, AMD Ryzen 7 5700X (8C/16T), 32 GB RAM, **NVIDIA GeForce RTX 3080** (`sm_86`, 10240 MiB VRAM, Driver `616.92`).
- **MSVC:** Visual Studio 2022 BuildTools installed at `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`.
- **CUDA Toolkit (`nvcc`):** Not installed in PATH; `nvcuda.dll` (CUDA Driver API) is present in `C:\Windows\System32\nvcuda.dll`.

## 2. Current Pregenerator Architecture
- **Entry & Lifecycle:** `PregenSessionCoordinator` hooks `ServerStartedEvent`, `TickEvent.ServerTickEvent`, and `ServerStoppingEvent`.
- **UI & State:** `CreateWorldPregenHook` + `PregenOptionsScreen` (0–500 chunk radius slider) + `WorldPregenSavedData` (`data/gpu_pregen_state.dat`) ensure pregen runs only once on initial world creation.
- **Planner:** `HilbertChunkPlanner` traverses 32×32 `.mca` regions outward from spawn along a Hilbert space-filling curve (`O(1)` memory).
- **Current Bottleneck (6.9 chunks/s FULL in-game):**
  1. `HilbertChunkWorker` currently queues `ChunkStatus.FULL` with `MAX_IN_FLIGHT = 64` on `ServerChunkCache` without a dedicated async GPU batch pipeline.
  2. `NoiseBasedChunkGeneratorMixin` currently only consumes `GpuDensityCache` at `fillFromNoise` `@At("HEAD")` without replacing `NoiseChunk` cell/material evaluation.
  3. `DensityCompiler` only lowers math/gradient nodes (`Constant`, `YClampedGradient`, `Clamp`, `Ap2`, `Mapped`) and wraps `Noise`, `Spline`, `Shift`, and `RangeChoice` in `OP_FALLBACK_NODE` (CPU).
  4. `ComputeEngineFactory` currently prefers `OpenClComputeEngine` (because `native/cuda/gpu_pregen_cuda.dll` is not yet compiled).

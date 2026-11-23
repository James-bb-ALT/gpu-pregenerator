# Integration Point — Forge 1.20.1 Chunk Pipeline

## Target Classes (Mojmap 1.20.1)
1. **`net.minecraft.server.level.ServerChunkCache`**
   - `getChunkFuture(int cx, int cz, ChunkStatus status, boolean load)`
   - `addRegionTicket` / `removeRegionTicket` with custom `TicketType<ChunkPos>` (`gpu_pregen`).
2. **`net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator`**
   - `fillFromNoise(Executor, Blender, RandomState, StructureManager, ChunkAccess)` — primary `NOISE` stage entry point.
   - `generatorSettings()` -> `Holder<NoiseGeneratorSettings>` -> `noiseRouter()` (`NoiseRouter`).
3. **`net.minecraft.world.level.levelgen.NoiseChunk`**
   - Manages cell interpolation (`cellWidth=4`, `cellHeight=8`), `NoiseInterpolator`, `BlockStateFiller`, `Aquifer`, and `OreVeinifier`.
4. **`net.minecraft.world.level.chunk.ChunkAccess` / `ProtoChunk`**
   - Section storage (`LevelChunkSection[]`), `Heightmap.Types` (`OCEAN_FLOOR_WG`, `WORLD_SURFACE_WG`).

## Safety & Mod Compatibility Rules
- Never bypass `ChunkStatus` or write `.mca` files directly from CUDA.
- Always apply GPU-computed block states/densities on the appropriate `fillFromNoise` / worker stage before `CARVERS`, `FEATURES`, and `LIGHT`.
- Preserve `ModpackCompatGuard` pause/restore for Distant Horizons 3.3.3 (`DhApi.Delayed.configs.worldGenerator().enableDistantGeneration()`).
- In `Optimized fps`, `SuperChunk` is also installed: do not double-hook the exact same `NoiseChunk` path without a clear stage ownership / toggle, and test in isolated profiles when benchmarking.

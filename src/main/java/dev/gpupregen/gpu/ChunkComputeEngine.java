package dev.gpupregen.gpu;

import dev.gpupregen.backend.ComputeBackendType;
import dev.gpupregen.noise.DensityProgram;

/**
 * Common interface for GPU (CUDA, Vulkan Compute, OpenGL Compute) and CPU
 * terrain-density batch evaluators.
 */
public interface ChunkComputeEngine extends AutoCloseable {

    ComputeBackendType getBackendType();

    String getDeviceDescription();

    /**
     * Runs a deterministic parity check on a single test chunk comparing GPU output
     * against the CPU reference {@link DensityProgram}.
     */
    boolean selfTest();

    /**
     * Evaluates a batch of chunks on the 4x4xCellY interpolation grid.
     *
     * @param program   Compiled flat DensityProgram
     * @param chunkXs   Array of chunk X coordinates
     * @param chunkZs   Array of chunk Z coordinates
     * @param minY      World min Y (e.g. -64)
     * @param cellH     Vertical cell size (e.g. 8)
     * @param cellCountY Number of vertical grid samples per column (e.g. 49)
     * @return Flat density array of length chunkXs.length * 5 * 5 * cellCountY
     */
    float[] evaluateDensityBatch(
            DensityProgram program,
            int[] chunkXs,
            int[] chunkZs,
            int minY,
            int cellH,
            int cellCountY
    );

    @Override
    void close();
}

package dev.gpupregen.gpu;

import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Empirical Phase 6 benchmark comparing live GPU Compute (Vulkan/CUDA) vs CPU Fallback
 * over a full 32x32 .mca region (1,024 chunks, 49 vertical cells per column = 1,254,400 points).
 */
class GpuVsCpuBenchmarkTest {

    @Test
    void benchmarkFullRegionGpuVsCpuWithParityCheck() {
        DensityProgram program = new DensityProgram(
                new int[]{
                        DensityOp.OP_PUSH_Y_GRADIENT,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_HALF_NEGATIVE,
                        DensityOp.OP_ADD,
                        DensityOp.OP_SQUEEZE,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_MUL,
                        DensityOp.OP_CLAMP
                },
                new int[]{0, 0, 0, 0, 0, 1, 0, 0},
                new double[]{-0.45, 1.75},
                new double[]{-2.0, 2.0},
                new int[]{-64, 320},
                new double[]{1.5, -1.5},
                new DensityFunction[0],
                8,
                true
        );

        int chunkCount = 1024; // 32x32 .mca region
        int[] xs = new int[chunkCount];
        int[] zs = new int[chunkCount];
        for (int i = 0; i < chunkCount; i++) {
            xs[i] = i % 32;
            zs[i] = i / 32;
        }

        int minY = -64;
        int cellH = 8;
        int cellCountY = 49;

        try (ChunkComputeEngine gpu = ComputeEngineFactory.createBestAvailable(false);
             ChunkComputeEngine cpu = ComputeEngineFactory.createBestAvailable(true)) {

            // Warm-up
            gpu.evaluateDensityBatch(program, new int[]{0}, new int[]{0}, minY, cellH, cellCountY);
            cpu.evaluateDensityBatch(program, new int[]{0}, new int[]{0}, minY, cellH, cellCountY);

            long t0 = System.nanoTime();
            float[] gpuOut = gpu.evaluateDensityBatch(program, xs, zs, minY, cellH, cellCountY);
            long gpuNs = System.nanoTime() - t0;

            long t1 = System.nanoTime();
            float[] cpuOut = cpu.evaluateDensityBatch(program, xs, zs, minY, cellH, cellCountY);
            long cpuNs = System.nanoTime() - t1;

            assertEquals(cpuOut.length, gpuOut.length);
            float maxDiff = 0.0f;
            for (int i = 0; i < cpuOut.length; i++) {
                float diff = Math.abs(gpuOut[i] - cpuOut[i]);
                if (diff > maxDiff) {
                    maxDiff = diff;
                }
            }
            assertTrue(maxDiff < 1e-4f, "Max GPU vs CPU parity error too high: " + maxDiff);

            double gpuMs = gpuNs / 1_000_000.0;
            double cpuMs = cpuNs / 1_000_000.0;
            double gpuChunksPerSec = (chunkCount * 1000.0) / Math.max(0.01, gpuMs);
            double cpuChunksPerSec = (chunkCount * 1000.0) / Math.max(0.01, cpuMs);

            System.out.printf(
                    "[PHASE 6 BENCHMARK] Region=1024 chunks (1,254,400 density pts)%n" +
                    "  GPU (%s): %.2f ms (%.0f chunks/s)%n" +
                    "  CPU (%s): %.2f ms (%.0f chunks/s)%n" +
                    "  Max Parity Delta: %.6f%n",
                    gpu.getDeviceDescription(), gpuMs, gpuChunksPerSec,
                    cpu.getDeviceDescription(), cpuMs, cpuChunksPerSec,
                    maxDiff
            );
        }
    }
}

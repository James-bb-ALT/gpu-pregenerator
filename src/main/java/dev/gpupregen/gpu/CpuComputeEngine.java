package dev.gpupregen.gpu;

import dev.gpupregen.backend.ComputeBackendType;
import dev.gpupregen.noise.ColumnHoistedProgram;
import dev.gpupregen.noise.DensityProgram;
import dev.gpupregen.state.PregenConfig;

/**
 * Multi-threaded / tight-loop CPU fallback implementation of {@link ChunkComputeEngine}.
 */
public final class CpuComputeEngine implements ChunkComputeEngine {

    private final String deviceDescription;

    public CpuComputeEngine() {
        this.deviceDescription = Runtime.getRuntime().availableProcessors() + " CPU threads";
    }

    @Override
    public ComputeBackendType getBackendType() {
        return ComputeBackendType.CPU_FALLBACK;
    }

    @Override
    public String getDeviceDescription() {
        return "CPU (" + deviceDescription + ")";
    }

    @Override
    public boolean selfTest() {
        return true;
    }

    @Override
    public float[] evaluateDensityBatch(
            DensityProgram program,
            int[] chunkXs,
            int[] chunkZs,
            int minY,
            int cellH,
            int cellCountY
    ) {
        int pointsPerChunk = 25 * cellCountY;
        float[] out = new float[chunkXs.length * pointsPerChunk];
        double[] stack = new double[Math.max(8, program.getMaxStackDepth())];

        // Corner hoist (slice 1, CPU path only): y-free noise leaves are evaluated once
        // per column instead of once per lattice point. Falls back to the original
        // program when disabled or when the program cannot be hoisted safely.
        ColumnHoistedProgram hoisted = PregenConfig.isCornerHoistEnabled()
                ? ColumnHoistedProgram.tryHoist(program)
                : null;
        double[] columnSlots = hoisted != null ? new double[hoisted.slotCount()] : null;
        double[] columnStack = hoisted != null ? new double[Math.max(1, hoisted.slotCount())] : null;

        for (int c = 0; c < chunkXs.length; c++) {
            int baseX = chunkXs[c] << 4;
            int baseZ = chunkZs[c] << 4;
            int chunkOffset = c * pointsPerChunk;

            for (int cz = 0; cz < 5; cz++) {
                int bz = baseZ + cz * 4;
                for (int cx = 0; cx < 5; cx++) {
                    int bx = baseX + cx * 4;
                    int colOffset = chunkOffset + (cz * 5 + cx) * cellCountY;
                    if (hoisted != null) {
                        hoisted.evaluateColumn(bx, bz, columnStack, columnSlots);
                        for (int cy = 0; cy < cellCountY; cy++) {
                            int by = minY + cy * cellH;
                            out[colOffset + cy] = (float) hoisted.evaluatePoint(bx, by, bz, stack, columnSlots);
                        }
                    } else {
                        for (int cy = 0; cy < cellCountY; cy++) {
                            int by = minY + cy * cellH;
                            out[colOffset + cy] = (float) program.evaluate(bx, by, bz, stack);
                        }
                    }
                }
            }
        }
        return out;
    }

    @Override
    public void close() {
        // No native resources to release
    }
}

package dev.gpupregen.cuda;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.noise.DensityProgram;
import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Runtime parity sampler comparing GPU-evaluated density outputs against both the CPU
 * {@link DensityProgram} and the live vanilla/modded {@link DensityFunction} oracle.
 */
public final class ParityValidator {

    private final int sampleInterval;
    private long checkedChunks = 0L;
    private long mismatches = 0L;
    private volatile boolean kernelDisabled = false;

    public ParityValidator(int sampleInterval) {
        this.sampleInterval = Math.max(1, sampleInterval);
    }

    public boolean shouldSample(long chunkIndex) {
        return !kernelDisabled && (chunkIndex % sampleInterval == 0L);
    }

    /**
     * Verifies at startup that both CPU-compiled {@link DensityProgram} and GPU kernel output
     * match Minecraft's real {@link DensityFunction#compute} oracle across representative XYZ cells.
     */
    public boolean verifyAgainstVanillaOracle(
            String label,
            DensityFunction vanillaFn,
            DensityProgram program,
            ChunkComputeEngine engine,
            int minY,
            int cellH,
            int cellCountY,
            double tolerance,
            boolean disableKernelOnFail
    ) {
        if (vanillaFn == null || program == null || engine == null || cellCountY <= 0) {
            return false;
        }
        float[] gpuOut = engine.evaluateDensityBatch(program, new int[]{0}, new int[]{0}, minY, cellH, cellCountY);
        int expectedLen = 25 * cellCountY;
        if (gpuOut == null || gpuOut.length < expectedLen) {
            GpuPregenMod.LOGGER.error(
                    "VANILLA ORACLE PARITY FAILED [{}]: invalid GPU buffer length={}",
                    label, gpuOut != null ? gpuOut.length : -1);
            if (disableKernelOnFail) {
                kernelDisabled = true;
            }
            return false;
        }

        double[] stack = new double[Math.max(8, program.getMaxStackDepth())];
        int[] cellXIndices = new int[]{0, 2, 4};
        int[] cellZIndices = new int[]{0, 2, 4};
        int[] yIndices = buildRepresentativeYIndices(cellCountY);

        double maxCpuErr = 0.0D;
        double maxGpuErr = 0.0D;
        for (int cx : cellXIndices) {
            int bx = cx * 4;
            for (int cz : cellZIndices) {
                int bz = cz * 4;
                int colOffset = (cz * 5 + cx) * cellCountY;
                for (int cy : yIndices) {
                    int by = minY + cy * cellH;
                    double vanillaVal = vanillaFn.compute(new DensityFunction.SinglePointContext(bx, by, bz));
                    double cpuProgVal = program.evaluate(bx, by, bz, stack);
                    float gpuVal = gpuOut[colOffset + cy];

                    double cpuErr = Math.abs(cpuProgVal - vanillaVal);
                    double gpuErr = Math.abs((double) gpuVal - vanillaVal);
                    if (cpuErr > maxCpuErr) maxCpuErr = cpuErr;
                    if (gpuErr > maxGpuErr) maxGpuErr = gpuErr;

                    if (cpuErr > tolerance || gpuErr > tolerance
                            || Double.isNaN(vanillaVal) || Double.isNaN(cpuProgVal) || Float.isNaN(gpuVal)) {
                        mismatches++;
                        if (disableKernelOnFail) {
                            kernelDisabled = true;
                            GpuPregenMod.LOGGER.error(
                                    "VANILLA ORACLE PARITY MISMATCH [{}] at ({}, {}, {}): vanilla={}, cpuProg={}, gpu={} (cpuErr={}, gpuErr={}). Disabling GPU kernel.",
                                    label, bx, by, bz, vanillaVal, cpuProgVal, gpuVal, cpuErr, gpuErr);
                        } else {
                            GpuPregenMod.LOGGER.warn(
                                    "VANILLA ORACLE PARITY MISMATCH [{}] at ({}, {}, {}): vanilla={}, cpuProg={}, gpu={} (cpuErr={}, gpuErr={}). Keeping finalDensity GPU kernel active.",
                                    label, bx, by, bz, vanillaVal, cpuProgVal, gpuVal, cpuErr, gpuErr);
                        }
                        return false;
                    }
                }
            }
        }

        GpuPregenMod.LOGGER.info(
                "Vanilla oracle parity PASSED [{}]: maxCpuErr={}, maxGpuErr={}",
                label, String.format("%.3e", maxCpuErr), String.format("%.3e", maxGpuErr));
        return true;
    }

    private static int[] buildRepresentativeYIndices(int cellCountY) {
        int last = Math.max(0, cellCountY - 1);
        int a = Math.min(last, Math.max(0, (int) Math.round(last * 0.08)));
        int b = Math.min(last, Math.max(0, (int) Math.round(last * 0.25)));
        int c = Math.min(last, Math.max(0, (int) Math.round(last * 0.45)));
        int d = Math.min(last, Math.max(0, (int) Math.round(last * 0.72)));
        return new int[]{0, a, b, c, d, last};
    }

    public boolean verifyChunk(
            DensityProgram program,
            int cx,
            int cz,
            int minY,
            int cellH,
            int cellCountY,
            float[] gpuSlice,
            float tolerance
    ) {
        checkedChunks++;
        double[] stack = new double[Math.max(8, program.getMaxStackDepth())];
        int baseX = cx << 4;
        int baseZ = cz << 4;

        for (int z = 0; z < 5; z++) {
            int bz = baseZ + z * 4;
            for (int x = 0; x < 5; x++) {
                int bx = baseX + x * 4;
                int colOffset = (z * 5 + x) * cellCountY;
                for (int y = 0; y < cellCountY; y++) {
                    int by = minY + y * cellH;
                    float expected = (float) program.evaluate(bx, by, bz, stack);
                    float actual = gpuSlice[colOffset + y];
                    if (Math.abs(actual - expected) > tolerance || Float.isNaN(actual)) {
                        mismatches++;
                        kernelDisabled = true;
                        GpuPregenMod.LOGGER.error(
                                "PARITY MISMATCH at chunk=({}, {}), xyz=({}, {}, {}): expected={} (bits=0x{}), actual={} (bits=0x{}). inst={}, maxStack={}, splines={}, noises={}. Disabling GPU kernel for this world.",
                                cx, cz, bx, by, bz,
                                expected, Integer.toHexString(Float.floatToRawIntBits(expected)),
                                actual, Integer.toHexString(Float.floatToRawIntBits(actual)),
                                program.getInstructionCount(), program.getMaxStackDepth(),
                                program.getSplineNodes().length / 4, program.getNoiseEntries().length / 4
                        );
                        return false;
                    }
                }
            }
        }
        return true;
    }

    public boolean isKernelDisabled() {
        return kernelDisabled;
    }

    public long getCheckedChunks() {
        return checkedChunks;
    }

    public long getMismatches() {
        return mismatches;
    }
}

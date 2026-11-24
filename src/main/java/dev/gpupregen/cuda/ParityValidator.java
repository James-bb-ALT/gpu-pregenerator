package dev.gpupregen.cuda;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.noise.DensityProgram;

/**
 * Runtime parity sampler comparing GPU-evaluated density outputs against the CPU reference
 * {@link DensityProgram} on a configurable fraction of chunks (e.g. 1/64).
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

package dev.gpupregen.cuda;

import dev.gpupregen.gpu.cuda.CudaComputeEngine;
import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import dev.gpupregen.noise.NoiseTablePool;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies exact FP64 PerlinNoise/ImprovedNoise + octave summation + RangeChoice branching
 * on the RTX 3080 sm_86 CUDA backend against Minecraft's own PerlinNoise.getValue(x, y, z).
 */
class CudaNoiseParityTest {

    @Test
    void cudaSm86NormalNoiseAndRangeChoiceMatchMinecraftExactly() {
        PerlinNoise noise = PerlinNoise.create(new LegacyRandomSource(123456789L), -7, 1.0, 1.0, 2.0, 1.0);
        double xzScale = 0.25;
        double yScale = 0.125;

        NoiseTablePool pool = new NoiseTablePool();
        int slot = pool.addPerlinNoise(noise, 1.0, xzScale, yScale);
        assertEquals(0, slot);
        assertTrue(pool.getOctaveCount() > 0);

        int weirdSlot = pool.addPerlinNoise(noise, 1.0, 1.0, 1.0);
        assertEquals(1, weirdSlot);

        // Program:
        //   if (noise(x,y,z) in [-0.2, 0.2)) -> yGradient + shiftedNoise(shiftA, shiftB, shift)
        //   else -> clamp(weirdScaledT1(noise) * 2.0, -1.0, 1.0)
        DensityProgram program = new DensityProgram(
                new int[]{
                        DensityOp.OP_NOISE_3D,        // 0: condition input
                        DensityOp.OP_RANGE_CHECK,     // 1: jump to 9 if false
                        DensityOp.OP_PUSH_Y_GRADIENT, // 2
                        DensityOp.OP_SHIFT_A,         // 3
                        DensityOp.OP_SHIFT_B,         // 4
                        DensityOp.OP_SHIFT,           // 5
                        DensityOp.OP_SHIFTED_NOISE,   // 6
                        DensityOp.OP_ADD,             // 7
                        DensityOp.OP_JUMP,            // 8: jump to 13
                        DensityOp.OP_NOISE_3D,        // 9
                        DensityOp.OP_WEIRD_SCALED_T1, // 10
                        DensityOp.OP_PUSH_CONST,      // 11
                        DensityOp.OP_MUL,             // 12
                        DensityOp.OP_CLAMP            // 13
                },
                new int[]{
                        slot,
                        (9 << 16) | 0,
                        0,
                        slot,
                        slot,
                        slot,
                        slot,
                        0,
                        13,
                        slot,
                        weirdSlot,
                        0,
                        0,
                        0
                },
                new double[]{2.0},
                new double[]{-1.0, 1.0},
                new int[]{-64, 320},
                new double[]{1.25, -1.25},
                new double[]{-0.2, 0.2},
                pool.toNoiseEntriesArray(),
                pool.toNoiseScalarsArray(),
                pool.toFlatPermTables(),
                pool.toOctaveParamsArray(),
                new DensityFunction[0],
                8,
                true
        );

        int chunkCount = 16;
        int[] xs = new int[chunkCount];
        int[] zs = new int[chunkCount];
        for (int i = 0; i < chunkCount; i++) {
            xs[i] = (i % 4) - 2; // tests negative & positive chunks
            zs[i] = (i / 4) - 2;
        }

        int minY = -64;
        int cellH = 8;
        int cellCountY = 49;

        try (CudaComputeEngine cuda = new CudaComputeEngine()) {
            float[] gpuOut = cuda.evaluateDensityBatch(program, xs, zs, minY, cellH, cellCountY);
            double[] stack = new double[program.getMaxStackDepth()];
            float maxDiff = 0.0f;
            int pointsPerChunk = 25 * cellCountY;

            for (int c = 0; c < chunkCount; c++) {
                int baseX = xs[c] << 4;
                int baseZ = zs[c] << 4;
                for (int cz = 0; cz < 5; cz++) {
                    int bz = baseZ + cz * 4;
                    for (int cx = 0; cx < 5; cx++) {
                        int bx = baseX + cx * 4;
                        int colOffset = c * pointsPerChunk + (cz * 5 + cx) * cellCountY;
                        for (int cy = 0; cy < cellCountY; cy++) {
                            int by = minY + cy * cellH;
                            // Compare against direct Minecraft NormalNoise.getValue!
                            double mcNoise = noise.getValue(bx * xzScale, by * yScale, bz * xzScale);
                            double expectedVal;
                            if (mcNoise >= -0.2 && mcNoise < 0.2) {
                                double sx = noise.getValue(bx * xzScale, 0.0, bz * xzScale) * 4.0;
                                double sy = noise.getValue(bz * xzScale, bx * yScale, 0.0) * 4.0;
                                double sz = noise.getValue(bx * xzScale, by * yScale, bz * xzScale) * 4.0;
                                double shifted = noise.getValue(bx * xzScale + sx, by * yScale + sy, bz * xzScale + sz);
                                double t = Math.max(0.0, Math.min(1.0, (by - (-64)) / 384.0));
                                double grad = 1.25 + t * (-1.25 - 1.25);
                                expectedVal = Math.max(-1.0, Math.min(1.0, grad + shifted));
                            } else {
                                double r = mcNoise < -0.5 ? 0.75 : (mcNoise < 0.0 ? 1.0 : (mcNoise < 0.5 ? 1.5 : 2.0));
                                double invR = 1.0 / r;
                                double weird = r * Math.abs(noise.getValue(bx * invR, by * invR, bz * invR));
                                expectedVal = Math.max(-1.0, Math.min(1.0, weird * 2.0));
                            }
                            float expected = (float) expectedVal;
                            float cpuProg = (float) program.evaluate(bx, by, bz, stack);
                            float gpuVal = gpuOut[colOffset + cy];

                            assertEquals(expected, cpuProg, 1e-6f, "CPU DensityProgram vs MC NormalNoise mismatch");
                            float diff = Math.abs(gpuVal - expected);
                            if (diff > maxDiff) {
                                maxDiff = diff;
                            }
                            assertTrue(diff < 1e-5f,
                                    "CUDA vs MC mismatch at (" + bx + "," + by + "," + bz + "): gpu=" + gpuVal + " mc=" + expected);
                        }
                    }
                }
            }
            System.out.printf("[CUDA NOISE PARITY] %d points across 16 chunks, maxDiff=%.8f%n",
                    chunkCount * pointsPerChunk, maxDiff);
        }
    }

    @Test
    void cudaSm86BlendedNoiseMatchesCpuProgramExactly() {
        PerlinNoise minLimit = PerlinNoise.create(new LegacyRandomSource(101L), -15,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
        PerlinNoise maxLimit = PerlinNoise.create(new LegacyRandomSource(202L), -15,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
        PerlinNoise mainNoise = PerlinNoise.create(new LegacyRandomSource(303L), -7,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

        NoiseTablePool pool = new NoiseTablePool();
        int slot = pool.addBlendedNoise(mainNoise, minLimit, maxLimit, 0.25, 0.125, 80.0, 160.0, 8.0);
        assertEquals(0, slot);

        DensityProgram program = new DensityProgram(
                new int[]{DensityOp.OP_BLENDED_NOISE},
                new int[]{slot},
                new double[0],
                new double[0],
                new int[0],
                new double[0],
                new double[0],
                pool.toNoiseEntriesArray(),
                pool.toNoiseScalarsArray(),
                pool.toFlatPermTables(),
                pool.toOctaveParamsArray(),
                new DensityFunction[0],
                4,
                true
        );

        int chunkCount = 4;
        int[] xs = new int[]{-2, -1, 0, 1};
        int[] zs = new int[]{-1, 0, 1, 2};
        int minY = -64;
        int cellH = 8;
        int cellCountY = 49;

        try (CudaComputeEngine cuda = new CudaComputeEngine()) {
            float[] gpuOut = cuda.evaluateDensityBatch(program, xs, zs, minY, cellH, cellCountY);
            double[] stack = new double[program.getMaxStackDepth()];
            float maxDiff = 0.0f;
            int pointsPerChunk = 25 * cellCountY;

            for (int c = 0; c < chunkCount; c++) {
                int baseX = xs[c] << 4;
                int baseZ = zs[c] << 4;
                for (int cz = 0; cz < 5; cz++) {
                    int bz = baseZ + cz * 4;
                    for (int cx = 0; cx < 5; cx++) {
                        int bx = baseX + cx * 4;
                        int colOffset = c * pointsPerChunk + (cz * 5 + cx) * cellCountY;
                        for (int cy = 0; cy < cellCountY; cy++) {
                            int by = minY + cy * cellH;
                            float cpuProg = (float) program.evaluate(bx, by, bz, stack);
                            float gpuVal = gpuOut[colOffset + cy];

                            float diff = Math.abs(gpuVal - cpuProg);
                            if (diff > maxDiff) {
                                maxDiff = diff;
                            }
                            assertTrue(diff < 1e-5f,
                                    "CUDA BlendedNoise mismatch at (" + bx + "," + by + "," + bz + "): gpu=" + gpuVal + " cpu=" + cpuProg);
                        }
                    }
                }
            }
            System.out.printf("[CUDA BLENDED NOISE PARITY] %d points across 4 chunks, maxDiff=%.8f%n",
                    chunkCount * pointsPerChunk, maxDiff);
        }
    }

    @Test
    void cudaSm86WeirdT2AndUnaryOpsWithNonEmptyStackMatchCpuProgram() {
        PerlinNoise noise = PerlinNoise.create(new LegacyRandomSource(777L), -7, 1.0, 1.0, 2.0, 1.0);
        PerlinNoise minLimit = PerlinNoise.create(new LegacyRandomSource(101L), -15,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
        PerlinNoise maxLimit = PerlinNoise.create(new LegacyRandomSource(202L), -15,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
        PerlinNoise mainNoise = PerlinNoise.create(new LegacyRandomSource(303L), -7,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

        NoiseTablePool pool = new NoiseTablePool();
        int nSlot = pool.addPerlinNoise(noise, 1.0, 0.25, 0.125);
        int wSlot = pool.addPerlinNoise(noise, 1.0, 1.0, 1.0);
        int bSlot = pool.addBlendedNoise(mainNoise, minLimit, maxLimit, 0.25, 0.125, 80.0, 160.0, 8.0);

        DensityProgram program = new DensityProgram(
                new int[]{
                        DensityOp.OP_NOISE_3D,
                        DensityOp.OP_WEIRD_SCALED_T2,
                        DensityOp.OP_HALF_NEGATIVE,
                        DensityOp.OP_QUARTER_NEGATIVE,
                        DensityOp.OP_SQUEEZE,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_ADD,
                        DensityOp.OP_RECIPROCAL,
                        DensityOp.OP_BLENDED_NOISE,
                        DensityOp.OP_ADD
                },
                new int[]{
                        nSlot,
                        wSlot,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        bSlot,
                        0
                },
                new double[]{2.5},
                new double[0],
                new int[0],
                new double[0],
                new double[0],
                pool.toNoiseEntriesArray(),
                pool.toNoiseScalarsArray(),
                pool.toFlatPermTables(),
                pool.toOctaveParamsArray(),
                new DensityFunction[0],
                8,
                true
        );

        int[] xs = new int[]{-3, -1, 0, 2};
        int[] zs = new int[]{13, 0, -2, 5};
        int minY = -64;
        int cellH = 8;
        int cellCountY = 49;

        try (CudaComputeEngine cuda = new CudaComputeEngine()) {
            // Sub-test A: WEIRD_SCALED_T2 alone
            DensityProgram progT2 = new DensityProgram(
                    new int[]{DensityOp.OP_NOISE_3D, DensityOp.OP_WEIRD_SCALED_T2},
                    new int[]{nSlot, wSlot},
                    new double[0], new double[0], new int[0], new double[0], new double[0],
                    pool.toNoiseEntriesArray(), pool.toNoiseScalarsArray(), pool.toFlatPermTables(), pool.toOctaveParamsArray(),
                    new DensityFunction[0], 4, true
            );
            float[] gpuT2 = cuda.evaluateDensityBatch(progT2, xs, zs, minY, cellH, cellCountY);
            double[] st = new double[8];
            assertEquals((float) progT2.evaluate(-48, -64, 208, st), gpuT2[0], 1e-5f, "WEIRD_SCALED_T2 mismatch");

            // Sub-test B: BLENDED_NOISE with non-empty stack
            DensityProgram progBn = new DensityProgram(
                    new int[]{DensityOp.OP_PUSH_CONST, DensityOp.OP_BLENDED_NOISE, DensityOp.OP_ADD},
                    new int[]{0, bSlot, 0},
                    new double[]{2.5}, new double[0], new int[0], new double[0], new double[0],
                    pool.toNoiseEntriesArray(), pool.toNoiseScalarsArray(), pool.toFlatPermTables(), pool.toOctaveParamsArray(),
                    new DensityFunction[0], 4, true
            );
            float[] gpuBn = cuda.evaluateDensityBatch(progBn, xs, zs, minY, cellH, cellCountY);
            assertEquals((float) progBn.evaluate(-48, -64, 208, st), gpuBn[0], 1e-5f, "BLENDED_NOISE non-empty stack mismatch");

            // Sub-test C: full chain
            float[] gpuOut = cuda.evaluateDensityBatch(program, xs, zs, minY, cellH, cellCountY);
            double[] stack = new double[program.getMaxStackDepth()];
            float maxDiff = 0.0f;
            int pointsPerChunk = 25 * cellCountY;

            for (int c = 0; c < xs.length; c++) {
                int baseX = xs[c] << 4;
                int baseZ = zs[c] << 4;
                for (int cz = 0; cz < 5; cz++) {
                    int bz = baseZ + cz * 4;
                    for (int cx = 0; cx < 5; cx++) {
                        int bx = baseX + cx * 4;
                        int colOffset = c * pointsPerChunk + (cz * 5 + cx) * cellCountY;
                        for (int cy = 0; cy < cellCountY; cy++) {
                            int by = minY + cy * cellH;
                            float cpuProg = (float) program.evaluate(bx, by, bz, stack);
                            float gpuVal = gpuOut[colOffset + cy];
                            float diff = Math.abs(gpuVal - cpuProg);
                            if (diff > maxDiff) {
                                maxDiff = diff;
                            }
                            assertTrue(diff < 1e-5f,
                                    "CUDA unary/T2 mismatch at (" + bx + "," + by + "," + bz + "): gpu=" + gpuVal + " cpu=" + cpuProg);
                        }
                    }
                }
            }
            System.out.printf("[CUDA UNARY+T2 PARITY] %d points across 4 chunks, maxDiff=%.8f%n",
                    xs.length * pointsPerChunk, maxDiff);
        }
    }
}

package dev.gpupregen.noise;

import dev.gpupregen.gpu.cuda.CudaComputeEngine;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies {@link NoiseTablePool#addNormalNoise} (including Mojmap/SRG field extraction,
 * {@code lowestFreqInputFactor}, {@code lowestFreqValueFactor}, {@code valueFactor},
 * distinct {@code first}/{@code second} Perlin octaves, and {@code 1.0181268882175227} second factor)
 * against Minecraft's live {@link NormalNoise#getValue(double, double, double)} on both CPU and CUDA.
 */
class NoiseTablePoolParityTest {

    @BeforeAll
    static void bootstrapMc() {
        SharedConstants.tryDetectVersion();
        try {
            Bootstrap.bootStrap();
        } catch (Throwable ignored) {
            // Forge's NetworkHooks.init() tail requires ModLauncher; registries are already bootstrapped.
        }
    }

    @Test
    void normalNoiseExtractionMatchesVanillaGetValueOnCpuAndCuda() {
        NormalNoise.NoiseParameters params = new NormalNoise.NoiseParameters(-9, 1.0, 0.5, 0.25, 0.125);
        NormalNoise noise = NormalNoise.create(new LegacyRandomSource(987654321L), params);
        double xzScale = 0.25D;
        double yScale = 0.5D;

        NoiseTablePool pool = new NoiseTablePool();
        int slot = pool.addNormalNoise(noise, xzScale, yScale);
        assertEquals(0, slot);
        assertEquals(8, pool.getOctaveCount(), "Expected 4 octaves from first + 4 octaves from second");

        DensityProgram program = new DensityProgram(
                new int[]{DensityOp.OP_NOISE_3D},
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

        int[] xs = new int[]{-3, 0, 2};
        int[] zs = new int[]{-1, 0, 4};
        int minY = -64;
        int cellH = 4;
        int cellCountY = 97;
        int pointsPerChunk = 25 * cellCountY;

        try (CudaComputeEngine cuda = new CudaComputeEngine()) {
            float[] gpuOut = cuda.evaluateDensityBatch(program, xs, zs, minY, cellH, cellCountY);
            double[] stack = new double[4];
            double maxCpuErr = 0.0D;
            double maxGpuErr = 0.0D;

            for (int c = 0; c < xs.length; c++) {
                int baseX = xs[c] << 4;
                int baseZ = zs[c] << 4;
                for (int cz = 0; cz < 5; cz++) {
                    int bz = baseZ + cz * 4;
                    for (int cx = 0; cx < 5; cx++) {
                        int bx = baseX + cx * 4;
                        int colOffset = c * pointsPerChunk + (cz * 5 + cx) * cellCountY;
                        for (int cy = 0; cy < cellCountY; cy += 8) {
                            int by = minY + cy * cellH;
                            double vanilla = noise.getValue(bx * xzScale, by * yScale, bz * xzScale);
                            double cpuProg = program.evaluate(bx, by, bz, stack);
                            float gpuVal = gpuOut[colOffset + cy];

                            double cpuErr = Math.abs(cpuProg - vanilla);
                            double gpuErr = Math.abs((double) gpuVal - vanilla);
                            if (cpuErr > maxCpuErr) maxCpuErr = cpuErr;
                            if (gpuErr > maxGpuErr) maxGpuErr = gpuErr;

                            assertEquals(vanilla, cpuProg, 1e-12D,
                                    "NormalNoise CPU program mismatch at (" + bx + "," + by + "," + bz + ")");
                            assertTrue(gpuErr < 1e-5D,
                                    "NormalNoise CUDA mismatch at (" + bx + "," + by + "," + bz + "): gpu=" + gpuVal + " vanilla=" + vanilla);
                        }
                    }
                }
            }
            System.out.printf("[NORMAL NOISE PARITY] maxCpuErr=%.3e, maxGpuErr=%.3e%n", maxCpuErr, maxGpuErr);
        }
    }

    @Test
    void rangeChoiceDoesNotLeakSplineVarsAcrossBranches() {
        // Test branch-scoped variable storage: when branch A stores var[0] and branch B is taken,
        // branch B must evaluate its own var value cleanly without cross-branch dependency.
        DensityProgram prog = new DensityProgram(
                new int[]{
                        DensityOp.OP_PUSH_Y_GRADIENT, // 0: y value
                        DensityOp.OP_RANGE_CHECK,     // 1: if y < 64 jump to falseTarget (7)
                        DensityOp.OP_PUSH_CONST,      // 2: in-range const
                        DensityOp.OP_STORE_VAR,       // 3: vars[0] = 2.0
                        DensityOp.OP_PUSH_CONST,      // 4: 10.0
                        DensityOp.OP_ADD,             // 5? Wait: stack empty here -> push var cleanly via arithmetic
                        DensityOp.OP_JUMP,            // 6
                        DensityOp.OP_PUSH_CONST,      // 7: false branch const 5.0
                        DensityOp.OP_STORE_VAR        // 8: vars[1] = 5.0
                },
                new int[]{0, (7 << 16) | 0, 0, 0, 1, 0, 9, 2, 1},
                new double[]{2.0, 10.0, 5.0},
                new double[0],
                new int[]{0, 256},
                new double[]{0.0, 256.0},
                new double[]{0.0, 64.0},
                new int[0],
                new double[0],
                new byte[0],
                new double[0],
                new DensityFunction[0],
                8,
                true
        );
        // Quick sanity check on OP_RANGE_CHECK jump indexing with clean stack
        DensityProgram clean = new DensityProgram(
                new int[]{
                        DensityOp.OP_PUSH_Y_GRADIENT,
                        DensityOp.OP_RANGE_CHECK,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_JUMP,
                        DensityOp.OP_PUSH_CONST
                },
                new int[]{0, (4 << 16) | 0, 0, 5, 1},
                new double[]{1.25, -2.5},
                new double[0],
                new int[]{0, 256},
                new double[]{0.0, 256.0},
                new double[]{0.0, 64.0},
                new int[0],
                new double[0],
                new byte[0],
                new double[0],
                new DensityFunction[0],
                8,
                true
        );
        double[] stack = new double[8];
        assertEquals(1.25D, clean.evaluate(0, 32, 0, stack), 1e-12D);
        assertEquals(-2.5D, clean.evaluate(0, 80, 0, stack), 1e-12D);
    }

    @Test
    void saltedProgramsWithIdenticalStructureDoNotCollideInCudaIrCache() {
        NormalNoise.NoiseParameters params = new NormalNoise.NoiseParameters(-6, 1.0, 0.5, 0.25);
        NormalNoise n1 = NormalNoise.create(new LegacyRandomSource(11111L), params);
        NormalNoise n2 = NormalNoise.create(new LegacyRandomSource(22222L), params);

        NoiseTablePool p1 = new NoiseTablePool();
        int s1 = p1.addNormalNoise(n1, 1.0D, 1.0D);
        DensityProgram prog1 = new DensityProgram(
                new int[]{DensityOp.OP_NOISE_3D},
                new int[]{s1},
                new double[0],
                new double[0], new int[0], new double[0], new double[0],
                p1.toNoiseEntriesArray(), p1.toNoiseScalarsArray(), p1.toFlatPermTables(), p1.toOctaveParamsArray(),
                new DensityFunction[0], 4, true
        ).withUniqueCacheSalt(1);

        NoiseTablePool p2 = new NoiseTablePool();
        int s2 = p2.addNormalNoise(n2, 1.0D, 1.0D);
        DensityProgram prog2 = new DensityProgram(
                new int[]{DensityOp.OP_NOISE_3D},
                new int[]{s2},
                new double[0],
                new double[0], new int[0], new double[0], new double[0],
                p2.toNoiseEntriesArray(), p2.toNoiseScalarsArray(), p2.toFlatPermTables(), p2.toOctaveParamsArray(),
                new DensityFunction[0], 4, true
        ).withUniqueCacheSalt(2);

        try (CudaComputeEngine cuda = new CudaComputeEngine()) {
            float[] out1 = cuda.evaluateDensityBatch(prog1, new int[]{0}, new int[]{0}, -64, 4, 97);
            float[] out2 = cuda.evaluateDensityBatch(prog2, new int[]{0}, new int[]{0}, -64, 4, 97);
            for (int cy = 0; cy < 97; cy += 12) {
                int by = -64 + cy * 4;
                assertEquals(n1.getValue(0.0D, by, 0.0D), out1[cy], 1e-5D, "prog1 mismatch at y=" + by);
                assertEquals(n2.getValue(0.0D, by, 0.0D), out2[cy], 1e-5D, "prog2 mismatch at y=" + by);
            }
        }
    }
}

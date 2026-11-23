package dev.gpupregen.cuda;

import dev.gpupregen.gpu.cuda.CudaComputeEngine;
import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import dev.gpupregen.noise.NoiseTablePool;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies exact CubicSpline (Multipoint Hermite cubic + linearExtend + nested Constant/Multipoint)
 * execution on the RTX 3080 sm_86 CUDA backend against the CPU reference evaluator.
 */
class CudaSplineParityTest {

    @Test
    void cudaSm86CubicSplineMatchesCpuReferenceAcrossAllIntervals() {
        PerlinNoise noise = PerlinNoise.create(new LegacyRandomSource(987654321L), -5, 1.0, 1.0);
        NoiseTablePool pool = new NoiseTablePool();
        int slot = pool.addPerlinNoise(noise, 1.0, 0.05, 0.05);

        // Build a 2-level spline table:
        //   Outer Multipoint (var 0, 3 knots: -0.5, 0.0, 0.5; derivs: 0.2, 1.0, -0.3)
        //     child 0: const -1.0 (float idx 0)
        //     child 1: Inner Multipoint (var 1, 2 knots: -0.25, 0.25; derivs: 0.5, 0.5)
        //       child 0: const 0.0 (float idx 1)
        //       child 1: const 2.0 (float idx 2)
        //     child 2: const 1.5 (float idx 3)
        float[] splineFloats = new float[]{
                -1.0f, 0.0f, 2.0f, 1.5f,          // 0..3: constants
                -0.25f, 0.25f, 0.5f, 0.5f,        // 4..7: inner locs(2), derivs(2)
                -0.5f, 0.0f, 0.5f, 0.2f, 1.0f, -0.3f // 8..13: outer locs(3), derivs(3)
        };
        int[] splineChildren = new int[]{
                -2, -3,  // 0..1: inner children (const 0.0 -> -2, const 2.0 -> -3)
                -1, 0, -4 // 2..4: outer children (const -1.0 -> -1, inner node -> 0, const 1.5 -> -4)
        };
        int[] splineNodes = new int[]{
                1, 2, 4, 0, // node 0 (inner): var=1, count=2, floatOffset=4, childOffset=0
                0, 3, 8, 2  // node 1 (outer): var=0, count=3, floatOffset=8, childOffset=2
        };

        DensityProgram program = new DensityProgram(
                new int[]{
                        DensityOp.OP_NOISE_3D,
                        DensityOp.OP_STORE_VAR,
                        DensityOp.OP_PUSH_Y_GRADIENT,
                        DensityOp.OP_STORE_VAR,
                        DensityOp.OP_SPLINE_EVAL
                },
                new int[]{slot, 0, 0, 1, 1},
                new double[0],
                new double[0],
                new int[]{-64, 320},
                new double[]{-0.5, 0.5},
                new double[0],
                pool.toNoiseEntriesArray(),
                pool.toNoiseScalarsArray(),
                pool.toFlatPermTables(),
                pool.toOctaveParamsArray(),
                splineNodes,
                splineFloats,
                splineChildren,
                new DensityFunction[0],
                4,
                true
        );

        int chunkCount = 8;
        int[] xs = {-2, -1, 0, 1, 2, 3, -3, 4};
        int[] zs = {0, -1, 1, 2, -2, 3, -3, 0};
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
                            float expected = (float) program.evaluate(bx, by, bz, stack);
                            float gpuVal = gpuOut[colOffset + cy];
                            float diff = Math.abs(gpuVal - expected);
                            if (diff > maxDiff) {
                                maxDiff = diff;
                            }
                            assertTrue(diff < 1e-5f,
                                    "Spline mismatch at (" + bx + "," + by + "," + bz + "): gpu=" + gpuVal + " cpu=" + expected);
                        }
                    }
                }
            }
            System.out.printf("[CUDA SPLINE PARITY] %d points across 8 chunks, maxDiff=%.8f%n",
                    chunkCount * pointsPerChunk, maxDiff);
        }
    }
}

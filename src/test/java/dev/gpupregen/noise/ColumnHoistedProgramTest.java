package dev.gpupregen.noise;

import dev.gpupregen.gpu.CpuComputeEngine;
import dev.gpupregen.gpu.opencl.OpenClDynamicEmitter;
import dev.gpupregen.state.PregenConfig;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Parity tests for {@link ColumnHoistedProgram} (corner-hoist slice 1).
 * All programs are synthetic — built directly from opcodes with hand-made noise tables —
 * so these tests need no Minecraft bootstrap and no GPU.
 */
class ColumnHoistedProgramTest {

    private static final int[] XS = {-64, -3, 0, 17, 64};
    private static final int[] ZS = {-48, -1, 0, 23, 80};

    /** One octave of noise tables: entries [start=0, count=1, scalarIdx=0, flag=0]. */
    private static DensityProgram noiseProgram(double yScale, int[] ops, int[] args, double[] constants,
                                               int[] gradYBounds, double[] gradValues) {
        byte[] perms = new byte[256];
        for (int i = 0; i < perms.length; i++) {
            perms[i] = (byte) (i * 73 + 11);
        }
        return new DensityProgram(
                ops,
                args,
                constants,
                new double[0],
                gradYBounds,
                gradValues,
                new double[0],
                new int[]{0, 1, 0, 0},
                new double[]{1.0, 0.25, yScale},
                perms,
                new double[]{0.13, -0.07, 0.29, 1.0, 1.0},
                new int[0],
                new float[0],
                new int[0],
                new DensityFunction[0],
                4,
                true
        );
    }

    /** noise(yScale=0) + yGradient, scaled by a constant. */
    private static DensityProgram flatProgram(double yScale) {
        return noiseProgram(
                yScale,
                new int[]{
                        DensityOp.OP_NOISE_3D,
                        DensityOp.OP_PUSH_Y_GRADIENT,
                        DensityOp.OP_ADD,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_MUL
                },
                new int[]{0, 0, 0, 0, 0},
                new double[]{0.5},
                new int[]{-64, 320},
                new double[]{1.5, -1.5}
        );
    }

    private static void assertParity(DensityProgram original, ColumnHoistedProgram hoisted) {
        assertNotNull(hoisted);
        double[] stack = new double[8];
        double[] colStack = new double[Math.max(1, hoisted.slotCount())];
        double[] slots = new double[hoisted.slotCount()];
        for (int x : XS) {
            for (int z : ZS) {
                hoisted.evaluateColumn(x, z, colStack, slots);
                for (int y = -64; y <= 320; y += 7) {
                    assertEquals(
                            original.evaluate(x, y, z, stack),
                            hoisted.evaluatePoint(x, y, z, stack, slots),
                            1e-12,
                            "Mismatch at (" + x + "," + y + "," + z + ")");
                }
            }
        }
    }

    @Test
    void yFreeNoiseLeafIsHoistedWithBitIdenticalValues() {
        DensityProgram original = flatProgram(0.0);
        ColumnHoistedProgram hoisted = ColumnHoistedProgram.tryHoist(original);
        assertNotNull(hoisted);
        assertEquals(1, hoisted.slotCount());
        assertTrue(hoisted.pointProgram().getOpcodes()[0] == DensityOp.OP_LOAD_COLUMN_SLOT);

        // The column slot itself equals the noise leaf evaluated at any y.
        DensityProgram noiseOnly = noiseProgram(
                0.0,
                new int[]{DensityOp.OP_NOISE_3D},
                new int[]{0},
                new double[0],
                new int[0],
                new double[0]);
        double[] stack = new double[8];
        double[] colStack = new double[1];
        double[] slots = new double[1];
        for (int x : XS) {
            for (int z : ZS) {
                hoisted.evaluateColumn(x, z, colStack, slots);
                for (int y = -64; y <= 320; y += 13) {
                    assertEquals(noiseOnly.evaluate(x, y, z, stack), slots[0], 0.0,
                            "Column slot differs from noise leaf at y=" + y);
                }
            }
        }

        assertParity(original, hoisted);
    }

    @Test
    void duplicateLeavesShareOneSlotAndShiftAndEndIslandsHoist() {
        DensityProgram original = noiseProgram(
                0.0,
                new int[]{
                        DensityOp.OP_NOISE_3D,
                        DensityOp.OP_NOISE_3D,
                        DensityOp.OP_ADD,
                        DensityOp.OP_SHIFT_A,
                        DensityOp.OP_ADD,
                        DensityOp.OP_END_ISLANDS,
                        DensityOp.OP_ADD
                },
                new int[]{0, 0, 0, 0, 0, 0, 0},
                new double[0],
                new int[0],
                new double[0]);
        ColumnHoistedProgram hoisted = ColumnHoistedProgram.tryHoist(original);
        assertNotNull(hoisted);
        // Same noise leaf twice -> one slot; plus ShiftA and EndIslands.
        assertEquals(3, hoisted.slotCount());
        assertParity(original, hoisted);
    }

    @Test
    void yDependentNoiseIsNotHoisted() {
        assertNull(ColumnHoistedProgram.tryHoist(flatProgram(0.5)));
        assertNull(ColumnHoistedProgram.tryHoist(flatProgram(1.0)));
    }

    @Test
    void programWithoutHoistableLeavesReturnsNull() {
        DensityProgram original = new DensityProgram(
                new int[]{DensityOp.OP_PUSH_Y_GRADIENT, DensityOp.OP_PUSH_CONST, DensityOp.OP_ADD},
                new int[]{0, 0, 0},
                new double[]{0.25},
                new double[0],
                new int[]{-64, 320},
                new double[]{1.5, -1.5},
                new DensityFunction[0],
                4,
                true
        );
        assertNull(ColumnHoistedProgram.tryHoist(original));
    }

    @Test
    void branchedProgramIsNotHoisted() {
        DensityProgram original = new DensityProgram(
                new int[]{
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_RANGE_CHECK,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_JUMP,
                        DensityOp.OP_PUSH_CONST
                },
                new int[]{0, (4 << 16) | 0, 0, 5, 1},
                new double[]{0.5, -1.0},
                new double[0],
                new int[0],
                new double[0],
                new double[]{0.0, 1.0},
                new int[]{0, 1, 0, 0},
                new double[]{1.0},
                new byte[256],
                new double[]{0.0, 0.0, 0.0, 1.0, 1.0},
                new DensityFunction[0],
                4,
                true
        );
        assertNull(ColumnHoistedProgram.tryHoist(original));
    }

    @Test
    void cpuEngineMatchesDirectEvaluationWithHoistOnAndOff() {
        DensityProgram program = flatProgram(0.0);
        int[] chunkXs = {0, 1};
        int[] chunkZs = {0, -1};
        int minY = -64;
        int cellH = 8;
        int cellCountY = 49;
        int pointsPerChunk = 25 * cellCountY;

        float[] expected = new float[chunkXs.length * pointsPerChunk];
        double[] stack = new double[8];
        for (int c = 0; c < chunkXs.length; c++) {
            int baseX = chunkXs[c] << 4;
            int baseZ = chunkZs[c] << 4;
            for (int cz = 0; cz < 5; cz++) {
                int bz = baseZ + cz * 4;
                for (int cx = 0; cx < 5; cx++) {
                    int bx = baseX + cx * 4;
                    int colOffset = c * pointsPerChunk + (cz * 5 + cx) * cellCountY;
                    for (int cy = 0; cy < cellCountY; cy++) {
                        expected[colOffset + cy] = (float) program.evaluate(bx, minY + cy * cellH, bz, stack);
                    }
                }
            }
        }

        boolean originalFlag = PregenConfig.isCornerHoistEnabled();
        try (CpuComputeEngine engine = new CpuComputeEngine()) {
            PregenConfig.setCornerHoistEnabled(true);
            assertArrayEquals(expected,
                    engine.evaluateDensityBatch(program, chunkXs, chunkZs, minY, cellH, cellCountY), 0.0f);
            PregenConfig.setCornerHoistEnabled(false);
            assertArrayEquals(expected,
                    engine.evaluateDensityBatch(program, chunkXs, chunkZs, minY, cellH, cellCountY), 0.0f);
        } finally {
            PregenConfig.setCornerHoistEnabled(originalFlag);
        }
    }

    @Test
    void openClEmitterRejectsColumnSlotPrograms() {
        ColumnHoistedProgram hoisted = ColumnHoistedProgram.tryHoist(flatProgram(0.0));
        assertNotNull(hoisted);
        assertThrows(IllegalStateException.class,
                () -> OpenClDynamicEmitter.emit(hoisted.pointProgram(), true));
    }
}

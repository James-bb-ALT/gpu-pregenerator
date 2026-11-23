package dev.gpupregen.noise;

import net.minecraft.world.level.levelgen.DensityFunction;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DensityCompilerTest {

    @Test
    void compiledProgramEvaluatesMathAndYGradientAccurately() {
        DensityProgram program = new DensityProgram(
                new int[]{
                        DensityOp.OP_PUSH_Y_GRADIENT,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_HALF_NEGATIVE,
                        DensityOp.OP_MUL,
                        DensityOp.OP_ADD,
                        DensityOp.OP_CLAMP
                },
                new int[]{0, 0, 1, 0, 0, 0, 0},
                new double[]{0.25, -0.8},
                new double[]{-2.0, 2.0},
                new int[]{-64, 320},
                new double[]{1.5, -1.5},
                new DensityFunction[0],
                4,
                true
        );

        assertTrue(program.isPureGpuCompatible());
        double[] stack = new double[program.getMaxStackDepth()];
        for (int y = -80; y <= 340; y += 17) {
            double t = Math.max(0.0, Math.min(1.0, (y - (-64)) / 384.0));
            double expectedGrad = 1.5 + t * (-1.5 - 1.5);
            double expected = Math.max(-2.0, Math.min(2.0, expectedGrad + (0.25 * (-0.8 * 0.5))));
            assertEquals(expected, program.evaluate(123, y, -456, stack), 1e-12, "Mismatch at y=" + y);
        }
    }

    @Test
    void unaryAndBinaryMathOpcodesMatchExpectedSemantics() {
        DensityProgram program = new DensityProgram(
                new int[]{
                        DensityOp.OP_PUSH_CONST, // -0.5
                        DensityOp.OP_ABS,        // 0.5
                        DensityOp.OP_SQUARE,     // 0.25
                        DensityOp.OP_PUSH_CONST, // 0.1
                        DensityOp.OP_MAX,        // 0.25
                        DensityOp.OP_PUSH_CONST, // -2.0
                        DensityOp.OP_QUARTER_NEGATIVE, // -0.5
                        DensityOp.OP_MIN         // -0.5
                },
                new int[]{0, 0, 0, 1, 0, 2, 0, 0},
                new double[]{-0.5, 0.1, -2.0},
                new double[0],
                new int[0],
                new double[0],
                new DensityFunction[0],
                4,
                true
        );

        double[] stack = new double[program.getMaxStackDepth()];
        assertEquals(-0.5, program.evaluate(0, 64, 0, stack), 1e-12);
    }
}

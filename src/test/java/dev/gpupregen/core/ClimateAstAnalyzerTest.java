package dev.gpupregen.core;

import net.minecraft.util.Mth;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;

class ClimateAstAnalyzerTest {

    @Test
    void handlesNullDensityFunctionsAndDecompRecordSafely() {
        assertFalse(ClimateAstAnalyzer.isYIndependent(null));
        assertNull(ClimateAstAnalyzer.decomposeDepth(null));
        assertNull(ClimateAstAnalyzer.compileDepthHoisted(null));

        ClimateAstAnalyzer.DepthLinearDecomp decomp =
                new ClimateAstAnalyzer.DepthLinearDecomp(-64, 320, 1.5, -1.5, null);
        assertEquals(-64, decomp.fromY());
        assertEquals(320, decomp.toY());
        assertEquals(1.5, decomp.fromValue(), 1e-12);
        assertEquals(-1.5, decomp.toValue(), 1e-12);
        assertNull(decomp.base2d());
        assertFalse(decomp.hasRangeClamp());
    }

    @Test
    void clampedMapMatchesVanillaYClampedGradientAcrossFullRange() {
        int fromY = -64;
        int toY = 320;
        double fromValue = 1.5;
        double toValue = -1.5;

        for (int y = -128; y <= 400; y += 8) {
            double t = Math.max(0.0, Math.min(1.0, (y - fromY) / (double) (toY - fromY)));
            double expected = fromValue + t * (toValue - fromValue);
            double actual = Mth.clampedMap((double) y, fromY, toY, fromValue, toValue);
            assertEquals(expected, actual, 1e-12, "Mismatch at y=" + y);
        }
    }

    @Test
    void tectonicRangeClampedDepthMatchesExpectedFormula() {
        ClimateAstAnalyzer.DepthLinearDecomp decomp = new ClimateAstAnalyzer.DepthLinearDecomp(
                -2048, 2048, 17.0, -15.0, null,
                true, -4064, 4062, -4064.0, 4062.0, 32.0, 2048.0, -64.0, 0.8
        );
        double[] baseSamples = new double[]{-0.5, 0.0, 0.45, 1.25};
        for (double base : baseSamples) {
            for (int y = -64; y <= 320; y += 16) {
                double linear = Mth.clampedMap((double) y, -2048, 2048, 17.0, -15.0) + base;
                double yVal = Mth.clampedMap((double) y, -4064, 4062, -4064.0, 4062.0);
                double expected = (yVal >= 32.0 && yVal < 2048.0) ? Mth.clamp(linear, -64.0, 0.8) : linear;
                assertEquals(expected, decomp.evaluate(y, base), 1e-12, "Mismatch at y=" + y + " base=" + base);
            }
        }
        assertEquals(0.8, decomp.evaluate(64, 2.0), 1e-12);
        assertEquals(Mth.clampedMap(16.0, -2048, 2048, 17.0, -15.0) + 0.5, decomp.evaluate(16, 0.5), 1e-12);
    }

    @Test
    void hoistedDepthExprEvaluatesComplexAp2RangeChoiceTrees() {
        var slot0 = new ClimateAstAnalyzer.SlotExpr(0);
        var slot1 = new ClimateAstAnalyzer.SlotExpr(1);
        var grad = new ClimateAstAnalyzer.YGradExpr(-2048, 2048, 17.0, -15.0);
        var basePlusGrad = new ClimateAstAnalyzer.Ap2Expr(0, grad, slot0);
        var clamped = new ClimateAstAnalyzer.ClampExpr(basePlusGrad, -64.0, 0.8);
        var yGrad = new ClimateAstAnalyzer.YGradExpr(-4064, 4062, -4064.0, 4062.0);
        var rc = new ClimateAstAnalyzer.RangeChoiceExpr(yGrad, 32.0, 2048.0, clamped, basePlusGrad);
        var root = new ClimateAstAnalyzer.Ap2Expr(0, rc, new ClimateAstAnalyzer.Ap2Expr(1, slot1, new ClimateAstAnalyzer.ConstExpr(0.5)));

        float[] slots = new float[16];
        int offset = 8;
        slots[offset] = 0.45f;
        slots[offset + 1] = -0.3f;

        for (int y = -64; y <= 320; y += 16) {
            double g = Mth.clampedMap((double) y, -2048, 2048, 17.0, -15.0) + slots[offset];
            double yv = Mth.clampedMap((double) y, -4064, 4062, -4064.0, 4062.0);
            double rcExp = (yv >= 32.0 && yv < 2048.0) ? Mth.clamp(g, -64.0, 0.8) : g;
            double expected = rcExp + (slots[offset + 1] * 0.5);
            assertEquals(expected, root.eval(y, slots, offset), 1e-9, "Mismatch at y=" + y);
        }
    }
}

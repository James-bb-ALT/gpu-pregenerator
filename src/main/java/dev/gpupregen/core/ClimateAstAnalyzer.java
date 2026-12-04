package dev.gpupregen.core;

import dev.gpupregen.mixin.density.Ap2Accessor;
import dev.gpupregen.mixin.density.BlendDensityAccessor;
import dev.gpupregen.mixin.density.ClampAccessor;
import dev.gpupregen.mixin.density.ConstantAccessor;
import dev.gpupregen.mixin.density.MappedAccessor;
import dev.gpupregen.mixin.density.MulOrAddAccessor;
import dev.gpupregen.mixin.density.NoiseAccessor;
import dev.gpupregen.mixin.density.RangeChoiceAccessor;
import dev.gpupregen.mixin.density.ShiftAAccessor;
import dev.gpupregen.mixin.density.ShiftBAccessor;
import dev.gpupregen.mixin.density.ShiftedNoiseAccessor;
import dev.gpupregen.mixin.density.YClampedGradientAccessor;
import net.minecraft.util.CubicSpline;
import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.util.Mth;
import net.minecraft.util.ToFloatFunction;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

/**
 * Statically analyzes {@link DensityFunction} ASTs (unwrapping holders, markers,
 * NoiseChunk wrappers, and SuperChunk DFC nodes) to classify Y-independent 2D
 * climate channels and hoist all 2D subtrees of Overworld {@code depth} into a
 * zero-allocation {@link DepthHoistedPlan}.
 */
public final class ClimateAstAnalyzer {

    private static final int MAX_DEPTH = 128;

    private static volatile boolean codecsInitialized = false;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecAdd;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecMul;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecMin;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecMax;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecAbs;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecSquare;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecCube;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecHalfNeg;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecQuarterNeg;
    private static KeyDispatchDataCodec<? extends DensityFunction> codecSqueeze;

    public sealed interface DepthExpr permits
            ConstExpr, SlotExpr, YGradExpr, ClampExpr, MulOrAddExpr,
            Ap2Expr, MappedExpr, RangeChoiceExpr, ReciprocalExpr {
        double eval(int blockY, float[] slotValues, int slotOffset);
    }

    public record ConstExpr(double value) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            return value;
        }
    }

    public record SlotExpr(int slotIdx) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            return slotValues[slotOffset + slotIdx];
        }
    }

    public record YGradExpr(int fromY, int toY, double fromVal, double toVal) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            return Mth.clampedMap((double) blockY, fromY, toY, fromVal, toVal);
        }
    }

    public record ClampExpr(DepthExpr in, double min, double max) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            return Mth.clamp(in.eval(blockY, slotValues, slotOffset), min, max);
        }
    }

    public record MulOrAddExpr(boolean isMul, DepthExpr in, double arg) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            double v = in.eval(blockY, slotValues, slotOffset);
            return isMul ? v * arg : v + arg;
        }
    }

    public record Ap2Expr(int op, DepthExpr a, DepthExpr b) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            double av = a.eval(blockY, slotValues, slotOffset);
            double bv = b.eval(blockY, slotValues, slotOffset);
            return switch (op) {
                case 0 -> av + bv;
                case 1 -> av * bv;
                case 2 -> Math.min(av, bv);
                case 3 -> Math.max(av, bv);
                default -> throw new IllegalStateException("Unknown Ap2 op: " + op);
            };
        }
    }

    public record MappedExpr(int op, DepthExpr in) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            double v = in.eval(blockY, slotValues, slotOffset);
            return switch (op) {
                case 0 -> Math.abs(v);
                case 1 -> v * v;
                case 2 -> v * v * v;
                case 3 -> v > 0.0 ? v : v * 0.5;
                case 4 -> v > 0.0 ? v : v * 0.25;
                case 5 -> {
                    double d = Mth.clamp(v, -1.0, 1.0);
                    yield d / 2.0 - d * d * d / 24.0;
                }
                default -> throw new IllegalStateException("Unknown Mapped op: " + op);
            };
        }
    }

    public record RangeChoiceExpr(
            DepthExpr input,
            double minInclusive,
            double maxExclusive,
            DepthExpr inRange,
            DepthExpr outRange
    ) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            double v = input.eval(blockY, slotValues, slotOffset);
            if (v >= minInclusive && v < maxExclusive) {
                return inRange.eval(blockY, slotValues, slotOffset);
            }
            return outRange.eval(blockY, slotValues, slotOffset);
        }
    }

    public record ReciprocalExpr(DepthExpr in) implements DepthExpr {
        @Override
        public double eval(int blockY, float[] slotValues, int slotOffset) {
            return 1.0 / in.eval(blockY, slotValues, slotOffset);
        }
    }

    public record DepthHoistedPlan(DensityFunction[] slots2d, DepthExpr root) {
        public double evaluate(int blockY, float[] slotValues, int slotOffset) {
            return root.eval(blockY, slotValues, slotOffset);
        }
    }

    public record DepthLinearDecomp(
            int fromY,
            int toY,
            double fromValue,
            double toValue,
            DensityFunction base2d,
            boolean hasRangeClamp,
            int rangeFromY,
            int rangeToY,
            double rangeFromValue,
            double rangeToValue,
            double rangeMinInclusive,
            double rangeMaxExclusive,
            double clampMin,
            double clampMax
    ) {
        public DepthLinearDecomp(int fromY, int toY, double fromValue, double toValue, DensityFunction base2d) {
            this(fromY, toY, fromValue, toValue, base2d, false, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        public double evaluate(int blockY, double baseVal) {
            double d = Mth.clampedMap((double) blockY, fromY, toY, fromValue, toValue) + baseVal;
            if (hasRangeClamp) {
                double inVal = Mth.clampedMap((double) blockY, rangeFromY, rangeToY, rangeFromValue, rangeToValue);
                if (inVal >= rangeMinInclusive && inVal < rangeMaxExclusive) {
                    d = Mth.clamp(d, clampMin, clampMax);
                }
            }
            return d;
        }
    }

    public static final class ColumnCache {
        public static final int SIZE = 2048;
        public static final int MASK = SIZE - 1;
        public static final int MAX_DEPTH_SLOTS = 8;
        public final int[] samplerIds = new int[SIZE];
        public final int[] qxs = new int[SIZE];
        public final int[] qzs = new int[SIZE];
        public final float[] temp = new float[SIZE];
        public final float[] hum = new float[SIZE];
        public final float[] cont = new float[SIZE];
        public final float[] ero = new float[SIZE];
        public final float[] weird = new float[SIZE];
        public final float[] depthSlots = new float[SIZE * MAX_DEPTH_SLOTS];
    }

    private ClimateAstAnalyzer() {
    }

    private static void ensureCodecsInitialized() {
        if (codecsInitialized) {
            return;
        }
        DensityFunction z = DensityFunctions.zero();
        codecAdd = DensityFunctions.add(z, z).codec();
        codecMul = DensityFunctions.mul(z, z).codec();
        codecMin = DensityFunctions.min(z, z).codec();
        codecMax = DensityFunctions.max(z, z).codec();
        codecAbs = z.abs().codec();
        codecSquare = z.square().codec();
        codecCube = z.cube().codec();
        codecHalfNeg = z.halfNegative().codec();
        codecQuarterNeg = z.quarterNegative().codec();
        codecSqueeze = z.squeeze().codec();
        codecsInitialized = true;
    }

    private static KeyDispatchDataCodec<? extends DensityFunction> getAddCodec() {
        ensureCodecsInitialized();
        return codecAdd;
    }

    public static boolean isYIndependent(DensityFunction fn) {
        if (fn == null) {
            return false;
        }
        return checkYIndependent(fn, new IdentityHashMap<>(), 0);
    }

    public static DepthHoistedPlan compileDepthHoisted(DensityFunction root) {
        if (root == null) {
            return null;
        }
        ensureCodecsInitialized();
        List<DensityFunction> slots = new ArrayList<>(4);
        Map<DensityFunction, Integer> slotMap = new IdentityHashMap<>();
        Map<DensityFunction, Boolean> memo = new IdentityHashMap<>();
        DepthExpr expr = compileDepthExpr(root, slots, slotMap, memo, 0);
        if (expr == null) {
            return null;
        }
        return new DepthHoistedPlan(slots.toArray(DensityFunction[]::new), expr);
    }

    private static DepthExpr compileDepthExpr(
            DensityFunction rawNode,
            List<DensityFunction> slots,
            Map<DensityFunction, Integer> slotMap,
            Map<DensityFunction, Boolean> memo,
            int depth
    ) {
        if (rawNode == null || depth >= MAX_DEPTH) {
            return null;
        }
        DensityFunction node = unwrap(rawNode, depth);
        if (node == null) {
            return null;
        }
        if (node instanceof ConstantAccessor c) {
            return new ConstExpr(c.gpuPregen$value());
        }
        if (node instanceof YClampedGradientAccessor g) {
            return new YGradExpr(g.gpuPregen$fromY(), g.gpuPregen$toY(), g.gpuPregen$fromValue(), g.gpuPregen$toValue());
        }
        if (checkYIndependent(node, memo, 0)) {
            Integer existing = slotMap.get(node);
            if (existing == null) {
                for (int i = 0; i < slots.size(); i++) {
                    if (slots.get(i).equals(node)) {
                        existing = i;
                        break;
                    }
                }
            }
            if (existing == null) {
                if (slots.size() >= ColumnCache.MAX_DEPTH_SLOTS) {
                    return null;
                }
                existing = slots.size();
                slots.add(node);
            }
            slotMap.put(node, existing);
            slotMap.put(rawNode, existing);
            return new SlotExpr(existing);
        }

        if (node instanceof BlendDensityAccessor bd) {
            return compileDepthExpr(bd.gpuPregen$input(), slots, slotMap, memo, depth + 1);
        }
        if (node instanceof ClampAccessor cl) {
            DepthExpr in = compileDepthExpr(cl.gpuPregen$input(), slots, slotMap, memo, depth + 1);
            return in != null ? new ClampExpr(in, cl.gpuPregen$minValue(), cl.gpuPregen$maxValue()) : null;
        }
        if (node instanceof MulOrAddAccessor moa) {
            KeyDispatchDataCodec<? extends DensityFunction> c = node.codec();
            if (c == codecAdd || c == codecMul) {
                DepthExpr in = compileDepthExpr(moa.gpuPregen$input(), slots, slotMap, memo, depth + 1);
                if (in == null) {
                    return null;
                }
                return new MulOrAddExpr(c == codecMul, in, moa.gpuPregen$argument());
            }
            return null;
        }
        if (node instanceof Ap2Accessor ap2) {
            KeyDispatchDataCodec<? extends DensityFunction> c = node.codec();
            int op = (c == codecAdd) ? 0 : (c == codecMul) ? 1 : (c == codecMin) ? 2 : (c == codecMax) ? 3 : -1;
            if (op < 0) {
                return null;
            }
            DepthExpr a = compileDepthExpr(ap2.gpuPregen$arg1(), slots, slotMap, memo, depth + 1);
            if (a == null) {
                return null;
            }
            DepthExpr b = compileDepthExpr(ap2.gpuPregen$arg2(), slots, slotMap, memo, depth + 1);
            return b != null ? new Ap2Expr(op, a, b) : null;
        }
        if (node instanceof MappedAccessor mapped) {
            KeyDispatchDataCodec<? extends DensityFunction> c = node.codec();
            int op = (c == codecAbs) ? 0
                    : (c == codecSquare) ? 1
                    : (c == codecCube) ? 2
                    : (c == codecHalfNeg) ? 3
                    : (c == codecQuarterNeg) ? 4
                    : (c == codecSqueeze) ? 5 : -1;
            if (op < 0) {
                return null;
            }
            DepthExpr in = compileDepthExpr(mapped.gpuPregen$input(), slots, slotMap, memo, depth + 1);
            return in != null ? new MappedExpr(op, in) : null;
        }
        if (node instanceof RangeChoiceAccessor rc) {
            DepthExpr in = compileDepthExpr(rc.gpuPregen$input(), slots, slotMap, memo, depth + 1);
            DepthExpr inRange = in != null ? compileDepthExpr(rc.gpuPregen$whenInRange(), slots, slotMap, memo, depth + 1) : null;
            DepthExpr outRange = inRange != null ? compileDepthExpr(rc.gpuPregen$whenOutOfRange(), slots, slotMap, memo, depth + 1) : null;
            return outRange != null
                    ? new RangeChoiceExpr(in, rc.gpuPregen$minInclusive(), rc.gpuPregen$maxExclusive(), inRange, outRange)
                    : null;
        }
        if (node.getClass().getName().startsWith("dev.worldgen.tectonic.worldgen.densityfunction.")) {
            return compileTectonicDepthExpr(node, slots, slotMap, memo, depth);
        }
        return null;
    }

    private static DepthExpr compileTectonicDepthExpr(
            DensityFunction node,
            List<DensityFunction> slots,
            Map<DensityFunction, Integer> slotMap,
            Map<DensityFunction, Boolean> memo,
            int depth
    ) {
        try {
            Class<?> cls = node.getClass();
            String simpleName = cls.getSimpleName();
            return switch (simpleName) {
                case "ConfigConstant" -> new ConstExpr((double) cls.getMethod("value").invoke(node));
                case "Invert" -> {
                    DepthExpr in = compileDepthExpr((DensityFunction) cls.getMethod("input").invoke(node), slots, slotMap, memo, depth + 1);
                    yield in != null ? new ReciprocalExpr(in) : null;
                }
                case "ConfigClamp" -> {
                    DepthExpr in = compileDepthExpr((DensityFunction) cls.getMethod("input").invoke(node), slots, slotMap, memo, depth + 1);
                    DepthExpr minE = in != null ? compileDepthExpr((DensityFunction) cls.getMethod("min").invoke(node), slots, slotMap, memo, depth + 1) : null;
                    DepthExpr maxE = minE != null ? compileDepthExpr((DensityFunction) cls.getMethod("max").invoke(node), slots, slotMap, memo, depth + 1) : null;
                    yield maxE != null ? new Ap2Expr(3, minE, new Ap2Expr(2, in, maxE)) : null;
                }
                default -> null;
            };
        } catch (Throwable ignored) {
            return null;
        }
    }

    public static DepthLinearDecomp decomposeDepth(DensityFunction fn) {
        if (fn == null) {
            return null;
        }
        DepthLinearDecomp direct = decomposeLinearAdd(fn);
        if (direct != null) {
            return direct;
        }
        DensityFunction unwrapped = unwrapZeroAdd(fn);
        if (unwrapped instanceof RangeChoiceAccessor rc) {
            DensityFunction rangeIn = unwrap(rc.gpuPregen$input(), 0);
            DensityFunction whenIn = unwrap(rc.gpuPregen$whenInRange(), 0);
            if (rangeIn instanceof YClampedGradientAccessor rangeGrad
                    && whenIn instanceof ClampAccessor clamp) {
                DepthLinearDecomp outDecomp = decomposeLinearAdd(rc.gpuPregen$whenOutOfRange());
                DepthLinearDecomp inDecomp = decomposeLinearAdd(unwrapZeroAdd(clamp.gpuPregen$input()));
                if (outDecomp != null && inDecomp != null
                        && outDecomp.fromY() == inDecomp.fromY()
                        && outDecomp.toY() == inDecomp.toY()
                        && Double.compare(outDecomp.fromValue(), inDecomp.fromValue()) == 0
                        && Double.compare(outDecomp.toValue(), inDecomp.toValue()) == 0
                        && (unwrap(outDecomp.base2d(), 0) == unwrap(inDecomp.base2d(), 0)
                                || outDecomp.base2d().equals(inDecomp.base2d()))) {
                    return new DepthLinearDecomp(
                            outDecomp.fromY(),
                            outDecomp.toY(),
                            outDecomp.fromValue(),
                            outDecomp.toValue(),
                            outDecomp.base2d(),
                            true,
                            rangeGrad.gpuPregen$fromY(),
                            rangeGrad.gpuPregen$toY(),
                            rangeGrad.gpuPregen$fromValue(),
                            rangeGrad.gpuPregen$toValue(),
                            rc.gpuPregen$minInclusive(),
                            rc.gpuPregen$maxExclusive(),
                            clamp.gpuPregen$minValue(),
                            clamp.gpuPregen$maxValue()
                    );
                }
            }
        }
        return null;
    }

    private static DepthLinearDecomp decomposeLinearAdd(DensityFunction fn) {
        DensityFunction unwrapped = unwrapZeroAdd(fn);
        if (unwrapped instanceof Ap2Accessor ap2 && unwrapped.codec() == getAddCodec()) {
            DensityFunction a1 = ap2.gpuPregen$arg1();
            DensityFunction a2 = ap2.gpuPregen$arg2();
            DensityFunction u1 = unwrap(a1, 0);
            if (u1 instanceof YClampedGradientAccessor grad && isYIndependent(a2)) {
                return new DepthLinearDecomp(
                        grad.gpuPregen$fromY(),
                        grad.gpuPregen$toY(),
                        grad.gpuPregen$fromValue(),
                        grad.gpuPregen$toValue(),
                        a2
                );
            }
            DensityFunction u2 = unwrap(a2, 0);
            if (u2 instanceof YClampedGradientAccessor grad && isYIndependent(a1)) {
                return new DepthLinearDecomp(
                        grad.gpuPregen$fromY(),
                        grad.gpuPregen$toY(),
                        grad.gpuPregen$fromValue(),
                        grad.gpuPregen$toValue(),
                        a1
                );
            }
        }
        return null;
    }

    public static String describeDepthAst(DensityFunction fn) {
        if (fn == null) {
            return "null";
        }
        DensityFunction u = unwrapZeroAdd(fn);
        if (u == null) {
            return "unwrap->null(" + fn.getClass().getName() + ")";
        }
        String baseName = u.getClass().getSimpleName();
        if (baseName.isEmpty()) {
            baseName = u.getClass().getName();
        }
        if (u instanceof RangeChoiceAccessor rc) {
            DensityFunction rIn = unwrapZeroAdd(rc.gpuPregen$input());
            DensityFunction wIn = unwrapZeroAdd(rc.gpuPregen$whenInRange());
            DensityFunction wOut = unwrapZeroAdd(rc.gpuPregen$whenOutOfRange());
            return "RangeChoice(in=" + safeSimple(rIn)
                    + ",whenIn=" + safeSimple(wIn)
                    + ",whenOut=" + safeSimple(wOut) + ")";
        }
        if (u instanceof Ap2Accessor ap2) {
            DensityFunction a1 = unwrapZeroAdd(ap2.gpuPregen$arg1());
            DensityFunction a2 = unwrapZeroAdd(ap2.gpuPregen$arg2());
            return baseName + "(arg1=" + safeSimple(a1) + "[2d=" + isYIndependent(a1)
                    + "],arg2=" + safeSimple(a2) + "[2d=" + isYIndependent(a2) + "])";
        }
        if (u instanceof MulOrAddAccessor moa) {
            DensityFunction in = unwrapZeroAdd(moa.gpuPregen$input());
            return baseName + "(arg=" + moa.gpuPregen$argument() + ",in=" + safeSimple(in)
                    + "[2d=" + isYIndependent(in) + "])";
        }
        return baseName + "(" + u.getClass().getName() + ")";
    }

    private static String safeSimple(DensityFunction fn) {
        if (fn == null) {
            return "null";
        }
        String s = fn.getClass().getSimpleName();
        return s.isEmpty() ? fn.getClass().getName() : s;
    }

    private static DensityFunction unwrapZeroAdd(DensityFunction node) {
        DensityFunction current = unwrap(node, 0);
        for (int i = 0; i < MAX_DEPTH && current != null; i++) {
            if (current instanceof MulOrAddAccessor moa
                    && current.codec() == getAddCodec()
                    && moa.gpuPregen$argument() == 0.0) {
                current = unwrap(moa.gpuPregen$input(), 0);
                continue;
            }
            if (current instanceof Ap2Accessor ap2 && current.codec() == getAddCodec()) {
                DensityFunction u1 = unwrap(ap2.gpuPregen$arg1(), 0);
                if (u1 instanceof ConstantAccessor c && c.gpuPregen$value() == 0.0) {
                    current = unwrap(ap2.gpuPregen$arg2(), 0);
                    continue;
                }
                DensityFunction u2 = unwrap(ap2.gpuPregen$arg2(), 0);
                if (u2 instanceof ConstantAccessor c && c.gpuPregen$value() == 0.0) {
                    current = unwrap(ap2.gpuPregen$arg1(), 0);
                    continue;
                }
            }
            break;
        }
        return current;
    }

    private static DensityFunction unwrap(DensityFunction node, int depth) {
        DensityFunction current = node;
        for (int i = depth; i < MAX_DEPTH && current != null; i++) {
            if (current instanceof DensityFunctions.HolderHolder hh) {
                current = hh.function().value();
                continue;
            }
            if (current instanceof DensityFunctions.MarkerOrMarked mm) {
                current = mm.wrapped();
                continue;
            }
            String name = current.getClass().getName();
            if (name.startsWith("dev.superchunk.com.ishland.c2me.opts.dfc.common.gen.")) {
                try {
                    Method m = current.getClass().getMethod("superchunk$fallback");
                    Object next = m.invoke(current);
                    if (next instanceof DensityFunction df && df != current) {
                        current = df;
                        continue;
                    }
                } catch (Throwable ignored) {
                }
            } else if (name.startsWith("net.minecraft.world.level.levelgen.NoiseChunk$")) {
                try {
                    Method m = current.getClass().getMethod("wrapped");
                    Object next = m.invoke(current);
                    if (next instanceof DensityFunction df && df != current) {
                        current = df;
                        continue;
                    }
                } catch (Throwable ignored) {
                }
            }
            break;
        }
        return current;
    }

    private static boolean checkYIndependent(
            DensityFunction rawNode,
            Map<DensityFunction, Boolean> memo,
            int depth
    ) {
        if (rawNode == null || depth >= MAX_DEPTH) {
            return false;
        }
        Boolean cached = memo.get(rawNode);
        if (cached != null) {
            return cached;
        }
        DensityFunction node = unwrap(rawNode, depth);
        if (node == null) {
            memo.put(rawNode, Boolean.FALSE);
            return false;
        }
        if (node != rawNode) {
            cached = memo.get(node);
            if (cached != null) {
                memo.put(rawNode, cached);
                return cached;
            }
        }

        // Prevent infinite recursion on cyclic graphs
        memo.put(rawNode, Boolean.FALSE);
        boolean result = evaluateYIndependence(node, memo, depth + 1);
        memo.put(rawNode, result);
        if (node != rawNode) {
            memo.put(node, result);
        }
        return result;
    }

    private static boolean evaluateYIndependence(
            DensityFunction node,
            Map<DensityFunction, Boolean> memo,
            int depth
    ) {
        if (node instanceof ConstantAccessor
                || node instanceof ShiftAAccessor
                || node instanceof ShiftBAccessor) {
            return true;
        }
        if (node instanceof NoiseAccessor noise) {
            return noise.gpuPregen$yScale() == 0.0;
        }
        if (node instanceof ShiftedNoiseAccessor shifted) {
            return shifted.gpuPregen$yScale() == 0.0
                    && checkYIndependent(shifted.gpuPregen$shiftX(), memo, depth)
                    && checkYIndependent(shifted.gpuPregen$shiftY(), memo, depth)
                    && checkYIndependent(shifted.gpuPregen$shiftZ(), memo, depth);
        }
        if (node instanceof ClampAccessor clamp) {
            return checkYIndependent(clamp.gpuPregen$input(), memo, depth);
        }
        if (node instanceof MappedAccessor mapped) {
            return checkYIndependent(mapped.gpuPregen$input(), memo, depth);
        }
        if (node instanceof MulOrAddAccessor moa) {
            return checkYIndependent(moa.gpuPregen$input(), memo, depth);
        }
        if (node instanceof Ap2Accessor ap2) {
            return checkYIndependent(ap2.gpuPregen$arg1(), memo, depth)
                    && checkYIndependent(ap2.gpuPregen$arg2(), memo, depth);
        }
        if (node instanceof RangeChoiceAccessor rc) {
            return checkYIndependent(rc.gpuPregen$input(), memo, depth)
                    && checkYIndependent(rc.gpuPregen$whenInRange(), memo, depth)
                    && checkYIndependent(rc.gpuPregen$whenOutOfRange(), memo, depth);
        }
        if (node instanceof DensityFunctions.Spline sp) {
            return isSplineYIndependent(sp.spline(), memo, depth);
        }

        String simpleName = node.getClass().getSimpleName();
        if ("BlendAlpha".equals(simpleName) || "BlendOffset".equals(simpleName)) {
            return true;
        }
        if (node.getClass().getName().startsWith("dev.worldgen.tectonic.worldgen.densityfunction.")) {
            Boolean tecResult = evaluateTectonicYIndependence(node, simpleName, memo, depth);
            if (tecResult != null) {
                return tecResult;
            }
        }
        double min = node.minValue();
        double max = node.maxValue();
        if (min == max && !Double.isNaN(min) && !Double.isInfinite(min)) {
            return true;
        }
        return false;
    }

    private static Boolean evaluateTectonicYIndependence(
            DensityFunction node,
            String simpleName,
            Map<DensityFunction, Boolean> memo,
            int depth
    ) {
        try {
            Class<?> cls = node.getClass();
            return switch (simpleName) {
                case "ConfigConstant" -> Boolean.TRUE;
                case "ConfigClamp" -> {
                    DensityFunction input = (DensityFunction) cls.getMethod("input").invoke(node);
                    DensityFunction minFn = (DensityFunction) cls.getMethod("min").invoke(node);
                    DensityFunction maxFn = (DensityFunction) cls.getMethod("max").invoke(node);
                    yield checkYIndependent(input, memo, depth)
                            && checkYIndependent(minFn, memo, depth)
                            && checkYIndependent(maxFn, memo, depth);
                }
                case "Invert" -> {
                    DensityFunction input = (DensityFunction) cls.getMethod("input").invoke(node);
                    yield checkYIndependent(input, memo, depth);
                }
                case "ConfigNoise" -> {
                    DensityFunction shiftX = (DensityFunction) cls.getMethod("shiftX").invoke(node);
                    DensityFunction shiftZ = (DensityFunction) cls.getMethod("shiftZ").invoke(node);
                    yield checkYIndependent(shiftX, memo, depth)
                            && checkYIndependent(shiftZ, memo, depth);
                }
                default -> null;
            };
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static boolean isSplineYIndependent(
            CubicSpline<?, ?> spline,
            Map<DensityFunction, Boolean> memo,
            int depth
    ) {
        if (depth >= MAX_DEPTH || spline == null) {
            return false;
        }
        if (spline instanceof CubicSpline.Constant<?, ?>) {
            return true;
        }
        if (spline instanceof CubicSpline.Multipoint<?, ?> mp) {
            ToFloatFunction<?> coord = mp.coordinate();
            if (!(coord instanceof DensityFunctions.Spline.Coordinate sc)) {
                return false;
            }
            if (!checkYIndependent(sc.function().value(), memo, depth + 1)) {
                return false;
            }
            for (CubicSpline<?, ?> child : mp.values()) {
                if (!isSplineYIndependent(child, memo, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }
}

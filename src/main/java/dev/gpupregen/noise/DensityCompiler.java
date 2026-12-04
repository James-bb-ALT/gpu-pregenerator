package dev.gpupregen.noise;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.mixin.density.Ap2Accessor;
import dev.gpupregen.mixin.density.BlendDensityAccessor;
import dev.gpupregen.mixin.density.BlendedNoiseAccessor;
import dev.gpupregen.mixin.density.ClampAccessor;
import dev.gpupregen.mixin.density.ConstantAccessor;
import dev.gpupregen.mixin.density.MappedAccessor;
import dev.gpupregen.mixin.density.MulOrAddAccessor;
import dev.gpupregen.mixin.density.NoiseAccessor;
import dev.gpupregen.mixin.density.RangeChoiceAccessor;
import dev.gpupregen.mixin.density.ShiftAAccessor;
import dev.gpupregen.mixin.density.ShiftAccessor;
import dev.gpupregen.mixin.density.ShiftBAccessor;
import dev.gpupregen.mixin.density.ShiftedNoiseAccessor;
import dev.gpupregen.mixin.density.WeirdScaledAccessor;
import dev.gpupregen.mixin.density.YClampedGradientAccessor;
import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Compiles a Minecraft 1.20.1 {@link DensityFunction} AST into a flat {@link DensityProgram}
 * using Mixin {@code @Accessor} interfaces (zero reflection, zero Java 17 module restrictions).
 */
public final class DensityCompiler {

    private final List<Integer> opcodes = new ArrayList<>();
    private final List<Integer> operands = new ArrayList<>();
    private final List<Double> constants = new ArrayList<>();
    private final List<Double> clampBounds = new ArrayList<>();
    private final List<Integer> gradientYBounds = new ArrayList<>();
    private final List<Double> gradientValues = new ArrayList<>();
    private final List<Double> rangeBounds = new ArrayList<>();
    private final NoiseTablePool noisePool = new NoiseTablePool();
    private final SplineTablePool splinePool = new SplineTablePool();
    private final Map<DensityFunction, Integer> coordVarMap = new IdentityHashMap<>();
    private int nextVarIdx = 0;
    private int branchDepth = 0;
    private final List<DensityFunction> fallbackNodes = new ArrayList<>();
    private final Set<String> loggedUnsupported = new HashSet<>();

    private int currentDepth = 0;
    private int maxDepth = 0;
    private boolean pureGpuCompatible = true;

    private static volatile boolean codecsInitialized = false;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_ADD;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_MUL;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_MIN;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_MAX;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_ABS;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_SQUARE;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_CUBE;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_HALF_NEG;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_QUARTER_NEG;
    private static KeyDispatchDataCodec<? extends DensityFunction> CODEC_SQUEEZE;

    private static void ensureCodecsInitialized() {
        if (codecsInitialized) {
            return;
        }
        DensityFunction z = DensityFunctions.zero();
        CODEC_ADD = DensityFunctions.add(z, z).codec();
        CODEC_MUL = DensityFunctions.mul(z, z).codec();
        CODEC_MIN = DensityFunctions.min(z, z).codec();
        CODEC_MAX = DensityFunctions.max(z, z).codec();
        CODEC_ABS = z.abs().codec();
        CODEC_SQUARE = z.square().codec();
        CODEC_CUBE = z.cube().codec();
        CODEC_HALF_NEG = z.halfNegative().codec();
        CODEC_QUARTER_NEG = z.quarterNegative().codec();
        CODEC_SQUEEZE = z.squeeze().codec();
        codecsInitialized = true;
    }

    private DensityCompiler() {
    }

    public static DensityProgram compile(DensityFunction root) {
        ensureCodecsInitialized();
        DensityCompiler compiler = new DensityCompiler();
        compiler.emitNode(root);
        return compiler.build();
    }

    private void emitNode(DensityFunction node) {
        if (node instanceof DensityFunctions.HolderHolder hh) {
            emitNode(hh.function().value());
            return;
        }
        if (node instanceof DensityFunctions.MarkerOrMarked mm) {
            emitNode(mm.wrapped());
            return;
        }
        if (node instanceof DensityFunctions.BeardifierOrMarker) {
            emitConst(0.0);
            return;
        }
        String className = node.getClass().getName();
        if (className.startsWith("dev.superchunk.com.ishland.c2me.opts.dfc.common.gen.")) {
            try {
                DensityFunction unwrapped = (DensityFunction) node.getClass().getMethod("superchunk$fallback").invoke(node);
                if (unwrapped != null && unwrapped != node) {
                    emitNode(unwrapped);
                    return;
                }
            } catch (Throwable ignored) {
            }
        }
        if (node instanceof BlendDensityAccessor bd) {
            emitNode(bd.gpuPregen$input());
            return;
        }
        if (node instanceof ConstantAccessor c) {
            emitConst(c.gpuPregen$value());
            return;
        }
        if (node instanceof YClampedGradientAccessor g) {
            int idx = gradientYBounds.size() / 2;
            gradientYBounds.add(g.gpuPregen$fromY());
            gradientYBounds.add(g.gpuPregen$toY());
            gradientValues.add(g.gpuPregen$fromValue());
            gradientValues.add(g.gpuPregen$toValue());
            emit(DensityOp.OP_PUSH_Y_GRADIENT, idx, +1);
            return;
        }
        if (node instanceof ClampAccessor cl) {
            emitNode(cl.gpuPregen$input());
            int idx = clampBounds.size() / 2;
            clampBounds.add(cl.gpuPregen$minValue());
            clampBounds.add(cl.gpuPregen$maxValue());
            emit(DensityOp.OP_CLAMP, idx, 0);
            return;
        }
        if (node instanceof MulOrAddAccessor moa) {
            KeyDispatchDataCodec<? extends DensityFunction> c = node.codec();
            int op = (c == CODEC_MUL) ? DensityOp.OP_MUL : (c == CODEC_ADD ? DensityOp.OP_ADD : -1);
            if (op != -1) {
                emitNode(moa.gpuPregen$input());
                emitConst(moa.gpuPregen$argument());
                emit(op, 0, -1);
                return;
            }
        }
        if (node instanceof BlendedNoiseAccessor bn) {
            int slot = noisePool.addBlendedNoise(
                    bn.gpuPregen$mainNoise(),
                    bn.gpuPregen$minLimitNoise(),
                    bn.gpuPregen$maxLimitNoise(),
                    bn.gpuPregen$xzMultiplier(),
                    bn.gpuPregen$yMultiplier(),
                    bn.gpuPregen$xzFactor(),
                    bn.gpuPregen$yFactor(),
                    bn.gpuPregen$smearScaleMultiplier()
            );
            if (slot >= 0) {
                emit(DensityOp.OP_BLENDED_NOISE, slot, +1);
                return;
            }
        }
        if (node instanceof Ap2Accessor ap2) {
            KeyDispatchDataCodec<? extends DensityFunction> c = node.codec();
            int op = (c == CODEC_ADD) ? DensityOp.OP_ADD
                    : (c == CODEC_MUL) ? DensityOp.OP_MUL
                    : (c == CODEC_MIN) ? DensityOp.OP_MIN
                    : (c == CODEC_MAX) ? DensityOp.OP_MAX : -1;
            if (op != -1) {
                emitNode(ap2.gpuPregen$arg1());
                emitNode(ap2.gpuPregen$arg2());
                emit(op, 0, -1);
                return;
            }
        }
        if (node instanceof MappedAccessor mapped) {
            KeyDispatchDataCodec<? extends DensityFunction> c = node.codec();
            int op = (c == CODEC_ABS) ? DensityOp.OP_ABS
                    : (c == CODEC_SQUARE) ? DensityOp.OP_SQUARE
                    : (c == CODEC_CUBE) ? DensityOp.OP_CUBE
                    : (c == CODEC_HALF_NEG) ? DensityOp.OP_HALF_NEGATIVE
                    : (c == CODEC_QUARTER_NEG) ? DensityOp.OP_QUARTER_NEGATIVE
                    : (c == CODEC_SQUEEZE) ? DensityOp.OP_SQUEEZE : -1;
            if (op != -1) {
                emitNode(mapped.gpuPregen$input());
                emit(op, 0, 0);
                return;
            }
        }
        if (node instanceof NoiseAccessor n) {
            DensityFunction.NoiseHolder holder = n.gpuPregen$noise();
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), n.gpuPregen$xzScale(), n.gpuPregen$yScale());
                if (slot >= 0) {
                    emit(DensityOp.OP_NOISE_3D, slot, +1);
                    return;
                }
            }
        }
        if (node instanceof ShiftAAccessor sn) {
            DensityFunction.NoiseHolder holder = sn.gpuPregen$offsetNoise();
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 0.25, 0.0);
                if (slot >= 0) {
                    emit(DensityOp.OP_SHIFT_A, slot, +1);
                    return;
                }
            }
        }
        if (node instanceof ShiftBAccessor sn) {
            DensityFunction.NoiseHolder holder = sn.gpuPregen$offsetNoise();
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 0.25, 0.25);
                if (slot >= 0) {
                    emit(DensityOp.OP_SHIFT_B, slot, +1);
                    return;
                }
            }
        }
        if (node instanceof ShiftAccessor sn) {
            DensityFunction.NoiseHolder holder = sn.gpuPregen$offsetNoise();
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 0.25, 0.25);
                if (slot >= 0) {
                    emit(DensityOp.OP_SHIFT, slot, +1);
                    return;
                }
            }
        }
        if (node instanceof ShiftedNoiseAccessor sn) {
            DensityFunction.NoiseHolder holder = sn.gpuPregen$noise();
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), sn.gpuPregen$xzScale(), sn.gpuPregen$yScale());
                if (slot >= 0) {
                    emitNode(sn.gpuPregen$shiftX());
                    emitNode(sn.gpuPregen$shiftY());
                    emitNode(sn.gpuPregen$shiftZ());
                    emit(DensityOp.OP_SHIFTED_NOISE, slot, -2);
                    return;
                }
            }
        }
        if (node instanceof WeirdScaledAccessor wss) {
            DensityFunction.NoiseHolder holder = wss.gpuPregen$noise();
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 1.0, 1.0);
                if (slot >= 0) {
                    emitNode(wss.gpuPregen$input());
                    // TYPE1 has maxRarity=2.0, TYPE2 has maxRarity=3.0
                    int op = node.maxValue() > holder.maxValue() * 2.5
                            ? DensityOp.OP_WEIRD_SCALED_T2
                            : DensityOp.OP_WEIRD_SCALED_T1;
                    emit(op, slot, 0);
                    return;
                }
            }
        }
        if (node instanceof RangeChoiceAccessor rc) {
            emitNode(rc.gpuPregen$input());
            int rangeIdx = rangeBounds.size() / 2;
            rangeBounds.add(rc.gpuPregen$minInclusive());
            rangeBounds.add(rc.gpuPregen$maxExclusive());
            int checkPc = opcodes.size();
            emit(DensityOp.OP_RANGE_CHECK, rangeIdx, -1);
            Map<DensityFunction, Integer> savedVars = new IdentityHashMap<>(coordVarMap);
            int savedNextVar = nextVarIdx;
            branchDepth++;
            try {
                emitNode(rc.gpuPregen$whenInRange());
                int jumpPc = opcodes.size();
                emit(DensityOp.OP_JUMP, 0, -1);
                int falseTarget = opcodes.size();
                operands.set(checkPc, (falseTarget << 16) | (rangeIdx & 0xFFFF));
                coordVarMap.clear();
                coordVarMap.putAll(savedVars);
                nextVarIdx = savedNextVar;
                emitNode(rc.gpuPregen$whenOutOfRange());
                coordVarMap.clear();
                coordVarMap.putAll(savedVars);
                nextVarIdx = savedNextVar;
                int endTarget = opcodes.size();
                operands.set(jumpPc, endTarget);
            } finally {
                branchDepth--;
            }
            return;
        }
        if (node instanceof DensityFunctions.Spline sp) {
            Map<DensityFunction, Integer> splineSavedVars = new IdentityHashMap<>(coordVarMap);
            int splineSavedNextVar = nextVarIdx;
            int rootRef = splinePool.addSpline(sp.spline(), coordFn -> {
                DensityFunction key = unwrapForDedup(coordFn);
                Integer existing = coordVarMap.get(key);
                if (existing != null) {
                    return existing;
                }
                int varIdx = nextVarIdx++;
                if (varIdx < 256) {
                    coordVarMap.put(key, varIdx);
                    emitNode(coordFn);
                    emit(DensityOp.OP_STORE_VAR, varIdx, -1);
                    return varIdx;
                }
                if (loggedUnsupported.add("SPLINE_VARS_OVERFLOW")) {
                    GpuPregenMod.LOGGER.warn("DensityCompiler exceeded 256 spline vars (nextVarIdx={})", nextVarIdx);
                }
                pureGpuCompatible = false;
                return 255;
            });
            emit(DensityOp.OP_SPLINE_EVAL, rootRef, +1);
            if (nextVarIdx > 200) {
                coordVarMap.clear();
                coordVarMap.putAll(splineSavedVars);
                nextVarIdx = splineSavedNextVar;
            }
            return;
        }

        String simpleName = node.getClass().getSimpleName();
        if ("BlendAlpha".equals(simpleName)) {
            emit(DensityOp.OP_BLEND_ALPHA, 0, +1);
            return;
        }
        if ("BlendOffset".equals(simpleName)) {
            emit(DensityOp.OP_BLEND_OFFSET, 0, +1);
            return;
        }
        if ("EndIslandDensityFunction".equals(simpleName)) {
            int permSlot = noisePool.addSimplexPermTable(node);
            if (permSlot >= 0) {
                emit(DensityOp.OP_END_ISLANDS, permSlot, +1);
                return;
            }
        }

        if (node.getClass().getName().startsWith("dev.worldgen.tectonic.worldgen.densityfunction.")) {
            if (tryCompileTectonicNode(node, simpleName)) {
                return;
            }
        }

        // Fallback for any custom/unsupported DensityFunctions
        pureGpuCompatible = false;
        if (loggedUnsupported.size() < 8 && loggedUnsupported.add(node.getClass().getName())) {
            GpuPregenMod.LOGGER.info("DensityCompiler fallback node: {} ({})", simpleName, node.getClass().getName());
        }
        int idx = fallbackNodes.size();
        fallbackNodes.add(node);
        emit(DensityOp.OP_FALLBACK_NODE, idx, +1);
    }

    private boolean tryCompileTectonicNode(DensityFunction node, String simpleName) {
        try {
            Class<?> cls = node.getClass();
            switch (simpleName) {
                case "ConfigConstant" -> {
                    double value = (double) cls.getMethod("value").invoke(node);
                    emitConst(value);
                    return true;
                }
                case "ConfigClamp" -> {
                    DensityFunction input = (DensityFunction) cls.getMethod("input").invoke(node);
                    DensityFunction minFn = (DensityFunction) cls.getMethod("min").invoke(node);
                    DensityFunction maxFn = (DensityFunction) cls.getMethod("max").invoke(node);
                    emitNode(input);
                    emitNode(maxFn);
                    emit(DensityOp.OP_MIN, 0, -1);
                    emitNode(minFn);
                    emit(DensityOp.OP_MAX, 0, -1);
                    return true;
                }
                case "Invert" -> {
                    DensityFunction input = (DensityFunction) cls.getMethod("input").invoke(node);
                    emitNode(input);
                    emit(DensityOp.OP_RECIPROCAL, 0, 0);
                    return true;
                }
                case "ConfigNoise" -> {
                    DensityFunction.NoiseHolder holder = (DensityFunction.NoiseHolder) cls.getMethod("noise").invoke(node);
                    if (holder == null || holder.noise() == null) {
                        return false;
                    }
                    DensityFunction shiftX = (DensityFunction) cls.getMethod("shiftX").invoke(node);
                    DensityFunction shiftZ = (DensityFunction) cls.getMethod("shiftZ").invoke(node);
                    double scale = (double) cls.getMethod("scale").invoke(node);
                    double multiplier = (double) cls.getMethod("multiplier").invoke(node);
                    double offset = (double) cls.getMethod("offset").invoke(node);
                    int slot = noisePool.addNormalNoise(holder.noise(), scale, 0.0);
                    if (slot < 0) {
                        return false;
                    }
                    emitNode(shiftX);
                    emitConst(0.0);
                    emitNode(shiftZ);
                    emit(DensityOp.OP_SHIFTED_NOISE, slot, -2);
                    emitConst(multiplier);
                    emit(DensityOp.OP_MUL, 0, -1);
                    emitConst(offset);
                    emit(DensityOp.OP_ADD, 0, -1);
                    return true;
                }
                default -> {
                    return false;
                }
            }
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.debug("Tectonic node {} fallback: {}", simpleName, t.getMessage());
            return false;
        }
    }

    private static DensityFunction unwrapForDedup(DensityFunction node) {
        DensityFunction cur = node;
        int guard = 0;
        while (cur != null && guard++ < 16) {
            if (cur instanceof DensityFunctions.HolderHolder hh) {
                cur = hh.function().value();
            } else if (cur instanceof DensityFunctions.MarkerOrMarked mm) {
                cur = mm.wrapped();
            } else if (cur.getClass().getName().startsWith("dev.superchunk.com.ishland.c2me.opts.dfc.common.gen.")) {
                try {
                    DensityFunction unwrapped = (DensityFunction) cur.getClass().getMethod("superchunk$fallback").invoke(cur);
                    if (unwrapped == null || unwrapped == cur) {
                        break;
                    }
                    cur = unwrapped;
                } catch (Throwable ignored) {
                    break;
                }
            } else {
                break;
            }
        }
        return cur;
    }

    private void emitConst(double value) {
        int idx = constants.size();
        constants.add(value);
        emit(DensityOp.OP_PUSH_CONST, idx, +1);
    }

    private void emit(int opcode, int operand, int stackDelta) {
        opcodes.add(opcode);
        operands.add(operand);
        currentDepth += stackDelta;
        if (currentDepth > maxDepth) {
            maxDepth = currentDepth;
        }
    }

    private DensityProgram build() {
        return new DensityProgram(
                opcodes.stream().mapToInt(Integer::intValue).toArray(),
                operands.stream().mapToInt(Integer::intValue).toArray(),
                constants.stream().mapToDouble(Double::doubleValue).toArray(),
                clampBounds.stream().mapToDouble(Double::doubleValue).toArray(),
                gradientYBounds.stream().mapToInt(Integer::intValue).toArray(),
                gradientValues.stream().mapToDouble(Double::doubleValue).toArray(),
                rangeBounds.stream().mapToDouble(Double::doubleValue).toArray(),
                noisePool.toNoiseEntriesArray(),
                noisePool.toNoiseScalarsArray(),
                noisePool.toFlatPermTables(),
                noisePool.toOctaveParamsArray(),
                splinePool.toNodesArray(),
                splinePool.toFloatsArray(),
                splinePool.toChildrenArray(),
                fallbackNodes.toArray(DensityFunction[]::new),
                Math.max(1, maxDepth),
                pureGpuCompatible
        );
    }
}

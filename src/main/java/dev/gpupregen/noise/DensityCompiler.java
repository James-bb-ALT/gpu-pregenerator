package dev.gpupregen.noise;

import dev.gpupregen.GpuPregenMod;
import net.minecraft.core.Holder;
import net.minecraft.util.CubicSpline;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;

import java.lang.reflect.RecordComponent;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Compiles a Minecraft 1.20.1 {@link DensityFunction} AST into a flat {@link DensityProgram}.
 * Uses safe RecordComponent inspection for package-private vanilla DensityFunctions records
 * so no fragile Mixin access wideners are required, and gracefully wraps unknown/modded
 * nodes in {@link DensityOp#OP_FALLBACK_NODE}.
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
    private final List<DensityFunction> fallbackNodes = new ArrayList<>();
    private final Set<String> loggedUnsupported = new HashSet<>();

    private int currentDepth = 0;
    private int maxDepth = 0;
    private boolean pureGpuCompatible = true;

    private DensityCompiler() {
    }

    public static DensityProgram compile(DensityFunction root) {
        DensityCompiler compiler = new DensityCompiler();
        compiler.emitNode(root);
        return compiler.build();
    }

    private void emitNode(DensityFunction node) {
        String simpleName = node.getClass().getSimpleName();
        Class<?> cls = node.getClass();

        // Unwrap HolderHolder & Marker/cache wrappers transparently
        if ("HolderHolder".equals(simpleName) && cls.isRecord()) {
            Holder<?> holder = readRecordField(node, Holder.class, 0);
            if (holder != null && holder.value() instanceof DensityFunction inner) {
                emitNode(inner);
                return;
            }
        }

        if ("Marker".equals(simpleName) && cls.isRecord()) {
            DensityFunction wrapped = readRecordField(node, DensityFunction.class, 1);
            if (wrapped != null) {
                emitNode(wrapped);
                return;
            }
        }

        if ("BeardifierMarker".equals(simpleName)) {
            emitConst(0.0);
            return;
        }

        if ("Constant".equals(simpleName) && cls.isRecord()) {
            Double val = readRecordField(node, Double.class, 0);
            if (val != null) {
                emitConst(val);
                return;
            }
        }

        if ("YClampedGradient".equals(simpleName) && cls.isRecord()) {
            Integer fromY = readRecordField(node, Integer.class, 0);
            Integer toY = readRecordField(node, Integer.class, 1);
            Double fromVal = readRecordField(node, Double.class, 2);
            Double toVal = readRecordField(node, Double.class, 3);
            if (fromY != null && toY != null && fromVal != null && toVal != null) {
                int idx = gradientYBounds.size() / 2;
                gradientYBounds.add(fromY);
                gradientYBounds.add(toY);
                gradientValues.add(fromVal);
                gradientValues.add(toVal);
                emit(DensityOp.OP_PUSH_Y_GRADIENT, idx, +1);
                return;
            }
        }

        if ("Clamp".equals(simpleName) && cls.isRecord()) {
            DensityFunction input = readRecordField(node, DensityFunction.class, 0);
            Double minV = readRecordField(node, Double.class, 1);
            Double maxV = readRecordField(node, Double.class, 2);
            if (input != null && minV != null && maxV != null) {
                emitNode(input);
                int idx = clampBounds.size() / 2;
                clampBounds.add(minV);
                clampBounds.add(maxV);
                emit(DensityOp.OP_CLAMP, idx, 0);
                return;
            }
        }

        if ("Ap2".equals(simpleName) && cls.isRecord()) {
            Object typeObj = readRecordField(node, Object.class, 0);
            DensityFunction arg1 = readRecordField(node, DensityFunction.class, 1);
            DensityFunction arg2 = readRecordField(node, DensityFunction.class, 2);
            if (typeObj != null && arg1 != null && arg2 != null) {
                emitNode(arg1);
                emitNode(arg2);
                int op = switch (typeObj.toString()) {
                    case "ADD" -> DensityOp.OP_ADD;
                    case "MUL" -> DensityOp.OP_MUL;
                    case "MIN" -> DensityOp.OP_MIN;
                    case "MAX" -> DensityOp.OP_MAX;
                    default -> -1;
                };
                if (op != -1) {
                    emit(op, 0, -1);
                    return;
                }
            }
        }

        if ("Mapped".equals(simpleName) && cls.isRecord()) {
            Object typeObj = readRecordField(node, Object.class, 0);
            DensityFunction input = readRecordField(node, DensityFunction.class, 1);
            if (typeObj != null && input != null) {
                int op = switch (typeObj.toString()) {
                    case "ABS" -> DensityOp.OP_ABS;
                    case "SQUARE" -> DensityOp.OP_SQUARE;
                    case "CUBE" -> DensityOp.OP_CUBE;
                    case "HALF_NEGATIVE" -> DensityOp.OP_HALF_NEGATIVE;
                    case "QUARTER_NEGATIVE" -> DensityOp.OP_QUARTER_NEGATIVE;
                    case "SQUEEZE" -> DensityOp.OP_SQUEEZE;
                    default -> -1;
                };
                if (op != -1) {
                    emitNode(input);
                    emit(op, 0, 0);
                    return;
                }
            }
        }

        if ("BlendAlpha".equals(simpleName)) {
            emit(DensityOp.OP_BLEND_ALPHA, 0, +1);
            return;
        }
        if ("BlendOffset".equals(simpleName)) {
            emit(DensityOp.OP_BLEND_OFFSET, 0, +1);
            return;
        }

        if ("Noise".equals(simpleName) && cls.isRecord()) {
            DensityFunction.NoiseHolder holder = readRecordField(node, DensityFunction.NoiseHolder.class, 0);
            Double xzScale = readRecordField(node, Double.class, 1);
            Double yScale = readRecordField(node, Double.class, 2);
            if (holder != null && holder.noise() != null && xzScale != null && yScale != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), xzScale, yScale);
                if (slot >= 0) {
                    emit(DensityOp.OP_NOISE_3D, slot, +1);
                    return;
                }
            }
        }

        if ("ShiftA".equals(simpleName) && cls.isRecord()) {
            DensityFunction.NoiseHolder holder = readRecordField(node, DensityFunction.NoiseHolder.class, 0);
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 0.25, 0.0);
                if (slot >= 0) {
                    emit(DensityOp.OP_SHIFT_A, slot, +1);
                    return;
                }
            }
        }

        if ("ShiftB".equals(simpleName) && cls.isRecord()) {
            DensityFunction.NoiseHolder holder = readRecordField(node, DensityFunction.NoiseHolder.class, 0);
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 0.25, 0.25);
                if (slot >= 0) {
                    emit(DensityOp.OP_SHIFT_B, slot, +1);
                    return;
                }
            }
        }

        if ("Shift".equals(simpleName) && cls.isRecord()) {
            DensityFunction.NoiseHolder holder = readRecordField(node, DensityFunction.NoiseHolder.class, 0);
            if (holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 0.25, 0.25);
                if (slot >= 0) {
                    emit(DensityOp.OP_SHIFT, slot, +1);
                    return;
                }
            }
        }

        if ("ShiftedNoise".equals(simpleName) && cls.isRecord()) {
            DensityFunction shiftX = readRecordField(node, DensityFunction.class, 0);
            DensityFunction shiftY = readRecordField(node, DensityFunction.class, 1);
            DensityFunction shiftZ = readRecordField(node, DensityFunction.class, 2);
            Double xzScale = readRecordField(node, Double.class, 3);
            Double yScale = readRecordField(node, Double.class, 4);
            DensityFunction.NoiseHolder holder = readRecordField(node, DensityFunction.NoiseHolder.class, 5);
            if (shiftX != null && shiftY != null && shiftZ != null
                    && xzScale != null && yScale != null && holder != null && holder.noise() != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), xzScale, yScale);
                if (slot >= 0) {
                    emitNode(shiftX);
                    emitNode(shiftY);
                    emitNode(shiftZ);
                    emit(DensityOp.OP_SHIFTED_NOISE, slot, -2);
                    return;
                }
            }
        }

        if ("WeirdScaledSampler".equals(simpleName) && cls.isRecord()) {
            DensityFunction input = readRecordField(node, DensityFunction.class, 0);
            DensityFunction.NoiseHolder holder = readRecordField(node, DensityFunction.NoiseHolder.class, 1);
            Object mapperObj = readRecordField(node, Object.class, 2);
            if (input != null && holder != null && holder.noise() != null && mapperObj != null) {
                int slot = noisePool.addNormalNoise(holder.noise(), 1.0, 1.0);
                if (slot >= 0) {
                    emitNode(input);
                    int op = "TYPE2".equals(mapperObj.toString())
                            ? DensityOp.OP_WEIRD_SCALED_T2
                            : DensityOp.OP_WEIRD_SCALED_T1;
                    emit(op, slot, 0);
                    return;
                }
            }
        }

        if ("Spline".equals(simpleName) && cls.isRecord()) {
            @SuppressWarnings("unchecked")
            CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> spline =
                    readRecordField(node, CubicSpline.class, 0);
            if (spline != null) {
                int rootRef = splinePool.addSpline(spline, coordFn -> {
                    Integer existing = coordVarMap.get(coordFn);
                    if (existing != null) {
                        return existing;
                    }
                    int varIdx = nextVarIdx++;
                    if (varIdx < 32) {
                        coordVarMap.put(coordFn, varIdx);
                        emitNode(coordFn);
                        emit(DensityOp.OP_STORE_VAR, varIdx, -1);
                    }
                    return Math.min(varIdx, 31);
                });
                emit(DensityOp.OP_SPLINE_EVAL, rootRef, +1);
                return;
            }
        }

        if ("RangeChoice".equals(simpleName) && cls.isRecord()) {
            DensityFunction input = readRecordField(node, DensityFunction.class, 0);
            Double minInc = readRecordField(node, Double.class, 1);
            Double maxExc = readRecordField(node, Double.class, 2);
            DensityFunction whenInRange = readRecordField(node, DensityFunction.class, 3);
            DensityFunction whenOutOfRange = readRecordField(node, DensityFunction.class, 4);
            if (input != null && minInc != null && maxExc != null && whenInRange != null && whenOutOfRange != null) {
                emitNode(input);
                int rangeIdx = rangeBounds.size() / 2;
                rangeBounds.add(minInc);
                rangeBounds.add(maxExc);
                int checkPc = opcodes.size();
                emit(DensityOp.OP_RANGE_CHECK, rangeIdx, -1);
                emitNode(whenInRange);
                int jumpPc = opcodes.size();
                emit(DensityOp.OP_JUMP, 0, -1); // net stack delta of both branches = +1
                int falseTarget = opcodes.size();
                operands.set(checkPc, (falseTarget << 16) | (rangeIdx & 0xFFFF));
                emitNode(whenOutOfRange);
                int endTarget = opcodes.size();
                operands.set(jumpPc, endTarget);
                return;
            }
        }

        // Fallback for any custom/unsupported DensityFunctions
        pureGpuCompatible = false;
        if (loggedUnsupported.size() < 8 && loggedUnsupported.add(cls.getName())) {
            GpuPregenMod.LOGGER.info("DensityCompiler fallback node: {} ({})", simpleName, cls.getName());
        }
        int idx = fallbackNodes.size();
        fallbackNodes.add(node);
        emit(DensityOp.OP_FALLBACK_NODE, idx, +1);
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

    @SuppressWarnings("unchecked")
    private static <T> T readRecordField(Object recordInstance, Class<T> expectedType, int index) {
        try {
            RecordComponent[] comps = recordInstance.getClass().getRecordComponents();
            if (comps == null || index >= comps.length) {
                return null;
            }
            comps[index].getAccessor().setAccessible(true);
            Object val = comps[index].getAccessor().invoke(recordInstance);
            if (val == null) {
                return null;
            }
            if (expectedType == Double.class && val instanceof Number n) {
                return (T) Double.valueOf(n.doubleValue());
            }
            if (expectedType == Integer.class && val instanceof Number n) {
                return (T) Integer.valueOf(n.intValue());
            }
            if (expectedType.isInstance(val)) {
                return expectedType.cast(val);
            }
            return null;
        } catch (Throwable t) {
            return null;
        }
    }
}

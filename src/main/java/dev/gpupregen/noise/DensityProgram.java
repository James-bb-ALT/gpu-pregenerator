package dev.gpupregen.noise;

import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Compiled, linearised representation of a DensityFunction AST.
 * Evaluates pure math, Y gradients, clamps, 3D NormalNoise, and RangeChoice branches
 * with zero heap allocations, delegating any unsupported modded nodes via OP_FALLBACK_NODE.
 */
public final class DensityProgram {

    private final int[] opcodes;
    private final int[] operands;
    private final double[] constants;
    private final double[] clampBounds;
    private final int[] gradientYBounds;
    private final double[] gradientValues;
    private final double[] rangeBounds;
    private final int[] noiseEntries;
    private final double[] noiseScalars;
    private final byte[] permTables;
    private final double[] octaveParams;
    private final int[] splineNodes;
    private final float[] splineFloats;
    private final int[] splineChildren;
    private final DensityFunction[] fallbackNodes;
    private final int maxStackDepth;
    private final boolean pureGpuCompatible;

    public DensityProgram(
            int[] opcodes,
            int[] operands,
            double[] constants,
            double[] clampBounds,
            int[] gradientYBounds,
            double[] gradientValues,
            DensityFunction[] fallbackNodes,
            int maxStackDepth,
            boolean pureGpuCompatible
    ) {
        this(opcodes, operands, constants, clampBounds, gradientYBounds, gradientValues,
                new double[0], new int[0], new double[0], new byte[0], new double[0],
                new int[0], new float[0], new int[0],
                fallbackNodes, maxStackDepth, pureGpuCompatible);
    }

    public DensityProgram(
            int[] opcodes,
            int[] operands,
            double[] constants,
            double[] clampBounds,
            int[] gradientYBounds,
            double[] gradientValues,
            double[] rangeBounds,
            int[] noiseEntries,
            double[] noiseScalars,
            byte[] permTables,
            double[] octaveParams,
            DensityFunction[] fallbackNodes,
            int maxStackDepth,
            boolean pureGpuCompatible
    ) {
        this(opcodes, operands, constants, clampBounds, gradientYBounds, gradientValues,
                rangeBounds, noiseEntries, noiseScalars, permTables, octaveParams,
                new int[0], new float[0], new int[0],
                fallbackNodes, maxStackDepth, pureGpuCompatible);
    }

    public DensityProgram(
            int[] opcodes,
            int[] operands,
            double[] constants,
            double[] clampBounds,
            int[] gradientYBounds,
            double[] gradientValues,
            double[] rangeBounds,
            int[] noiseEntries,
            double[] noiseScalars,
            byte[] permTables,
            double[] octaveParams,
            int[] splineNodes,
            float[] splineFloats,
            int[] splineChildren,
            DensityFunction[] fallbackNodes,
            int maxStackDepth,
            boolean pureGpuCompatible
    ) {
        this.opcodes = opcodes;
        this.operands = operands;
        this.constants = constants;
        this.clampBounds = clampBounds;
        this.gradientYBounds = gradientYBounds;
        this.gradientValues = gradientValues;
        this.rangeBounds = rangeBounds;
        this.noiseEntries = noiseEntries;
        this.noiseScalars = noiseScalars;
        this.permTables = permTables;
        this.octaveParams = octaveParams;
        this.splineNodes = splineNodes;
        this.splineFloats = splineFloats;
        this.splineChildren = splineChildren;
        this.fallbackNodes = fallbackNodes;
        this.maxStackDepth = maxStackDepth;
        this.pureGpuCompatible = pureGpuCompatible;
    }

    public DensityProgram withUniqueCacheSalt(int extraUnusedConstants) {
        if (extraUnusedConstants <= 0) {
            return this;
        }
        double[] saltedConstants = new double[this.constants.length + extraUnusedConstants];
        System.arraycopy(this.constants, 0, saltedConstants, 0, this.constants.length);
        return new DensityProgram(
                this.opcodes,
                this.operands,
                saltedConstants,
                this.clampBounds,
                this.gradientYBounds,
                this.gradientValues,
                this.rangeBounds,
                this.noiseEntries,
                this.noiseScalars,
                this.permTables,
                this.octaveParams,
                this.splineNodes,
                this.splineFloats,
                this.splineChildren,
                this.fallbackNodes,
                this.maxStackDepth,
                this.pureGpuCompatible
        );
    }

    public int getInstructionCount() {
        return opcodes.length;
    }

    public int getMaxStackDepth() {
        return maxStackDepth;
    }

    public boolean isPureGpuCompatible() {
        return pureGpuCompatible;
    }

    public int[] getOpcodes() {
        return opcodes;
    }

    public int[] getOperands() {
        return operands;
    }

    public double[] getConstants() {
        return constants;
    }

    public double[] getClampBounds() {
        return clampBounds;
    }

    public int[] getGradientYBounds() {
        return gradientYBounds;
    }

    public double[] getGradientValues() {
        return gradientValues;
    }

    public double[] getRangeBounds() {
        return rangeBounds;
    }

    public int[] getNoiseEntries() {
        return noiseEntries;
    }

    public double[] getNoiseScalars() {
        return noiseScalars;
    }

    public byte[] getPermTables() {
        return permTables;
    }

    public double[] getOctaveParams() {
        return octaveParams;
    }

    public int[] getSplineNodes() {
        return splineNodes;
    }

    public float[] getSplineFloats() {
        return splineFloats;
    }

    public int[] getSplineChildren() {
        return splineChildren;
    }

    public double evaluate(int x, int y, int z, double[] stack) {
        return evaluateInternal(y, null, x, z, stack, null);
    }

    public double evaluate(DensityFunction.FunctionContext ctx, double[] stack) {
        return evaluateInternal(ctx.blockY(), ctx, ctx.blockX(), ctx.blockZ(), stack, null);
    }

    /**
     * Evaluates a point program produced by {@link ColumnHoistedProgram}, reusing the
     * per-column values previously computed by
     * {@link ColumnHoistedProgram#evaluateColumn(int, int, double[], double[])}.
     */
    public double evaluate(int x, int y, int z, double[] stack, double[] columnSlots) {
        return evaluateInternal(y, null, x, z, stack, columnSlots);
    }

    /**
     * Runs the interpreter and returns the final stack height, leaving the values in
     * {@code stack[0..height)}. Used by column programs, which push one value per slot.
     */
    public int evaluateIntoStack(int x, int y, int z, double[] stack) {
        return runInterpreter(y, null, x, z, stack, null);
    }

    private double evaluateInternal(int y, DensityFunction.FunctionContext ctx, int x, int z, double[] stack, double[] columnSlots) {
        runInterpreter(y, ctx, x, z, stack, columnSlots);
        return stack[0];
    }

    private int runInterpreter(int y, DensityFunction.FunctionContext ctx, int x, int z, double[] stack, double[] columnSlots) {
        int sp = 0;
        double[] vars = splineNodes.length > 0 ? new double[256] : null;
        for (int i = 0; i < opcodes.length; i++) {
            int op = opcodes[i];
            int arg = operands[i];
            switch (op) {
                case DensityOp.OP_PUSH_CONST -> stack[sp++] = constants[arg];
                case DensityOp.OP_PUSH_Y_GRADIENT -> {
                    int yBase = arg * 2;
                    int fromY = gradientYBounds[yBase];
                    int toY = gradientYBounds[yBase + 1];
                    double fromVal = gradientValues[yBase];
                    double toVal = gradientValues[yBase + 1];
                    double val;
                    if (y <= fromY) {
                        val = fromVal;
                    } else if (y >= toY) {
                        val = toVal;
                    } else {
                        double t = (double) (y - fromY) / (double) (toY - fromY);
                        val = fromVal + t * (toVal - fromVal);
                    }
                    stack[sp++] = val;
                }
                case DensityOp.OP_ADD -> {
                    double b = stack[--sp];
                    stack[sp - 1] += b;
                }
                case DensityOp.OP_MUL -> {
                    double b = stack[--sp];
                    stack[sp - 1] *= b;
                }
                case DensityOp.OP_MIN -> {
                    double b = stack[--sp];
                    stack[sp - 1] = Math.min(stack[sp - 1], b);
                }
                case DensityOp.OP_MAX -> {
                    double b = stack[--sp];
                    stack[sp - 1] = Math.max(stack[sp - 1], b);
                }
                case DensityOp.OP_ABS -> stack[sp - 1] = Math.abs(stack[sp - 1]);
                case DensityOp.OP_SQUARE -> {
                    double v = stack[sp - 1];
                    stack[sp - 1] = v * v;
                }
                case DensityOp.OP_CUBE -> {
                    double v = stack[sp - 1];
                    stack[sp - 1] = v * v * v;
                }
                case DensityOp.OP_HALF_NEGATIVE -> {
                    double v = stack[sp - 1];
                    stack[sp - 1] = v > 0.0 ? v : v * 0.5;
                }
                case DensityOp.OP_QUARTER_NEGATIVE -> {
                    double v = stack[sp - 1];
                    stack[sp - 1] = v > 0.0 ? v : v * 0.25;
                }
                case DensityOp.OP_SQUEEZE -> {
                    double v = Math.max(-1.0, Math.min(1.0, stack[sp - 1]));
                    stack[sp - 1] = v / 2.0 - (v * v * v) / 24.0;
                }
                case DensityOp.OP_CLAMP -> {
                    int bBase = arg * 2;
                    stack[sp - 1] = Math.max(clampBounds[bBase], Math.min(clampBounds[bBase + 1], stack[sp - 1]));
                }
                case DensityOp.OP_BLEND_ALPHA -> stack[sp++] = 1.0;
                case DensityOp.OP_BLEND_OFFSET -> stack[sp++] = 0.0;
                case DensityOp.OP_NOISE_3D -> stack[sp++] = evaluateNormalNoise(arg, x, y, z, 0.0, 0.0, 0.0);
                case DensityOp.OP_SHIFT_A -> stack[sp++] = evaluateNormalNoise(arg, x, 0, z, 0.0, 0.0, 0.0) * 4.0;
                case DensityOp.OP_SHIFT_B -> stack[sp++] = evaluateNormalNoise(arg, z, x, 0, 0.0, 0.0, 0.0) * 4.0;
                case DensityOp.OP_SHIFT -> stack[sp++] = evaluateNormalNoise(arg, x, y, z, 0.0, 0.0, 0.0) * 4.0;
                case DensityOp.OP_SHIFTED_NOISE -> {
                    double sz = stack[--sp];
                    double sy = stack[--sp];
                    double sx = stack[--sp];
                    stack[sp++] = evaluateNormalNoise(arg, x, y, z, sx, sy, sz);
                }
                case DensityOp.OP_WEIRD_SCALED_T1 -> {
                    double v = stack[--sp];
                    double r = v < -0.5 ? 0.75 : (v < 0.0 ? 1.0 : (v < 0.5 ? 1.5 : 2.0));
                    double invR = 1.0 / r;
                    stack[sp++] = r * Math.abs(evaluateNormalNoiseScaled(arg, x * invR, y * invR, z * invR));
                }
                case DensityOp.OP_WEIRD_SCALED_T2 -> {
                    double v = stack[--sp];
                    double r = v < -0.75 ? 0.5 : (v < -0.5 ? 0.75 : (v < 0.5 ? 1.0 : (v < 0.75 ? 2.0 : 3.0)));
                    double invR = 1.0 / r;
                    stack[sp++] = r * Math.abs(evaluateNormalNoiseScaled(arg, x * invR, y * invR, z * invR));
                }
                case DensityOp.OP_STORE_VAR -> vars[arg] = stack[--sp];
                case DensityOp.OP_SPLINE_EVAL -> stack[sp++] = evaluateSpline(arg, vars);
                case DensityOp.OP_RECIPROCAL -> stack[sp - 1] = 1.0 / stack[sp - 1];
                case DensityOp.OP_BLENDED_NOISE -> stack[sp++] = evaluateBlendedNoise(arg, x, y, z);
                case DensityOp.OP_END_ISLANDS -> stack[sp++] = evaluateEndIslands(arg, x, z);
                case DensityOp.OP_LOAD_COLUMN_SLOT -> {
                    if (columnSlots == null) {
                        throw new IllegalStateException(
                                "OP_LOAD_COLUMN_SLOT requires column slots (evaluate via ColumnHoistedProgram)");
                    }
                    stack[sp++] = columnSlots[arg];
                }
                case DensityOp.OP_RANGE_CHECK -> {
                    // arg encodes: lower 16 bits = rangeIdx, upper 16 bits = jumpTargetOnFalse
                    int rangeIdx = arg & 0xFFFF;
                    int jumpTarget = (arg >>> 16) & 0xFFFF;
                    double v = stack[--sp];
                    double minInc = rangeBounds[rangeIdx * 2];
                    double maxExc = rangeBounds[rangeIdx * 2 + 1];
                    if (!(v >= minInc && v < maxExc)) {
                        i = jumpTarget - 1;
                    }
                }
                case DensityOp.OP_JUMP -> i = arg - 1;
                case DensityOp.OP_FALLBACK_NODE -> {
                    DensityFunction.FunctionContext resolved =
                            ctx != null ? ctx : new DensityFunction.SinglePointContext(x, y, z);
                    stack[sp++] = fallbackNodes[arg].compute(resolved);
                }
                default -> throw new IllegalStateException("Unknown DensityOp: " + op);
            }
        }
        return sp;
    }

    private float evaluateSpline(int ref, double[] vars) {
        if (ref < 0) {
            return splineFloats[-(ref + 1)];
        }
        int base = ref * 4;
        int varIdx = splineNodes[base];
        int count = splineNodes[base + 1];
        int floatOffset = splineNodes[base + 2];
        int childOffset = splineNodes[base + 3];

        float c = (float) vars[varIdx];
        int i = -1;
        for (int k = 0; k < count; k++) {
            if (c < splineFloats[floatOffset + k]) {
                break;
            }
            i = k;
        }
        if (i < 0) {
            float val = evaluateSpline(splineChildren[childOffset], vars);
            float deriv = splineFloats[floatOffset + count];
            return deriv == 0.0f ? val : val + deriv * (c - splineFloats[floatOffset]);
        }
        if (i == count - 1) {
            float val = evaluateSpline(splineChildren[childOffset + i], vars);
            float deriv = splineFloats[floatOffset + count + i];
            return deriv == 0.0f ? val : val + deriv * (c - splineFloats[floatOffset + i]);
        }
        float loc0 = splineFloats[floatOffset + i];
        float loc1 = splineFloats[floatOffset + i + 1];
        float dt = loc1 - loc0;
        float t = (c - loc0) / dt;
        float v0 = evaluateSpline(splineChildren[childOffset + i], vars);
        float v1 = evaluateSpline(splineChildren[childOffset + i + 1], vars);
        float d0 = splineFloats[floatOffset + count + i];
        float d1 = splineFloats[floatOffset + count + i + 1];
        float a = d0 * dt - (v1 - v0);
        float b = -d1 * dt + (v1 - v0);
        return (1.0f - t) * v0 + t * v1 + t * (1.0f - t) * ((1.0f - t) * a + t * b);
    }

    private double evaluateEndIslands(int permSlot, int x, int z) {
        int qx = x >> 3;
        int qz = z >> 3;
        int cx = qx / 2;
        int cz = qz / 2;
        int rx = qx % 2;
        int rz = qz % 2;
        int permOffset = permSlot * 256;
        float f = 100.0f - (float) Math.sqrt((float) qx * (float) qx + (float) qz * (float) qz) * 8.0f;
        f = Math.max(-100.0f, Math.min(80.0f, f));
        for (int dx = -12; dx <= 12; dx++) {
            for (int dz = -12; dz <= 12; dz++) {
                long ix = cx + dx;
                long iz = cz + dz;
                if (ix * ix + iz * iz > 4096L && simplex2D(permOffset, (double) ix, (double) iz) < -0.9) {
                    float g = (Math.abs((float) ix) * 3439.0f + Math.abs((float) iz) * 147.0f) % 13.0f + 9.0f;
                    float ox = (float) (rx - dx * 2);
                    float oz = (float) (rz - dz * 2);
                    float h = 100.0f - (float) Math.sqrt(ox * ox + oz * oz) * g;
                    h = Math.max(-100.0f, Math.min(80.0f, h));
                    f = Math.max(f, h);
                }
            }
        }
        return ((double) f - 8.0) / 128.0;
    }

    private double simplex2D(int permOffset, double x, double y) {
        double f2 = 0.5 * (Math.sqrt(3.0) - 1.0);
        double g2 = (3.0 - Math.sqrt(3.0)) / 6.0;
        double s = (x + y) * f2;
        int i = (int) Math.floor(x + s);
        int j = (int) Math.floor(y + s);
        double t = (double) (i + j) * g2;
        double x0 = x - ((double) i - t);
        double y0 = y - ((double) j - t);
        int i1 = x0 > y0 ? 1 : 0;
        int j1 = 1 - i1;
        double x1 = x0 - (double) i1 + g2;
        double y1 = y0 - (double) j1 + g2;
        double x2 = x0 - 1.0 + 2.0 * g2;
        double y2 = y0 - 1.0 + 2.0 * g2;
        int ii = i & 0xFF;
        int jj = j & 0xFF;
        int gi0 = p(permOffset, ii + p(permOffset, jj)) % 12;
        int gi1 = p(permOffset, ii + i1 + p(permOffset, jj + j1)) % 12;
        int gi2 = p(permOffset, ii + 1 + p(permOffset, jj + 1)) % 12;
        double n0 = simplexCorner(gi0, x0, y0);
        double n1 = simplexCorner(gi1, x1, y1);
        double n2 = simplexCorner(gi2, x2, y2);
        return 70.0 * (n0 + n1 + n2);
    }

    private static double simplexCorner(int gi, double x, double y) {
        double t = 0.5 - x * x - y * y;
        if (t < 0.0) {
            return 0.0;
        }
        t *= t;
        double dot = switch (gi) {
            case 0, 4 -> x + y;
            case 1, 5 -> -x + y;
            case 2, 6 -> x - y;
            case 3, 7 -> -x - y;
            case 8 -> x;
            case 9 -> -x;
            case 10 -> y;
            default -> -y;
        };
        return t * t * dot;
    }

    private double evaluateBlendedNoise(int slotIdx, int x, int y, int z) {
        int eBase = slotIdx * 4;
        int octaveStart = noiseEntries[eBase];
        int scalarIdx = noiseEntries[eBase + 2];

        double xzMult = noiseScalars[scalarIdx];
        double yMult = noiseScalars[scalarIdx + 1];
        double xzFactor = noiseScalars[scalarIdx + 2];
        double yFactor = noiseScalars[scalarIdx + 3];
        double smearScaleMult = noiseScalars[scalarIdx + 4];

        double d0 = x * xzMult;
        double d1 = y * yMult;
        double d2 = z * xzMult;
        double d3 = d0 / xzFactor;
        double d4 = d1 / yFactor;
        double d5 = d2 / xzFactor;
        double d6 = yMult * smearScaleMult;
        double d7 = d6 / yFactor;

        double mainVal = 0.0;
        double scaleFactor = 1.0;
        for (int i = 0; i < 8; i++) {
            int oct = octaveStart + i;
            int pBase = oct * 5;
            if (octaveParams[pBase + 3] != 0.0) {
                mainVal += sampleImprovedNoiseSmeared(oct * 256,
                        wrap(d3 * scaleFactor) + octaveParams[pBase],
                        wrap(d4 * scaleFactor) + octaveParams[pBase + 1],
                        wrap(d5 * scaleFactor) + octaveParams[pBase + 2],
                        d7 * scaleFactor,
                        d4 * scaleFactor) / scaleFactor;
            }
            scaleFactor /= 2.0;
        }

        double blend = (mainVal / 10.0 + 1.0) / 2.0;
        double minVal = 0.0;
        double maxVal = 0.0;
        scaleFactor = 1.0;
        for (int i = 0; i < 16; i++) {
            if (blend < 1.0) {
                int oct = octaveStart + 8 + i;
                int pBase = oct * 5;
                if (octaveParams[pBase + 3] != 0.0) {
                    minVal += sampleImprovedNoiseSmeared(oct * 256,
                            wrap(d0 * scaleFactor) + octaveParams[pBase],
                            wrap(d1 * scaleFactor) + octaveParams[pBase + 1],
                            wrap(d2 * scaleFactor) + octaveParams[pBase + 2],
                            d6 * scaleFactor,
                            d1 * scaleFactor) / scaleFactor;
                }
            }
            if (blend > 0.0) {
                int oct = octaveStart + 24 + i;
                int pBase = oct * 5;
                if (octaveParams[pBase + 3] != 0.0) {
                    maxVal += sampleImprovedNoiseSmeared(oct * 256,
                            wrap(d0 * scaleFactor) + octaveParams[pBase],
                            wrap(d1 * scaleFactor) + octaveParams[pBase + 1],
                            wrap(d2 * scaleFactor) + octaveParams[pBase + 2],
                            d6 * scaleFactor,
                            d1 * scaleFactor) / scaleFactor;
                }
            }
            scaleFactor /= 2.0;
        }

        double a = minVal / 512.0;
        double b = maxVal / 512.0;
        if (blend <= 0.0) {
            return a / 128.0;
        }
        if (blend >= 1.0) {
            return b / 128.0;
        }
        return (a + blend * (b - a)) / 128.0;
    }

    private double sampleImprovedNoiseSmeared(int permOffset, double x, double y, double z, double yScale, double yMax) {
        int ix = (int) Math.floor(x);
        int iy = (int) Math.floor(y);
        int iz = (int) Math.floor(z);
        double fx = x - ix;
        double fy = y - iy;
        double fz = z - iz;

        double yShift = 0.0;
        if (yScale != 0.0) {
            double clampedY = yMax >= 0.0 && yMax < fy ? yMax : fy;
            yShift = Math.floor(clampedY / yScale + 1.0e-7) * yScale;
        }

        double u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
        double v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
        double w = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);

        double fySmeared = fy - yShift;

        int a = p(permOffset, ix) + iy;
        int aa = p(permOffset, a) + iz;
        int ab = p(permOffset, a + 1) + iz;
        int b = p(permOffset, ix + 1) + iy;
        int ba = p(permOffset, b) + iz;
        int bb = p(permOffset, b + 1) + iz;

        double g000 = gradDot(p(permOffset, aa), fx, fySmeared, fz);
        double g100 = gradDot(p(permOffset, ba), fx - 1.0, fySmeared, fz);
        double g010 = gradDot(p(permOffset, ab), fx, fySmeared - 1.0, fz);
        double g110 = gradDot(p(permOffset, bb), fx - 1.0, fySmeared - 1.0, fz);
        double g001 = gradDot(p(permOffset, aa + 1), fx, fySmeared, fz - 1.0);
        double g101 = gradDot(p(permOffset, ba + 1), fx - 1.0, fySmeared, fz - 1.0);
        double g011 = gradDot(p(permOffset, ab + 1), fx, fySmeared - 1.0, fz - 1.0);
        double g111 = gradDot(p(permOffset, bb + 1), fx - 1.0, fySmeared - 1.0, fz - 1.0);

        double x00 = g000 + u * (g100 - g000);
        double x10 = g010 + u * (g110 - g010);
        double x01 = g001 + u * (g101 - g001);
        double x11 = g011 + u * (g111 - g011);

        double y0 = x00 + v * (x10 - x00);
        double y1 = x01 + v * (x11 - x01);
        return y0 + w * (y1 - y0);
    }

    private double evaluateNormalNoise(int slotIdx, int x, int y, int z, double shiftX, double shiftY, double shiftZ) {
        int eBase = slotIdx * 4;
        int octaveStart = noiseEntries[eBase];
        int octaveCount = noiseEntries[eBase + 1];
        int scalarIdx = noiseEntries[eBase + 2];

        double valueFactor = noiseScalars[scalarIdx];
        double xzScale = noiseScalars[scalarIdx + 1];
        double yScale = noiseScalars[scalarIdx + 2];

        double sx = x * xzScale + shiftX;
        double sy = y * yScale + shiftY;
        double sz = z * xzScale + shiftZ;

        return evaluateNormalNoiseRaw(octaveStart, octaveCount, valueFactor, sx, sy, sz);
    }

    private double evaluateNormalNoiseScaled(int slotIdx, double sx, double sy, double sz) {
        int eBase = slotIdx * 4;
        int octaveStart = noiseEntries[eBase];
        int octaveCount = noiseEntries[eBase + 1];
        int scalarIdx = noiseEntries[eBase + 2];
        double valueFactor = noiseScalars[scalarIdx];
        return evaluateNormalNoiseRaw(octaveStart, octaveCount, valueFactor, sx, sy, sz);
    }

    private double evaluateNormalNoiseRaw(int octaveStart, int octaveCount, double valueFactor, double sx, double sy, double sz) {

        double sum = 0.0;
        for (int o = 0; o < octaveCount; o++) {
            int oct = octaveStart + o;
            int pBase = oct * 5;
            double xo = octaveParams[pBase];
            double yo = octaveParams[pBase + 1];
            double zo = octaveParams[pBase + 2];
            double freq = octaveParams[pBase + 3];
            double amp = octaveParams[pBase + 4];
            sum += amp * sampleImprovedNoise(oct * 256,
                    wrap(sx * freq) + xo,
                    wrap(sy * freq) + yo,
                    wrap(sz * freq) + zo);
        }
        return sum * valueFactor;
    }

    private static double wrap(double value) {
        return value - Math.floor(value / 3.3554432E7 + 0.5) * 3.3554432E7;
    }

    private double sampleImprovedNoise(int permOffset, double x, double y, double z) {
        int ix = (int) Math.floor(x);
        int iy = (int) Math.floor(y);
        int iz = (int) Math.floor(z);
        double fx = x - ix;
        double fy = y - iy;
        double fz = z - iz;

        double u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
        double v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
        double w = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);

        int a = p(permOffset, ix) + iy;
        int aa = p(permOffset, a) + iz;
        int ab = p(permOffset, a + 1) + iz;
        int b = p(permOffset, ix + 1) + iy;
        int ba = p(permOffset, b) + iz;
        int bb = p(permOffset, b + 1) + iz;

        double g000 = gradDot(p(permOffset, aa), fx, fy, fz);
        double g100 = gradDot(p(permOffset, ba), fx - 1.0, fy, fz);
        double g010 = gradDot(p(permOffset, ab), fx, fy - 1.0, fz);
        double g110 = gradDot(p(permOffset, bb), fx - 1.0, fy - 1.0, fz);
        double g001 = gradDot(p(permOffset, aa + 1), fx, fy, fz - 1.0);
        double g101 = gradDot(p(permOffset, ba + 1), fx - 1.0, fy, fz - 1.0);
        double g011 = gradDot(p(permOffset, ab + 1), fx, fy - 1.0, fz - 1.0);
        double g111 = gradDot(p(permOffset, bb + 1), fx - 1.0, fy - 1.0, fz - 1.0);

        double x00 = g000 + u * (g100 - g000);
        double x10 = g010 + u * (g110 - g010);
        double x01 = g001 + u * (g101 - g001);
        double x11 = g011 + u * (g111 - g011);

        double y0 = x00 + v * (x10 - x00);
        double y1 = x01 + v * (x11 - x01);
        return y0 + w * (y1 - y0);
    }

    private int p(int permOffset, int idx) {
        return permTables[permOffset + (idx & 0xFF)] & 0xFF;
    }

    private static double gradDot(int hash, double x, double y, double z) {
        return switch (hash & 15) {
            case 0, 12 -> x + y;
            case 1, 14 -> -x + y;
            case 2 -> x - y;
            case 3 -> -x - y;
            case 4 -> x + z;
            case 5 -> -x + z;
            case 6 -> x - z;
            case 7 -> -x - z;
            case 8 -> y + z;
            case 9, 13 -> -y + z;
            case 10 -> y - z;
            default -> -y - z;
        };
    }

    public void saveBinary(java.nio.file.Path path) throws java.io.IOException {
        try (var out = new java.io.DataOutputStream(new java.io.BufferedOutputStream(java.nio.file.Files.newOutputStream(path)))) {
            out.writeInt(maxStackDepth);
            out.writeBoolean(pureGpuCompatible);
            writeIntArray(out, opcodes);
            writeIntArray(out, operands);
            writeDoubleArray(out, constants);
            writeDoubleArray(out, clampBounds);
            writeIntArray(out, gradientYBounds);
            writeDoubleArray(out, gradientValues);
            writeDoubleArray(out, rangeBounds);
            writeIntArray(out, noiseEntries);
            writeDoubleArray(out, noiseScalars);
            out.writeInt(permTables.length);
            out.write(permTables);
            writeDoubleArray(out, octaveParams);
            writeIntArray(out, splineNodes);
            writeFloatArray(out, splineFloats);
            writeIntArray(out, splineChildren);
        }
    }

    public static DensityProgram loadBinary(java.nio.file.Path path) throws java.io.IOException {
        try (var in = new java.io.DataInputStream(new java.io.BufferedInputStream(java.nio.file.Files.newInputStream(path)))) {
            int maxStack = in.readInt();
            boolean pureGpu = in.readBoolean();
            int[] ops = readIntArray(in);
            int[] args = readIntArray(in);
            double[] consts = readDoubleArray(in);
            double[] clamps = readDoubleArray(in);
            int[] gradY = readIntArray(in);
            double[] gradV = readDoubleArray(in);
            double[] ranges = readDoubleArray(in);
            int[] nEntries = readIntArray(in);
            double[] nScalars = readDoubleArray(in);
            byte[] perms = new byte[in.readInt()];
            in.readFully(perms);
            double[] octs = readDoubleArray(in);
            int[] sNodes = readIntArray(in);
            float[] sFloats = readFloatArray(in);
            int[] sChildren = readIntArray(in);
            return new DensityProgram(
                    ops, args, consts, clamps, gradY, gradV, ranges,
                    nEntries, nScalars, perms, octs, sNodes, sFloats, sChildren,
                    new DensityFunction[0], maxStack, pureGpu
            );
        }
    }

    private static void writeIntArray(java.io.DataOutputStream out, int[] a) throws java.io.IOException {
        out.writeInt(a.length);
        for (int v : a) out.writeInt(v);
    }

    private static int[] readIntArray(java.io.DataInputStream in) throws java.io.IOException {
        int[] a = new int[in.readInt()];
        for (int i = 0; i < a.length; i++) a[i] = in.readInt();
        return a;
    }

    private static void writeDoubleArray(java.io.DataOutputStream out, double[] a) throws java.io.IOException {
        out.writeInt(a.length);
        for (double v : a) out.writeDouble(v);
    }

    private static double[] readDoubleArray(java.io.DataInputStream in) throws java.io.IOException {
        double[] a = new double[in.readInt()];
        for (int i = 0; i < a.length; i++) a[i] = in.readDouble();
        return a;
    }

    private static void writeFloatArray(java.io.DataOutputStream out, float[] a) throws java.io.IOException {
        out.writeInt(a.length);
        for (float v : a) out.writeFloat(v);
    }

    private static float[] readFloatArray(java.io.DataInputStream in) throws java.io.IOException {
        float[] a = new float[in.readInt()];
        for (int i = 0; i < a.length; i++) a[i] = in.readFloat();
        return a;
    }
}

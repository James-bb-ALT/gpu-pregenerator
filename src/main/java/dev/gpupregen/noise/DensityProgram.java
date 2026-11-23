package dev.gpupregen.noise;

import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Compiled, linearised representation of a DensityFunction AST.
 * Eliminates virtual pointer chasing for pure math/gradient subtrees and delegates
 * any stateful/modded nodes cleanly via {@link DensityOp#OP_FALLBACK_NODE}.
 */
public final class DensityProgram {

    private final int[] opcodes;
    private final int[] operands;
    private final double[] constants;
    private final double[] clampBounds;
    private final int[] gradientYBounds;
    private final double[] gradientValues;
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
        this.opcodes = opcodes;
        this.operands = operands;
        this.constants = constants;
        this.clampBounds = clampBounds;
        this.gradientYBounds = gradientYBounds;
        this.gradientValues = gradientValues;
        this.fallbackNodes = fallbackNodes;
        this.maxStackDepth = maxStackDepth;
        this.pureGpuCompatible = pureGpuCompatible;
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

    /**
     * Zero-allocation evaluation at (x, y, z) for pure math/gradient programs.
     */
    public double evaluate(int x, int y, int z, double[] stack) {
        return evaluateInternal(y, null, x, z, stack);
    }

    /**
     * Evaluates the compiled program at (x, y, z) using a caller-supplied primitive stack
     * to avoid any heap allocations in tight loops.
     */
    public double evaluate(DensityFunction.FunctionContext ctx, double[] stack) {
        return evaluateInternal(ctx.blockY(), ctx, ctx.blockX(), ctx.blockZ(), stack);
    }

    private double evaluateInternal(int y, DensityFunction.FunctionContext ctx, int x, int z, double[] stack) {
        int sp = 0;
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
                    double minV = clampBounds[bBase];
                    double maxV = clampBounds[bBase + 1];
                    stack[sp - 1] = Math.max(minV, Math.min(maxV, stack[sp - 1]));
                }
                case DensityOp.OP_BLEND_ALPHA -> stack[sp++] = 1.0;
                case DensityOp.OP_BLEND_OFFSET -> stack[sp++] = 0.0;
                case DensityOp.OP_FALLBACK_NODE -> {
                    DensityFunction.FunctionContext resolved =
                            ctx != null ? ctx : new DensityFunction.SinglePointContext(x, y, z);
                    stack[sp++] = fallbackNodes[arg].compute(resolved);
                }
                default -> throw new IllegalStateException("Unknown DensityOp: " + op);
            }
        }
        return stack[0];
    }
}

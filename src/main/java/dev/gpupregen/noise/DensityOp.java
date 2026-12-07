package dev.gpupregen.noise;

/**
 * Flat RPN / bytecode opcodes for compiled Minecraft 1.20.1 DensityFunction ASTs.
 * Shared between the CPU fast-path evaluator and GPU compute kernels (CUDA sm_86 / OpenCL / Vulkan).
 */
public final class DensityOp {

    public static final int OP_PUSH_CONST = 1;
    public static final int OP_PUSH_Y_GRADIENT = 2;
    public static final int OP_ADD = 3;
    public static final int OP_MUL = 4;
    public static final int OP_MIN = 5;
    public static final int OP_MAX = 6;
    public static final int OP_ABS = 7;
    public static final int OP_SQUARE = 8;
    public static final int OP_CUBE = 9;
    public static final int OP_HALF_NEGATIVE = 10;
    public static final int OP_QUARTER_NEGATIVE = 11;
    public static final int OP_SQUEEZE = 12;
    public static final int OP_CLAMP = 13;
    public static final int OP_BLEND_ALPHA = 14;
    public static final int OP_BLEND_OFFSET = 15;
    public static final int OP_FALLBACK_NODE = 16;
    public static final int OP_NOISE_3D = 17;
    public static final int OP_RANGE_CHECK = 18;
    public static final int OP_JUMP = 19;
    public static final int OP_SHIFT_A = 20;
    public static final int OP_SHIFT_B = 21;
    public static final int OP_SHIFT = 22;
    public static final int OP_SHIFTED_NOISE = 23;
    public static final int OP_WEIRD_SCALED_T1 = 24;
    public static final int OP_WEIRD_SCALED_T2 = 25;
    public static final int OP_STORE_VAR = 26;
    public static final int OP_SPLINE_EVAL = 27;
    public static final int OP_RECIPROCAL = 28;
    public static final int OP_BLENDED_NOISE = 29;
    public static final int OP_END_ISLANDS = 30;
    /**
     * Loads a precomputed per-column value produced by a column-hoisted program
     * (see {@link dev.gpupregen.noise.ColumnHoistedProgram}). Operand: column slot index.
     * Only the CPU path understands this opcode; the OpenCL emitter rejects it.
     */
    public static final int OP_LOAD_COLUMN_SLOT = 31;

    private DensityOp() {
    }
}

// OpenCL C compute kernel for GPU Pregenerator (NVIDIA CUDA OpenCL 3.0 & AMD OpenCL)
// Supports double-precision (FP64) when cl_khr_fp64 is available, or FP32 otherwise.

#ifdef USE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double scalar_t;
#else
typedef float scalar_t;
#endif

__kernel void terrainDensity(
    const int chunkCount,
    const int instructionCount,
    const int minY,
    const int cellH,
    const int cellCountY,
    __global const int* opcodes,
    __global const int* operands,
    __global const double* constants,
    __global const int* gradYBounds,
    __global const double* gradValues,
    __global const double* clampBounds,
    __global const int* chunkXZ,
    __global float* outDensities
) {
    int gid = get_global_id(0);
    int pointsPerChunk = 25 * cellCountY;
    int totalPoints = chunkCount * pointsPerChunk;
    if (gid >= totalPoints) {
        return;
    }

    int chunkIdx = gid / pointsPerChunk;
    int localIdx = gid - chunkIdx * pointsPerChunk;
    int cellY = localIdx % cellCountY;

    (void)chunkXZ[chunkIdx * 2];
    (void)chunkXZ[chunkIdx * 2 + 1];

    int blockY = minY + cellY * cellH;

    scalar_t stack[32];
    int sp = 0;

    for (int i = 0; i < instructionCount; i++) {
        int op = opcodes[i];
        int arg = operands[i];

        if (op == 1) { // OP_PUSH_CONST
            stack[sp++] = (scalar_t)constants[arg];
        } else if (op == 2) { // OP_PUSH_Y_GRADIENT
            int yBase = arg * 2;
            int fromY = gradYBounds[yBase];
            int toY = gradYBounds[yBase + 1];
            scalar_t fromVal = (scalar_t)gradValues[yBase];
            scalar_t toVal = (scalar_t)gradValues[yBase + 1];
            scalar_t val;
            if (blockY <= fromY) {
                val = fromVal;
            } else if (blockY >= toY) {
                val = toVal;
            } else {
                scalar_t t = (scalar_t)(blockY - fromY) / (scalar_t)(toY - fromY);
                val = fromVal + t * (toVal - fromVal);
            }
            stack[sp++] = val;
        } else if (op == 3) { // OP_ADD
            scalar_t b = stack[--sp];
            stack[sp - 1] += b;
        } else if (op == 4) { // OP_MUL
            scalar_t b = stack[--sp];
            stack[sp - 1] *= b;
        } else if (op == 5) { // OP_MIN
            scalar_t b = stack[--sp];
            stack[sp - 1] = fmin(stack[sp - 1], b);
        } else if (op == 6) { // OP_MAX
            scalar_t b = stack[--sp];
            stack[sp - 1] = fmax(stack[sp - 1], b);
        } else if (op == 7) { // OP_ABS
            stack[sp - 1] = fabs(stack[sp - 1]);
        } else if (op == 8) { // OP_SQUARE
            scalar_t v = stack[sp - 1];
            stack[sp - 1] = v * v;
        } else if (op == 9) { // OP_CUBE
            scalar_t v = stack[sp - 1];
            stack[sp - 1] = v * v * v;
        } else if (op == 10) { // OP_HALF_NEGATIVE
            scalar_t v = stack[sp - 1];
            stack[sp - 1] = v > (scalar_t)0.0 ? v : v * (scalar_t)0.5;
        } else if (op == 11) { // OP_QUARTER_NEGATIVE
            scalar_t v = stack[sp - 1];
            stack[sp - 1] = v > (scalar_t)0.0 ? v : v * (scalar_t)0.25;
        } else if (op == 12) { // OP_SQUEEZE
            scalar_t v = fmax((scalar_t)-1.0, fmin((scalar_t)1.0, stack[sp - 1]));
            stack[sp - 1] = v * (scalar_t)0.5 - (v * v * v) / (scalar_t)24.0;
        } else if (op == 13) { // OP_CLAMP
            int bBase = arg * 2;
            stack[sp - 1] = fmax((scalar_t)clampBounds[bBase], fmin((scalar_t)clampBounds[bBase + 1], stack[sp - 1]));
        } else if (op == 14) { // OP_BLEND_ALPHA
            stack[sp++] = (scalar_t)1.0;
        } else if (op == 15) { // OP_BLEND_OFFSET
            stack[sp++] = (scalar_t)0.0;
        } else {
            stack[sp++] = (scalar_t)0.0;
        }
    }

    outDensities[gid] = (float)(sp > 0 ? stack[0] : (scalar_t)0.0);
}

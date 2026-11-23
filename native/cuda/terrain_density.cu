#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" {

// Opcodes matching dev.gpupregen.noise.DensityOp
enum DensityOp {
    OP_PUSH_CONST = 1,
    OP_PUSH_Y_GRADIENT = 2,
    OP_ADD = 3,
    OP_MUL = 4,
    OP_MIN = 5,
    OP_MAX = 6,
    OP_ABS = 7,
    OP_SQUARE = 8,
    OP_CUBE = 9,
    OP_HALF_NEGATIVE = 10,
    OP_QUARTER_NEGATIVE = 11,
    OP_SQUEEZE = 12,
    OP_CLAMP = 13,
    OP_BLEND_ALPHA = 14,
    OP_BLEND_OFFSET = 15
};

__device__ __forceinline__ double evalProgramDevice(
    int blockY,
    int instructionCount,
    const int* __restrict__ opcodes,
    const int* __restrict__ operands,
    const double* __restrict__ constants,
    const int* __restrict__ gradYBounds,
    const double* __restrict__ gradValues,
    const double* __restrict__ clampBounds
) {
    double stack[32];
    int sp = 0;

    for (int i = 0; i < instructionCount; ++i) {
        int op = opcodes[i];
        int arg = operands[i];

        switch (op) {
            case OP_PUSH_CONST:
                stack[sp++] = constants[arg];
                break;
            case OP_PUSH_Y_GRADIENT: {
                int yBase = arg * 2;
                int fromY = gradYBounds[yBase];
                int toY = gradYBounds[yBase + 1];
                double fromVal = gradValues[yBase];
                double toVal = gradValues[yBase + 1];
                double val;
                if (blockY <= fromY) {
                    val = fromVal;
                } else if (blockY >= toY) {
                    val = toVal;
                } else {
                    double t = static_cast<double>(blockY - fromY) / static_cast<double>(toY - fromY);
                    val = fromVal + t * (toVal - fromVal);
                }
                stack[sp++] = val;
                break;
            }
            case OP_ADD: {
                double b = stack[--sp];
                stack[sp - 1] += b;
                break;
            }
            case OP_MUL: {
                double b = stack[--sp];
                stack[sp - 1] *= b;
                break;
            }
            case OP_MIN: {
                double b = stack[--sp];
                stack[sp - 1] = fmin(stack[sp - 1], b);
                break;
            }
            case OP_MAX: {
                double b = stack[--sp];
                stack[sp - 1] = fmax(stack[sp - 1], b);
                break;
            }
            case OP_ABS:
                stack[sp - 1] = fabs(stack[sp - 1]);
                break;
            case OP_SQUARE: {
                double v = stack[sp - 1];
                stack[sp - 1] = v * v;
                break;
            }
            case OP_CUBE: {
                double v = stack[sp - 1];
                stack[sp - 1] = v * v * v;
                break;
            }
            case OP_HALF_NEGATIVE: {
                double v = stack[sp - 1];
                stack[sp - 1] = v > 0.0 ? v : v * 0.5;
                break;
            }
            case OP_QUARTER_NEGATIVE: {
                double v = stack[sp - 1];
                stack[sp - 1] = v > 0.0 ? v : v * 0.25;
                break;
            }
            case OP_SQUEEZE: {
                double v = fmax(-1.0, fmin(1.0, stack[sp - 1]));
                stack[sp - 1] = v * 0.5 - (v * v * v) / 24.0;
                break;
            }
            case OP_CLAMP: {
                int bBase = arg * 2;
                stack[sp - 1] = fmax(clampBounds[bBase], fmin(clampBounds[bBase + 1], stack[sp - 1]));
                break;
            }
            case OP_BLEND_ALPHA:
                stack[sp++] = 1.0;
                break;
            case OP_BLEND_OFFSET:
                stack[sp++] = 0.0;
                break;
            default:
                stack[sp++] = 0.0;
                break;
        }
    }
    return sp > 0 ? stack[0] : 0.0;
}

__global__ void terrainDensityKernel(
    int chunkCount,
    int instructionCount,
    int minY,
    int cellH,
    int cellCountY,
    const int* __restrict__ opcodes,
    const int* __restrict__ operands,
    const double* __restrict__ constants,
    const int* __restrict__ gradYBounds,
    const double* __restrict__ gradValues,
    const double* __restrict__ clampBounds,
    const int* __restrict__ chunkXZ,
    float* __restrict__ outDensities
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pointsPerChunk = 25u * static_cast<uint32_t>(cellCountY);
    uint32_t totalPoints = static_cast<uint32_t>(chunkCount) * pointsPerChunk;
    if (gid >= totalPoints) {
        return;
    }

    uint32_t chunkIdx = gid / pointsPerChunk;
    uint32_t localIdx = gid - chunkIdx * pointsPerChunk;
    uint32_t cellY = localIdx % static_cast<uint32_t>(cellCountY);

    (void)chunkXZ[chunkIdx * 2u];
    (void)chunkXZ[chunkIdx * 2u + 1u];

    int blockY = minY + static_cast<int>(cellY) * cellH;
    double density = evalProgramDevice(
        blockY, instructionCount,
        opcodes, operands, constants,
        gradYBounds, gradValues, clampBounds
    );
    outDensities[gid] = static_cast<float>(density);
}

int launchTerrainDensityKernel(
    cudaStream_t stream,
    int chunkCount,
    int instructionCount,
    int minY,
    int cellH,
    int cellCountY,
    const int* d_opcodes,
    const int* d_operands,
    const double* d_constants,
    const int* d_gradYBounds,
    const double* d_gradValues,
    const double* d_clampBounds,
    const int* d_chunkXZ,
    float* d_outDensities
) {
    int totalPoints = chunkCount * 25 * cellCountY;
    int blockSize = 128; // 4 NVIDIA warps per block
    int gridSize = (totalPoints + blockSize - 1) / blockSize;
    terrainDensityKernel<<<gridSize, blockSize, 0, stream>>>(
        chunkCount, instructionCount, minY, cellH, cellCountY,
        d_opcodes, d_operands, d_constants,
        d_gradYBounds, d_gradValues, d_clampBounds,
        d_chunkXZ, d_outDensities
    );
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

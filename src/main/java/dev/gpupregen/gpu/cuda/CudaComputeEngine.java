package dev.gpupregen.gpu.cuda;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.backend.ComputeBackendType;
import dev.gpupregen.cuda.NativeCudaBridge;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Tier 1a Primary NVIDIA CUDA Compute backend backed by {@code cuda_worldgen.dll} (sm_86, FP64).
 */
public final class CudaComputeEngine implements ChunkComputeEngine {

    private long handle;
    private final String deviceName;
    private final int computeMajor;
    private final int computeMinor;

    public CudaComputeEngine() {
        if (!NativeCudaBridge.isLoaded()) {
            throw new IllegalStateException("Native CUDA library (cuda_worldgen.dll) is not loaded");
        }
        this.handle = NativeCudaBridge.createContext(0, 512L * 1024L * 1024L);
        if (this.handle == 0L) {
            throw new IllegalStateException("No CUDA-capable NVIDIA GPU initialized");
        }
        this.deviceName = NativeCudaBridge.getGpuName(this.handle);
        this.computeMajor = NativeCudaBridge.getComputeMajor(this.handle);
        this.computeMinor = NativeCudaBridge.getComputeMinor(this.handle);
    }

    @Override
    public ComputeBackendType getBackendType() {
        return ComputeBackendType.NVIDIA_CUDA;
    }

    @Override
    public String getDeviceDescription() {
        return "NVIDIA CUDA (" + deviceName + ", sm_" + computeMajor + computeMinor + ", FP64)";
    }

    @Override
    public boolean selfTest() {
        try {
            DensityProgram testProg = new DensityProgram(
                    new int[]{
                            DensityOp.OP_PUSH_Y_GRADIENT,
                            DensityOp.OP_PUSH_CONST,
                            DensityOp.OP_ADD,
                            DensityOp.OP_SQUEEZE,
                            DensityOp.OP_CLAMP
                    },
                    new int[]{0, 0, 0, 0, 0},
                    new double[]{0.25},
                    new double[]{-1.0, 1.0},
                    new int[]{-64, 320},
                    new double[]{1.5, -1.5},
                    new DensityFunction[0],
                    4,
                    true
            );

            float[] gpuOut = evaluateDensityBatch(testProg, new int[]{0}, new int[]{0}, -64, 8, 49);
            if (gpuOut == null || gpuOut.length < 49) {
                return false;
            }
            double[] stack = new double[testProg.getMaxStackDepth()];
            for (int cy = 0; cy < 49; cy++) {
                float expected = (float) testProg.evaluate(0, -64 + cy * 8, 0, stack);
                if (Math.abs(gpuOut[cy] - expected) > 1e-5f) {
                    GpuPregenMod.LOGGER.warn("CUDA sm_{}{} self-test mismatch at cy={}: gpu={}, cpu={}",
                            computeMajor, computeMinor, cy, gpuOut[cy], expected);
                    return false;
                }
            }
            return true;
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("CUDA self-test failed: {}", t.getMessage());
            return false;
        }
    }

    @Override
    public synchronized float[] evaluateDensityBatch(
            DensityProgram program,
            int[] chunkXs,
            int[] chunkZs,
            int minY,
            int cellH,
            int cellCountY
    ) {
        if (this.handle == 0L || chunkXs.length == 0) {
            return new float[0];
        }
        int[] packedCoords = new int[chunkXs.length * 2];
        for (int i = 0; i < chunkXs.length; i++) {
            packedCoords[i * 2] = chunkXs[i];
            packedCoords[i * 2 + 1] = chunkZs[i];
        }
        return NativeCudaBridge.evaluateIrDensityBatch(
                this.handle,
                program.getOpcodes(),
                program.getOperands(),
                program.getConstants(),
                program.getGradientYBounds(),
                program.getGradientValues(),
                program.getClampBounds(),
                program.getRangeBounds(),
                program.getNoiseEntries(),
                program.getNoiseScalars(),
                program.getPermTables(),
                program.getOctaveParams(),
                program.getSplineNodes(),
                program.getSplineFloats(),
                program.getSplineChildren(),
                packedCoords,
                chunkXs.length,
                minY,
                cellH,
                cellCountY
        );
    }

    @Override
    public synchronized void close() {
        if (this.handle != 0L) {
            NativeCudaBridge.destroyContext(this.handle);
            this.handle = 0L;
        }
    }
}

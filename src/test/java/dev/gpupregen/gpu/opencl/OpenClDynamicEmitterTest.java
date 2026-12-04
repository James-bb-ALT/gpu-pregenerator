package dev.gpupregen.gpu.opencl;

import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OpenClDynamicEmitterTest {

    @Test
    void emitsStructuredFp64AndFp32KernelsWithDeterministicHash() {
        DensityProgram prog = new DensityProgram(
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

        OpenClDynamicEmitter.EmittedKernel k64a = OpenClDynamicEmitter.emit(prog, true);
        OpenClDynamicEmitter.EmittedKernel k64b = OpenClDynamicEmitter.emit(prog, true);
        OpenClDynamicEmitter.EmittedKernel k32 = OpenClDynamicEmitter.emit(prog, false);

        assertEquals(k64a.sourceHash(), k64b.sourceHash());
        assertNotEquals(k64a.sourceHash(), k32.sourceHash());
        assertTrue(k64a.source().contains("cl_khr_fp64"));
        assertTrue(k64a.source().contains("typedef double scalar_t;"));
        assertFalse(k32.source().contains("cl_khr_fp64"));
        assertTrue(k32.source().contains("typedef float scalar_t;"));
        assertFalse(k64a.source().contains("eval_normal_noise"));
        assertFalse(k64a.source().contains("eval_spline"));
    }

    @Test
    void emitsRangeChoiceBranchAndEndIslandsOnDemand() {
        DensityProgram prog = new DensityProgram(
                new int[]{
                        DensityOp.OP_PUSH_CONST,
                        DensityOp.OP_RANGE_CHECK,
                        DensityOp.OP_END_ISLANDS,
                        DensityOp.OP_JUMP,
                        DensityOp.OP_PUSH_CONST
                },
                new int[]{0, (4 << 16) | 0, 0, 5, 1},
                new double[]{0.5, -1.0},
                new double[0],
                new int[0],
                new double[0],
                new double[]{0.0, 1.0},
                new int[]{0, 1, 0, 0},
                new double[]{1.0},
                new byte[256],
                new double[]{0.0, 0.0, 0.0, 1.0, 1.0},
                new DensityFunction[0],
                4,
                true
        );

        OpenClDynamicEmitter.EmittedKernel emitted = OpenClDynamicEmitter.emit(prog, true);
        assertTrue(emitted.source().contains("eval_end_islands("));
        assertTrue(emitted.source().contains("if ("));
        assertTrue(emitted.source().contains("} else {"));
        assertTrue(emitted.source().contains("outDensities[gid] = (float)"));
    }

    @Test
    void detectsDriverWorkaroundsSafely() {
        OpenClDriverWorkarounds.Profile nv = OpenClDriverWorkarounds.detect(
                "NVIDIA CUDA", "NVIDIA GeForce RTX 3080", "560.94", true, false);
        assertTrue(nv.useFp64());
        assertEquals(128L, nv.localWorkSize());
        assertFalse(nv.buildOptions().contains("fast-relaxed-math"));

        OpenClDriverWorkarounds.Profile amd = OpenClDriverWorkarounds.detect(
                "AMD Accelerated Parallel Processing", "AMD Radeon RX 7800 XT", "24.8.1", true, true);
        assertFalse(amd.useFp64());
        assertEquals(64L, amd.localWorkSize());
    }

    @Test
    void executesDynamicOpenClKernelWhenGpuIsPresent() {
        OpenClComputeEngine engine;
        try {
            engine = new OpenClComputeEngine();
        } catch (Throwable unavailable) {
            return; // Skip gracefully on headless/no-GPU environments
        }
        try (engine) {
            assertTrue(engine.selfTest());
        }
    }
}

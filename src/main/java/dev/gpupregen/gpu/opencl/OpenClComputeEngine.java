package dev.gpupregen.gpu.opencl;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.backend.ComputeBackendType;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL10;
import org.lwjgl.opencl.CLCapabilities;
import org.lwjgl.opencl.CL;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/**
 * OpenCL GPU Compute backend running directly on NVIDIA CUDA OpenCL 3.0 (with FP64)
 * and AMD Radeon OpenCL, requiring zero external native DLLs beyond the GPU driver's OpenCL.dll.
 */
public final class OpenClComputeEngine implements ChunkComputeEngine {

    private static final String KERNEL_RESOURCE = "/assets/gpu_pregen/shaders/terrain_density.cl";

    private final long platform;
    private final long device;
    private final long context;
    private final long queue;
    private final long program;
    private final long kernel;
    private final String deviceName;
    private final String platformName;
    private final boolean fp64Supported;

    public OpenClComputeEngine() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer pi = stack.mallocInt(1);
            checkCl(CL10.clGetPlatformIDs(null, pi), "clGetPlatformIDs(count)");
            int platformCount = pi.get(0);
            if (platformCount == 0) {
                throw new IllegalStateException("No OpenCL platforms found");
            }

            PointerBuffer platforms = stack.mallocPointer(platformCount);
            checkCl(CL10.clGetPlatformIDs(platforms, (IntBuffer) null), "clGetPlatformIDs");

            long bestPlatform = 0L;
            long bestDevice = 0L;
            int bestScore = -1;
            String bestDevName = "";
            String bestPlatName = "";
            boolean bestFp64 = false;

            for (int p = 0; p < platformCount; p++) {
                long plat = platforms.get(p);
                CLCapabilities platCaps = CL.createPlatformCapabilities(plat);
                String pName = getPlatformInfo(plat, CL10.CL_PLATFORM_NAME);

                int[] devCountArr = new int[1];
                int res = CL10.clGetDeviceIDs(plat, CL10.CL_DEVICE_TYPE_GPU, null, devCountArr);
                if (res != CL10.CL_SUCCESS || devCountArr[0] == 0) {
                    continue;
                }

                PointerBuffer devs = stack.mallocPointer(devCountArr[0]);
                checkCl(CL10.clGetDeviceIDs(plat, CL10.CL_DEVICE_TYPE_GPU, devs, (IntBuffer) null), "clGetDeviceIDs");

                for (int d = 0; d < devCountArr[0]; d++) {
                    long dev = devs.get(d);
                    CLCapabilities devCaps = CL.createDeviceCapabilities(dev, platCaps);
                    String dName = getDeviceInfo(dev, CL10.CL_DEVICE_NAME);
                    String ext = getDeviceInfo(dev, CL10.CL_DEVICE_EXTENSIONS);
                    boolean fp64 = devCaps.cl_khr_fp64 || ext.contains("cl_khr_fp64");

                    int score = 10;
                    String lower = (pName + " " + dName).toLowerCase(Locale.ROOT);
                    if (lower.contains("nvidia") || lower.contains("cuda")) {
                        score += 100;
                    } else if (lower.contains("amd") || lower.contains("radeon")) {
                        score += 80;
                    }
                    if (fp64) {
                        score += 20;
                    }

                    if (score > bestScore) {
                        bestScore = score;
                        bestPlatform = plat;
                        bestDevice = dev;
                        bestDevName = dName;
                        bestPlatName = pName;
                        bestFp64 = fp64;
                    }
                }
            }

            if (bestDevice == 0L) {
                throw new IllegalStateException("No OpenCL GPU device found");
            }

            this.platform = bestPlatform;
            this.device = bestDevice;
            this.deviceName = bestDevName.trim();
            this.platformName = bestPlatName.trim();
            this.fp64Supported = bestFp64;

            PointerBuffer ctxProps = stack.pointers(CL10.CL_CONTEXT_PLATFORM, this.platform, 0L);
            IntBuffer errBuf = stack.mallocInt(1);
            this.context = CL10.clCreateContext(ctxProps, this.device, null, 0L, errBuf);
            checkCl(errBuf.get(0), "clCreateContext");

            this.queue = CL10.clCreateCommandQueue(this.context, this.device, 0L, errBuf);
            checkCl(errBuf.get(0), "clCreateCommandQueue");

            String src = loadKernelSource();
            this.program = CL10.clCreateProgramWithSource(this.context, src, errBuf);
            checkCl(errBuf.get(0), "clCreateProgramWithSource");

            String buildOpts = this.fp64Supported ? "-DUSE_FP64" : "";
            int buildErr = CL10.clBuildProgram(this.program, this.device, buildOpts, null, 0L);
            if (buildErr != CL10.CL_SUCCESS) {
                String log = getBuildLog(this.program, this.device);
                throw new IllegalStateException("OpenCL clBuildProgram failed (" + buildErr + "): " + log);
            }

            this.kernel = CL10.clCreateKernel(this.program, "terrainDensity", errBuf);
            checkCl(errBuf.get(0), "clCreateKernel");
        }
    }

    @Override
    public ComputeBackendType getBackendType() {
        return platformName.toLowerCase(Locale.ROOT).contains("nvidia")
                ? ComputeBackendType.NVIDIA_CUDA
                : ComputeBackendType.VULKAN_COMPUTE;
    }

    @Override
    public String getDeviceDescription() {
        return "OpenCL (" + platformName + " - " + deviceName + (fp64Supported ? ", FP64" : ", FP32") + ")";
    }

    @Override
    public boolean selfTest() {
        try {
            DensityProgram testProg = new DensityProgram(
                    new int[]{
                            DensityOp.OP_PUSH_Y_GRADIENT,
                            DensityOp.OP_PUSH_CONST,
                            DensityOp.OP_ADD,
                            DensityOp.OP_CLAMP
                    },
                    new int[]{0, 0, 0, 0},
                    new double[]{0.25},
                    new double[]{-1.0, 1.0},
                    new int[]{-64, 320},
                    new double[]{1.5, -1.5},
                    new DensityFunction[0],
                    4,
                    true
            );

            float[] gpuOut = evaluateDensityBatch(testProg, new int[]{0}, new int[]{0}, -64, 8, 49);
            double[] stack = new double[testProg.getMaxStackDepth()];
            for (int cy = 0; cy < 49; cy++) {
                float expected = (float) testProg.evaluate(0, -64 + cy * 8, 0, stack);
                if (Math.abs(gpuOut[cy] - expected) > 1e-4f) {
                    GpuPregenMod.LOGGER.warn("OpenCL self-test mismatch at cy={}: gpu={}, cpu={}",
                            cy, gpuOut[cy], expected);
                    return false;
                }
            }
            return true;
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.warn("OpenCL self-test failed: {}", t.getMessage());
            return false;
        }
    }

    @Override
    public synchronized float[] evaluateDensityBatch(
            DensityProgram prog,
            int[] chunkXs,
            int[] chunkZs,
            int minY,
            int cellH,
            int cellCountY
    ) {
        int chunkCount = chunkXs.length;
        if (chunkCount == 0) {
            return new float[0];
        }
        int totalPoints = chunkCount * 25 * cellCountY;

        int[] packedCoords = new int[chunkCount * 2];
        for (int i = 0; i < chunkCount; i++) {
            packedCoords[i * 2] = chunkXs[i];
            packedCoords[i * 2 + 1] = chunkZs[i];
        }

        long bufOpcodes = 0L, bufOperands = 0L, bufConsts = 0L;
        long bufGradY = 0L, bufGradV = 0L, bufClamps = 0L, bufCoords = 0L, bufOut = 0L;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer err = stack.mallocInt(1);

            bufOpcodes = createIntBuffer(prog.getOpcodes(), err);
            bufOperands = createIntBuffer(prog.getOperands(), err);
            bufConsts = createDoubleBuffer(prog.getConstants(), err);
            bufGradY = createIntBuffer(prog.getGradientYBounds(), err);
            bufGradV = createDoubleBuffer(prog.getGradientValues(), err);
            bufClamps = createDoubleBuffer(prog.getClampBounds(), err);
            bufCoords = createIntBuffer(packedCoords, err);

            bufOut = CL10.clCreateBuffer(this.context, CL10.CL_MEM_WRITE_ONLY, totalPoints * 4L, err);
            checkCl(err.get(0), "clCreateBuffer(out)");

            CL10.clSetKernelArg1i(this.kernel, 0, chunkCount);
            CL10.clSetKernelArg1i(this.kernel, 1, prog.getInstructionCount());
            CL10.clSetKernelArg1i(this.kernel, 2, minY);
            CL10.clSetKernelArg1i(this.kernel, 3, cellH);
            CL10.clSetKernelArg1i(this.kernel, 4, cellCountY);
            CL10.clSetKernelArg1p(this.kernel, 5, bufOpcodes);
            CL10.clSetKernelArg1p(this.kernel, 6, bufOperands);
            CL10.clSetKernelArg1p(this.kernel, 7, bufConsts);
            CL10.clSetKernelArg1p(this.kernel, 8, bufGradY);
            CL10.clSetKernelArg1p(this.kernel, 9, bufGradV);
            CL10.clSetKernelArg1p(this.kernel, 10, bufClamps);
            CL10.clSetKernelArg1p(this.kernel, 11, bufCoords);
            CL10.clSetKernelArg1p(this.kernel, 12, bufOut);

            long localSize = 128L;
            long globalSize = ((totalPoints + localSize - 1L) / localSize) * localSize;
            PointerBuffer gws = stack.pointers(globalSize);
            PointerBuffer lws = stack.pointers(localSize);

            checkCl(CL10.clEnqueueNDRangeKernel(this.queue, this.kernel, 1, null, gws, lws, null, null),
                    "clEnqueueNDRangeKernel");

            FloatBuffer outBuf = MemoryUtil.memAllocFloat(totalPoints);
            try {
                checkCl(CL10.clEnqueueReadBuffer(this.queue, bufOut, true, 0L, outBuf, null, null),
                        "clEnqueueReadBuffer");
                float[] result = new float[totalPoints];
                outBuf.get(result);
                return result;
            } finally {
                MemoryUtil.memFree(outBuf);
            }
        } finally {
            releaseMem(bufOpcodes);
            releaseMem(bufOperands);
            releaseMem(bufConsts);
            releaseMem(bufGradY);
            releaseMem(bufGradV);
            releaseMem(bufClamps);
            releaseMem(bufCoords);
            releaseMem(bufOut);
        }
    }

    @Override
    public synchronized void close() {
        CL10.clFinish(this.queue);
        CL10.clReleaseKernel(this.kernel);
        CL10.clReleaseProgram(this.program);
        CL10.clReleaseCommandQueue(this.queue);
        CL10.clReleaseContext(this.context);
    }

    private long createIntBuffer(int[] data, IntBuffer err) {
        int[] safe = data.length == 0 ? new int[]{0} : data;
        IntBuffer host = MemoryUtil.memAllocInt(safe.length);
        try {
            host.put(safe).flip();
            long mem = CL10.clCreateBuffer(this.context,
                    CL10.CL_MEM_READ_ONLY | CL10.CL_MEM_COPY_HOST_PTR, host, err);
            checkCl(err.get(0), "clCreateBuffer(int)");
            return mem;
        } finally {
            MemoryUtil.memFree(host);
        }
    }

    private long createDoubleBuffer(double[] data, IntBuffer err) {
        double[] safe = data.length == 0 ? new double[]{0.0} : data;
        var host = MemoryUtil.memAllocDouble(safe.length);
        try {
            host.put(safe).flip();
            long mem = CL10.clCreateBuffer(this.context,
                    CL10.CL_MEM_READ_ONLY | CL10.CL_MEM_COPY_HOST_PTR, host, err);
            checkCl(err.get(0), "clCreateBuffer(double)");
            return mem;
        } finally {
            MemoryUtil.memFree(host);
        }
    }

    private static void releaseMem(long mem) {
        if (mem != 0L) {
            CL10.clReleaseMemObject(mem);
        }
    }

    private static String loadKernelSource() {
        try (InputStream is = OpenClComputeEngine.class.getResourceAsStream(KERNEL_RESOURCE)) {
            if (is == null) {
                throw new IllegalStateException("Missing OpenCL kernel resource: " + KERNEL_RESOURCE);
            }
            return new String(is.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to read OpenCL kernel", e);
        }
    }

    private static String getPlatformInfo(long platform, int param) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer size = stack.mallocPointer(1);
            CL10.clGetPlatformInfo(platform, param, (ByteBuffer) null, size);
            ByteBuffer buf = stack.malloc((int) size.get(0));
            CL10.clGetPlatformInfo(platform, param, buf, null);
            return MemoryUtil.memUTF8(buf, (int) size.get(0) - 1);
        }
    }

    private static String getDeviceInfo(long device, int param) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer size = stack.mallocPointer(1);
            CL10.clGetDeviceInfo(device, param, (ByteBuffer) null, size);
            ByteBuffer buf = stack.malloc((int) size.get(0));
            CL10.clGetDeviceInfo(device, param, buf, null);
            return MemoryUtil.memUTF8(buf, (int) size.get(0) - 1);
        }
    }

    private static String getBuildLog(long program, long device) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer size = stack.mallocPointer(1);
            CL10.clGetProgramBuildInfo(program, device, CL10.CL_PROGRAM_BUILD_LOG, (ByteBuffer) null, size);
            ByteBuffer buf = MemoryUtil.memAlloc((int) size.get(0));
            try {
                CL10.clGetProgramBuildInfo(program, device, CL10.CL_PROGRAM_BUILD_LOG, buf, null);
                return MemoryUtil.memUTF8(buf, Math.max(0, (int) size.get(0) - 1));
            } finally {
                MemoryUtil.memFree(buf);
            }
        }
    }

    private static void checkCl(int err, String op) {
        if (err != CL10.CL_SUCCESS) {
            throw new IllegalStateException("OpenCL error in " + op + ": code " + err);
        }
    }
}

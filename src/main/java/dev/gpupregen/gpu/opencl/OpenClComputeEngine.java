package dev.gpupregen.gpu.opencl;

import dev.gpupregen.GpuPregenMod;
import dev.gpupregen.backend.ComputeBackendType;
import dev.gpupregen.gpu.ChunkComputeEngine;
import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;
import dev.gpupregen.state.PregenConfig;
import net.minecraft.world.level.levelgen.DensityFunction;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL;
import org.lwjgl.opencl.CL10;
import org.lwjgl.opencl.CLCapabilities;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.DoubleBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Dynamic OpenCL GPU Compute backend (NVIDIA CUDA OpenCL 3.0, AMD Radeon, Intel)
 * featuring AST-to-OpenCL-C code generation, persistent disk binary caching,
 * driver workarounds, static table buffer reuse, and a 2-slot ring buffer for chunk I/O.
 */
public final class OpenClComputeEngine implements ChunkComputeEngine {

    private static final int RING_SLOTS = 2;

    private static final class CompiledKernelBundle {
        final long program;
        final long kernel;
        final long bufNoiseEntries;
        final long bufNoiseScalars;
        final long bufPermTables;
        final long bufOctaveParams;
        final long bufSplineNodes;
        final long bufSplineFloats;
        final long bufSplineChildren;

        CompiledKernelBundle(
                long program, long kernel,
                long bufNoiseEntries, long bufNoiseScalars, long bufPermTables, long bufOctaveParams,
                long bufSplineNodes, long bufSplineFloats, long bufSplineChildren
        ) {
            this.program = program;
            this.kernel = kernel;
            this.bufNoiseEntries = bufNoiseEntries;
            this.bufNoiseScalars = bufNoiseScalars;
            this.bufPermTables = bufPermTables;
            this.bufOctaveParams = bufOctaveParams;
            this.bufSplineNodes = bufSplineNodes;
            this.bufSplineFloats = bufSplineFloats;
            this.bufSplineChildren = bufSplineChildren;
        }

        void release() {
            if (kernel != 0L) CL10.clReleaseKernel(kernel);
            releaseMem(bufNoiseEntries);
            releaseMem(bufNoiseScalars);
            releaseMem(bufPermTables);
            releaseMem(bufOctaveParams);
            releaseMem(bufSplineNodes);
            releaseMem(bufSplineFloats);
            releaseMem(bufSplineChildren);
        }
    }

    private static final class RingSlot {
        long bufChunkXZ = 0L;
        int capChunks = 0;
        long bufOut = 0L;
        int capPoints = 0;
        IntBuffer hostCoords = null;
        FloatBuffer hostOut = null;

        void ensureCapacity(long context, int chunkCount, int totalPoints, IntBuffer err) {
            if (chunkCount > capChunks) {
                releaseMem(bufChunkXZ);
                if (hostCoords != null) MemoryUtil.memFree(hostCoords);
                int newCap = Math.max(chunkCount, Math.max(256, capChunks * 2));
                hostCoords = MemoryUtil.memAllocInt(newCap * 2);
                bufChunkXZ = CL10.clCreateBuffer(context, CL10.CL_MEM_READ_ONLY, newCap * 8L, err);
                checkCl(err.get(0), "clCreateBuffer(ringXZ)");
                capChunks = newCap;
            }
            if (totalPoints > capPoints) {
                releaseMem(bufOut);
                if (hostOut != null) MemoryUtil.memFree(hostOut);
                int newCapPts = Math.max(totalPoints, Math.max(25 * 49 * 256, capPoints * 2));
                hostOut = MemoryUtil.memAllocFloat(newCapPts);
                bufOut = CL10.clCreateBuffer(context, CL10.CL_MEM_WRITE_ONLY, newCapPts * 4L, err);
                checkCl(err.get(0), "clCreateBuffer(ringOut)");
                capPoints = newCapPts;
            }
        }

        void release() {
            releaseMem(bufChunkXZ);
            releaseMem(bufOut);
            if (hostCoords != null) MemoryUtil.memFree(hostCoords);
            if (hostOut != null) MemoryUtil.memFree(hostOut);
            bufChunkXZ = 0L;
            bufOut = 0L;
            hostCoords = null;
            hostOut = null;
            capChunks = 0;
            capPoints = 0;
        }
    }

    private final long platform;
    private final long device;
    private final long context;
    private final long queue;
    private final String deviceName;
    private final String platformName;
    private final boolean fp64Capable;
    private OpenClDriverWorkarounds.Profile profile;
    private final Map<String, Long> programCache = new ConcurrentHashMap<>();
    private final Map<DensityProgram, CompiledKernelBundle> kernelCache = new java.util.IdentityHashMap<>();
    private final RingSlot[] ringSlots = new RingSlot[RING_SLOTS];
    private int ringCursor = 0;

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
                    String lower = (pName + " " + dName).toLowerCase(Locale.ROOTForEmpty());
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
            this.fp64Capable = bestFp64;
            String driverVer = getDeviceInfo(this.device, CL10.CL_DRIVER_VERSION);
            this.profile = OpenClDriverWorkarounds.detect(
                    this.platformName, this.deviceName, driverVer, this.fp64Capable, PregenConfig.isOpenClFp32());

            PointerBuffer ctxProps = stack.pointers(CL10.CL_CONTEXT_PLATFORM, this.platform, 0L);
            IntBuffer errBuf = stack.mallocInt(1);
            this.context = CL10.clCreateContext(ctxProps, this.device, null, 0L, errBuf);
            checkCl(errBuf.get(0), "clCreateContext");

            this.queue = CL10.clCreateCommandQueue(this.context, this.device, 0L, errBuf);
            checkCl(errBuf.get(0), "clCreateCommandQueue");

            for (int i = 0; i < RING_SLOTS; i++) {
                this.ringSlots[i] = new RingSlot();
            }
        }
    }

    @Override
    public ComputeBackendType getBackendType() {
        return platformName.toLowerCase(java.util.Locale.ROOT).contains("nvidia")
                ? ComputeBackendType.NVIDIA_CUDA
                : ComputeBackendType.VULKAN_COMPUTE;
    }

    @Override
    public String getDeviceDescription() {
        return "Dynamic OpenCL (" + platformName + " - " + deviceName
                + (profile.useFp64() ? ", FP64" : ", FP32") + ")";
    }

    @Override
    public boolean selfTest() {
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

        if (runSelfTestWithCurrentProfile(testProg)) {
            return true;
        }
        // Automatic FP32 -> FP64 fallback if FP32 was requested and failed parity
        if (!profile.useFp64() && fp64Capable) {
            GpuPregenMod.LOGGER.warn("OpenCL FP32 self-test failed; falling back to FP64.");
            clearKernelCache();
            String driverVer = getDeviceInfo(this.device, CL10.CL_DRIVER_VERSION);
            this.profile = OpenClDriverWorkarounds.detect(
                    this.platformName, this.deviceName, driverVer, this.fp64Capable, false);
            return runSelfTestWithCurrentProfile(testProg);
        }
        return false;
    }

    private boolean runSelfTestWithCurrentProfile(DensityProgram testProg) {
        try {
            float[] gpuOut = evaluateDensityBatch(testProg, new int[]{0}, new int[]{0}, -64, 8, 49);
            double[] stack = new double[testProg.getMaxStackDepth()];
            float tol = profile.useFp64() ? 1e-5f : 1e-3f;
            for (int cy = 0; cy < 49; cy++) {
                float expected = (float) testProg.evaluate(0, -64 + cy * 8, 0, stack);
                if (Math.abs(gpuOut[cy] - expected) > tol) {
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

        CompiledKernelBundle bundle = getOrCompileBundle(prog);
        RingSlot slot = ringSlots[ringCursor];
        ringCursor = (ringCursor + 1) % RING_SLOTS;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer err = stack.mallocInt(1);
            slot.ensureCapacity(this.context, chunkCount, totalPoints, err);

            slot.hostCoords.clear();
            for (int i = 0; i < chunkCount; i++) {
                slot.hostCoords.put(chunkXs[i]);
                slot.hostCoords.put(chunkZs[i]);
            }
            slot.hostCoords.flip();

            checkCl(CL10.clEnqueueWriteBuffer(this.queue, slot.bufChunkXZ, false, 0L, slot.hostCoords, null, null),
                    "clEnqueueWriteBuffer(ringXZ)");

            CL10.clSetKernelArg1i(bundle.kernel, 0, chunkCount);
            CL10.clSetKernelArg1i(bundle.kernel, 1, minY);
            CL10.clSetKernelArg1i(bundle.kernel, 2, 4);
            CL10.clSetKernelArg1i(bundle.kernel, 3, cellH);
            CL10.clSetKernelArg1i(bundle.kernel, 4, cellCountY);
            CL10.clSetKernelArg1p(bundle.kernel, 5, slot.bufChunkXZ);
            CL10.clSetKernelArg1p(bundle.kernel, 6, bundle.bufNoiseEntries);
            CL10.clSetKernelArg1p(bundle.kernel, 7, bundle.bufNoiseScalars);
            CL10.clSetKernelArg1p(bundle.kernel, 8, bundle.bufPermTables);
            CL10.clSetKernelArg1p(bundle.kernel, 9, bundle.bufOctaveParams);
            CL10.clSetKernelArg1p(bundle.kernel, 10, bundle.bufSplineNodes);
            CL10.clSetKernelArg1p(bundle.kernel, 11, bundle.bufSplineFloats);
            CL10.clSetKernelArg1p(bundle.kernel, 12, bundle.bufSplineChildren);
            CL10.clSetKernelArg1p(bundle.kernel, 13, slot.bufOut);

            long localSize = profile.localWorkSize();
            long globalSize = ((totalPoints + localSize - 1L) / localSize) * localSize;
            PointerBuffer gws = stack.pointers(globalSize);
            PointerBuffer lws = stack.pointers(localSize);

            checkCl(CL10.clEnqueueNDRangeKernel(this.queue, bundle.kernel, 1, null, gws, lws, null, null),
                    "clEnqueueNDRangeKernel");

            slot.hostOut.clear().limit(totalPoints);
            checkCl(CL10.clEnqueueReadBuffer(this.queue, slot.bufOut, true, 0L, slot.hostOut, null, null),
                    "clEnqueueReadBuffer(ringOut)");

            float[] result = new float[totalPoints];
            slot.hostOut.get(result);
            return result;
        }
    }

    private CompiledKernelBundle getOrCompileBundle(DensityProgram prog) {
        CompiledKernelBundle existing = kernelCache.get(prog);
        if (existing != null) {
            return existing;
        }
        OpenClDynamicEmitter.EmittedKernel emitted = OpenClDynamicEmitter.emit(prog, profile.useFp64());
        long t0 = System.nanoTime();
        Long cachedProg = programCache.get(emitted.sourceHash());
        boolean hitProg = cachedProg != null;
        long clProgram = hitProg ? cachedProg : programCache.computeIfAbsent(emitted.sourceHash(), hash ->
                OpenClProgramCache.loadOrCompileProgram(
                        this.context,
                        this.device,
                        emitted.source(),
                        hash,
                        profile.buildOptions(),
                        profile.deviceCacheKey()));

        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer err = stack.mallocInt(1);
            long clKernel = CL10.clCreateKernel(clProgram, "evaluateDensity", err);
            checkCl(err.get(0), "clCreateKernel(evaluateDensity)");

            long bNoiseEntries = createIntBuffer(prog.getNoiseEntries(), err);
            long bNoiseScalars = createDoubleBuffer(prog.getNoiseScalars(), err);
            long bPermTables = createByteBuffer(prog.getPermTables(), err);
            long bOctaveParams = createDoubleBuffer(prog.getOctaveParams(), err);
            long bSplineNodes = createIntBuffer(prog.getSplineNodes(), err);
            long bSplineFloats = createFloatBuffer(prog.getSplineFloats(), err);
            long bSplineChildren = createIntBuffer(prog.getSplineChildren(), err);

            double ms = (System.nanoTime() - t0) / 1_000_000.0;
            GpuPregenMod.LOGGER.info(
                    "Dynamic OpenCL kernel ready (hash={}, fp64={}, {} ms, progHit={}, ops={}, perms={} KB)",
                    emitted.sourceHash().substring(0, 12), profile.useFp64(), String.format("%.1f", ms),
                    hitProg, prog.getInstructionCount(), prog.getPermTables().length / 1024);

            CompiledKernelBundle bundle = new CompiledKernelBundle(
                    clProgram, clKernel,
                    bNoiseEntries, bNoiseScalars, bPermTables, bOctaveParams,
                    bSplineNodes, bSplineFloats, bSplineChildren);
            kernelCache.put(prog, bundle);
            return bundle;
        }
    }

    private void clearKernelCache() {
        for (CompiledKernelBundle b : kernelCache.values()) {
            b.release();
        }
        kernelCache.clear();
        for (long p : programCache.values()) {
            if (p != 0L) CL10.clReleaseProgram(p);
        }
        programCache.clear();
    }

    @Override
    public synchronized void close() {
        CL10.clFinish(this.queue);
        clearKernelCache();
        for (RingSlot slot : ringSlots) {
            slot.release();
        }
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

    private long createFloatBuffer(float[] data, IntBuffer err) {
        float[] safe = data.length == 0 ? new float[]{0.0f} : data;
        FloatBuffer host = MemoryUtil.memAllocFloat(safe.length);
        try {
            host.put(safe).flip();
            long mem = CL10.clCreateBuffer(this.context,
                    CL10.CL_MEM_READ_ONLY | CL10.CL_MEM_COPY_HOST_PTR, host, err);
            checkCl(err.get(0), "clCreateBuffer(float)");
            return mem;
        } finally {
            MemoryUtil.memFree(host);
        }
    }

    private long createDoubleBuffer(double[] data, IntBuffer err) {
        double[] safe = data.length == 0 ? new double[]{0.0} : data;
        DoubleBuffer host = MemoryUtil.memAllocDouble(safe.length);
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

    private long createByteBuffer(byte[] data, IntBuffer err) {
        byte[] safe = data.length == 0 ? new byte[]{0} : data;
        ByteBuffer host = MemoryUtil.memAlloc(safe.length);
        try {
            host.put(safe).flip();
            long mem = CL10.clCreateBuffer(this.context,
                    CL10.CL_MEM_READ_ONLY | CL10.CL_MEM_COPY_HOST_PTR, host, err);
            checkCl(err.get(0), "clCreateBuffer(byte)");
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

    private static String getPlatformInfo(long platform, int param) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer size = stack.mallocPointer(1);
            CL10.clGetPlatformInfo(platform, param, (ByteBuffer) null, size);
            ByteBuffer buf = stack.malloc((int) size.get(0));
            CL10.clGetPlatformInfo(platform, param, buf, null);
            return MemoryUtil.memUTF8(buf, Math.max(0, (int) size.get(0) - 1));
        }
    }

    private static String getDeviceInfo(long device, int param) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer size = stack.mallocPointer(1);
            CL10.clGetDeviceInfo(device, param, (ByteBuffer) null, size);
            ByteBuffer buf = stack.malloc((int) size.get(0));
            CL10.clGetDeviceInfo(device, param, buf, null);
            return MemoryUtil.memUTF8(buf, Math.max(0, (int) size.get(0) - 1));
        }
    }

    private static void checkCl(int err, String op) {
        if (err != CL10.CL_SUCCESS) {
            throw new IllegalStateException("OpenCL error in " + op + ": code " + err);
        }
    }

    private static final class Locale {
        static java.util.Locale ROOTForEmpty() {
            return java.util.Locale.ROOT;
        }
    }
}

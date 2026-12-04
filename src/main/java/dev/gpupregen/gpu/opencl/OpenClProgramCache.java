package dev.gpupregen.gpu.opencl;

import dev.gpupregen.GpuPregenMod;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL10;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/**
 * Persistent disk cache for compiled OpenCL C program binaries keyed by
 * {@code SHA-256(source + buildOpts + deviceName + driverVersion)}.
 */
public final class OpenClProgramCache {

    private OpenClProgramCache() {
    }

    public static Path resolveCacheDir() {
        try {
            Class<?> fmlPaths = Class.forName("net.minecraftforge.fml.loading.FMLPaths");
            Object enumVal = fmlPaths.getField("GAMEDIR").get(null);
            Path gameDir = (Path) enumVal.getClass().getMethod("get").invoke(enumVal);
            Path resolved = gameDir != null ? gameDir : Path.of(".");
            return resolved.resolve("cache").resolve("gpu_pregen").resolve("opencl");
        } catch (Throwable ignored) {
            return Path.of("build", "gpu_pregen_cache", "opencl");
        }
    }

    public static long loadOrCompileProgram(
            long context,
            long device,
            String source,
            String sourceHash,
            String buildOpts,
            String deviceKey
    ) {
        String fullKey = OpenClDynamicEmitter.sha256Hex(sourceHash + "|" + buildOpts + "|" + deviceKey);
        Path cacheDir = resolveCacheDir();
        Path binPath = cacheDir.resolve(fullKey + ".clbin");

        if (Files.isRegularFile(binPath)) {
            long loaded = tryCreateFromBinary(context, device, binPath, buildOpts);
            if (loaded != 0L) {
                return loaded;
            }
            try {
                Files.deleteIfExists(binPath);
            } catch (IOException ignored) {
            }
        }

        long program = compileFromSource(context, device, source, buildOpts);
        saveProgramBinary(program, cacheDir, binPath, cacheDir.resolve(fullKey + ".cl"), source);
        return program;
    }

    private static long tryCreateFromBinary(long context, long device, Path binPath, String buildOpts) {
        try {
            byte[] bytes = Files.readAllBytes(binPath);
            if (bytes.length == 0) {
                return 0L;
            }
            try (MemoryStack stack = MemoryStack.stackPush()) {
                ByteBuffer binBuf = MemoryUtil.memAlloc(bytes.length);
                try {
                    binBuf.put(bytes).flip();
                    PointerBuffer devBuf = stack.pointers(device);
                    IntBuffer binStatus = stack.mallocInt(1);
                    IntBuffer err = stack.mallocInt(1);
                    long prog = CL10.clCreateProgramWithBinary(context, devBuf, binBuf, binStatus, err);
                    if (err.get(0) != CL10.CL_SUCCESS || binStatus.get(0) != CL10.CL_SUCCESS || prog == 0L) {
                        if (prog != 0L) {
                            CL10.clReleaseProgram(prog);
                        }
                        return 0L;
                    }
                    int buildErr = CL10.clBuildProgram(prog, device, buildOpts, null, 0L);
                    if (buildErr != CL10.CL_SUCCESS) {
                        CL10.clReleaseProgram(prog);
                        return 0L;
                    }
                    GpuPregenMod.LOGGER.debug("Loaded cached OpenCL binary: {}", binPath.getFileName());
                    return prog;
                } finally {
                    MemoryUtil.memFree(binBuf);
                }
            }
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.debug("OpenCL binary cache miss/invalid ({}): {}", binPath.getFileName(), t.getMessage());
            return 0L;
        }
    }

    private static long compileFromSource(long context, long device, String source, String buildOpts) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer err = stack.mallocInt(1);
            long program = CL10.clCreateProgramWithSource(context, source, err);
            if (err.get(0) != CL10.CL_SUCCESS || program == 0L) {
                throw new IllegalStateException("clCreateProgramWithSource failed: " + err.get(0));
            }
            int buildErr = CL10.clBuildProgram(program, device, buildOpts, null, 0L);
            if (buildErr != CL10.CL_SUCCESS) {
                String log = getBuildLog(program, device);
                CL10.clReleaseProgram(program);
                throw new IllegalStateException("clBuildProgram failed (" + buildErr + "): " + log);
            }
            return program;
        }
    }

    private static void saveProgramBinary(long program, Path cacheDir, Path binPath, Path srcPath, String source) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer sizes = stack.mallocPointer(1);
            if (CL10.clGetProgramInfo(program, CL10.CL_PROGRAM_BINARY_SIZES, sizes, null) != CL10.CL_SUCCESS) {
                return;
            }
            long binSize = sizes.get(0);
            if (binSize <= 0L || binSize > 64L * 1024L * 1024L) {
                return;
            }
            ByteBuffer binBuf = MemoryUtil.memAlloc((int) binSize);
            try {
                PointerBuffer ptrs = stack.pointers(binBuf);
                if (CL10.clGetProgramInfo(program, CL10.CL_PROGRAM_BINARIES, ptrs, null) != CL10.CL_SUCCESS) {
                    return;
                }
                byte[] outBytes = new byte[(int) binSize];
                binBuf.get(outBytes);
                Files.createDirectories(cacheDir);
                Path tmpBin = cacheDir.resolve(binPath.getFileName() + ".tmp");
                Files.write(tmpBin, outBytes);
                Files.move(tmpBin, binPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                if (!Files.exists(srcPath)) {
                    Files.writeString(srcPath, source);
                }
            } finally {
                MemoryUtil.memFree(binBuf);
            }
        } catch (Throwable t) {
            GpuPregenMod.LOGGER.debug("Failed to persist OpenCL binary cache: {}", t.getMessage());
        }
    }

    private static String getBuildLog(long program, long device) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer size = stack.mallocPointer(1);
            CL10.clGetProgramBuildInfo(program, device, CL10.CL_PROGRAM_BUILD_LOG, (ByteBuffer) null, size);
            ByteBuffer buf = MemoryUtil.memAlloc((int) Math.max(1L, size.get(0)));
            try {
                CL10.clGetProgramBuildInfo(program, device, CL10.CL_PROGRAM_BUILD_LOG, buf, null);
                return MemoryUtil.memUTF8(buf, Math.max(0, (int) size.get(0) - 1));
            } finally {
                MemoryUtil.memFree(buf);
            }
        }
    }
}

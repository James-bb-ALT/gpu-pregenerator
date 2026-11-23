package dev.gpupregen.gpu.cuda;

import dev.gpupregen.GpuPregenMod;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/**
 * Loads the optional native NVIDIA CUDA JNI library ({@code gpu_pregen_cuda.dll}) if bundled
 * or installed on the system, returning {@code false} cleanly when unavailable.
 */
public final class CudaNative {

    private static final String RESOURCE_PATH = "/natives/windows/x86_64/gpu_pregen_cuda.dll";
    private static volatile boolean loadAttempted = false;
    private static volatile boolean loaded = false;

    private CudaNative() {
    }

    public static synchronized boolean isLoaded() {
        if (loadAttempted) {
            return loaded;
        }
        loadAttempted = true;

        try (InputStream is = CudaNative.class.getResourceAsStream(RESOURCE_PATH)) {
            if (is != null) {
                Path tempDll = Files.createTempFile("gpu_pregen_cuda_", ".dll");
                tempDll.toFile().deleteOnExit();
                Files.copy(is, tempDll, StandardCopyOption.REPLACE_EXISTING);
                System.load(tempDll.toAbsolutePath().toString());
                loaded = true;
                return true;
            }
        } catch (IOException | UnsatisfiedLinkError e) {
            GpuPregenMod.LOGGER.debug("Bundled CUDA native library not loaded: {}", e.getMessage());
        }

        try {
            System.loadLibrary("gpu_pregen_cuda");
            loaded = true;
        } catch (UnsatisfiedLinkError e) {
            GpuPregenMod.LOGGER.debug("System gpu_pregen_cuda not found; CUDA Tier 1 skipped.");
            loaded = false;
        }
        return loaded;
    }

    public static native long initContext();

    public static native String getDeviceName(long handle);

    public static native void destroyContext(long handle);

    public static native float[] evaluateDensityBatch(
            long handle,
            int[] opcodes,
            int[] operands,
            double[] constants,
            int[] gradYBounds,
            double[] gradValues,
            double[] clampBounds,
            int[] chunkXZ,
            int chunkCount,
            int minY,
            int cellH,
            int cellCountY
    );
}

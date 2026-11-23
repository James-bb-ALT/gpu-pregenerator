package dev.gpupregen.cuda;

import dev.gpupregen.GpuPregenMod;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/**
 * Low-level JNI bridge to {@code cuda_worldgen.dll} (NVIDIA CUDA Driver API + sm_86 PTX).
 * Guarantees non-blocking async submit, event polling, and safe slot lifecycle.
 */
public final class NativeCudaBridge {

    public static final int MAGIC = 0x43554441; // "CUDA"
    public static final int ABI_VERSION = 1;
    public static final int OP_MODE_SMOKE_SAMPLE = 1;
    public static final int OP_MODE_IR_DENSITY = 2;

    private static final String RESOURCE_PATH = "/natives/windows/x86_64/cuda_worldgen.dll";
    private static volatile boolean loadAttempted = false;
    private static volatile boolean loaded = false;

    private NativeCudaBridge() {
    }

    public static synchronized boolean isLoaded() {
        if (loadAttempted) {
            return loaded;
        }
        loadAttempted = true;
        try (InputStream is = NativeCudaBridge.class.getResourceAsStream(RESOURCE_PATH)) {
            if (is != null) {
                Path tempDll = Files.createTempFile("cuda_worldgen_", ".dll");
                tempDll.toFile().deleteOnExit();
                Files.copy(is, tempDll, StandardCopyOption.REPLACE_EXISTING);
                System.load(tempDll.toAbsolutePath().toString());
                loaded = true;
                return true;
            }
        } catch (IOException | UnsatisfiedLinkError e) {
            GpuPregenMod.LOGGER.warn("Failed to load bundled cuda_worldgen.dll: {}", e.getMessage());
        }
        return false;
    }

    public static native long createContext(int deviceId, long maxGpuBytes);

    public static native String getGpuName(long context);

    public static native int getComputeMajor(long context);

    public static native int getComputeMinor(long context);

    public static native long getTotalVramBytes(long context);

    public static native long submit(long context, ByteBuffer inputDirect, int workItems);

    public static native boolean isDone(long context, long ticket);

    public static native int collect(long context, long ticket, ByteBuffer outputDirect);

    public static native void cancel(long context, long ticket);

    public static native void destroyContext(long context);

    public static native float[] evaluateIrDensityBatch(
            long context,
            int[] opcodes,
            int[] operands,
            double[] constants,
            int[] gradYBounds,
            double[] gradValues,
            double[] clampBounds,
            double[] rangeBounds,
            int[] noiseEntries,
            double[] noiseScalars,
            byte[] permTables,
            double[] octaveParams,
            int[] splineNodes,
            float[] splineFloats,
            int[] splineChildren,
            int[] chunkXZ,
            int chunkCount,
            int minY,
            int cellH,
            int cellCountY
    );
}

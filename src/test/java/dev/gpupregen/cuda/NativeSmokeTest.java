package dev.gpupregen.cuda;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Phase 1 hardware validation test: executes a real sm_86 CUDA kernel on the local RTX 3080
 * via JNI + async CUDA stream + pinned host memory + event timing.
 */
class NativeSmokeTest {

    @Test
    void executesRealSm86CudaKernelAsynchronouslyWithBitExactDoubleOutput() throws Exception {
        try (CudaBackend backend = new CudaBackend(0, 512L * 1024L * 1024L)) {
            BackendCapabilities caps = backend.capabilities();
            assertEquals("CUDA", caps.backend());
            assertTrue(caps.gpuName().contains("3080") || caps.computeMajor() >= 7,
                    "Unexpected GPU: " + caps.gpuName());
            assertEquals(8, caps.computeMajor());
            assertEquals(6, caps.computeMinor());
            assertTrue(caps.totalVramBytes() > 0L);

            int workItems = 65_536; // 64 chunks * 1024 samples
            ByteBuffer input = ByteBuffer.allocateDirect(16 + workItems * 12).order(ByteOrder.LITTLE_ENDIAN);
            input.putInt(NativeCudaBridge.MAGIC);
            input.putInt(NativeCudaBridge.ABI_VERSION);
            input.putInt(NativeCudaBridge.OP_MODE_SMOKE_SAMPLE);
            input.putInt(workItems);

            for (int i = 0; i < workItems; i++) {
                int x = (i % 128) - 64;
                int y = ((i / 128) % 384) - 64;
                int z = (i / 49152) - 16;
                input.putInt(x);
                input.putInt(y);
                input.putInt(z);
            }
            input.flip();

            WorldgenBatch batch = new WorldgenBatch(1L, workItems, 64, input);
            BatchResult result = backend.submit(batch).toCompletableFuture().get();

            assertEquals(64, result.chunksProcessed());
            assertEquals(0, result.chunksFallback());
            assertTrue(result.gpuNanoseconds() > 0L, "Expected positive GPU event timing");

            ByteBuffer out = result.compactOutput();
            for (int i = 0; i < workItems; i++) {
                int x = (i % 128) - 64;
                int y = ((i / 128) % 384) - 64;
                int z = (i / 49152) - 16;
                double expected = (double) x * 0.125 + (double) y * 0.25 - (double) z * 0.0625;
                double actual = out.getDouble(i * Double.BYTES);
                assertEquals(
                        Double.doubleToRawLongBits(expected),
                        Double.doubleToRawLongBits(actual),
                        "Bitwise FP64 mismatch at index " + i
                );
            }

            System.out.printf(
                    "[PHASE 1 CUDA SMOKE] GPU=%s (sm_%d%d), workItems=%d, gpuTime=%.3f ms%n",
                    caps.gpuName(), caps.computeMajor(), caps.computeMinor(),
                    workItems, result.gpuNanoseconds() / 1_000_000.0
            );
        }
    }
}
